from __future__ import annotations

import asyncio
import json
import sys
import threading
from collections.abc import Awaitable, Callable, Mapping
from contextlib import redirect_stdout
from typing import Any, Protocol, cast

from .api import Entrypoint, Extension, create_extension_host
from .context import (
    HostRPCClient,
    HostRPCError,
    _release_persistent_ui_state,
    run_with_host_rpc_client,
)
from .workspace_rpc import WorkspaceRPC

_SHUTDOWN_TIMEOUT_SEC = 1.0
_METHOD_NOT_FOUND = -32601
_SERVER_ERROR = -32000


class _StdioRequestState:
    def __init__(self, request_id: int | str) -> None:
        self.request_id = request_id
        self.task: asyncio.Task[None] | None = None
        self.active = True
        self.terminal_valid = True
        self.handler_cancelled = False
        self.handler_done = False
        self._write_guard = threading.Lock()

    def cancel_handler(self) -> None:
        """Stop a workspace handler once, leaving the request open for its reply."""

        # After the handler is done its reply is on the way, so a late cancel must not drop it.
        if self.task is not None and not (self.handler_cancelled or self.handler_done):
            self.handler_cancelled = True
            self.task.cancel()

    async def cancel(self) -> None:
        await asyncio.to_thread(self._mark_cancelled)
        if self.task is not None:
            self.task.cancel()

    def _mark_cancelled(self) -> None:
        with self._write_guard:
            self.active = False
            self.terminal_valid = False

    async def finish(self) -> None:
        await asyncio.to_thread(self._mark_finished)

    def _mark_finished(self) -> None:
        with self._write_guard:
            self.active = False

    async def finish_terminal(self) -> None:
        await asyncio.to_thread(self._mark_terminal_finished)

    def _mark_terminal_finished(self) -> None:
        with self._write_guard:
            self.terminal_valid = False


class BinaryReader(Protocol):
    """Minimal binary reader protocol used by the stdio runtime."""

    def read(self, size: int = -1, /) -> bytes: ...

    def readline(self, size: int = -1, /) -> bytes: ...


class BinaryWriter(Protocol):
    """Minimal binary writer protocol used by the stdio runtime."""

    def write(self, data: bytes, /) -> object: ...

    def flush(self) -> object: ...


class StdioHostRPCClient(HostRPCClient):
    """Reverse-RPC client using framed stdio or an async raw-message transport.

    Args:
        writer: Binary stream receiving Content-Length framed messages.
        send_message: Async transport receiving raw JSON-RPC mappings unchanged.
            Provide exactly one of ``writer`` or ``send_message``.
    """

    def __init__(
        self,
        writer: BinaryWriter | None = None,
        *,
        send_message: Callable[[Mapping[str, Any]], Awaitable[None]] | None = None,
    ) -> None:
        if (writer is None) == (send_message is None):
            raise ValueError("Provide exactly one of writer or send_message")
        self._writer = writer
        self._send_message = send_message
        self._write_lock = asyncio.Lock()
        self._next_id = 0
        self._pending: dict[int, tuple[_StdioRequestState | None, asyncio.Future[Any]]] = {}
        self._notification_handlers: set[Callable[[str, Any], None]] = set()
        self._closed = False

    async def send(
        self,
        message: Mapping[str, Any],
        state: _StdioRequestState | None = None,
        *,
        terminal: bool = False,
    ) -> None:
        """Send one message without interleaving concurrent writes."""

        if self._closed:
            raise RuntimeError("Extension host connection is closed")
        async with self._write_lock:
            if self._closed:
                raise RuntimeError("Extension host connection is closed")
            if self._send_message is not None:
                if state is not None:
                    valid = state.terminal_valid if terminal else state.active
                    if not valid:
                        raise asyncio.CancelledError
                await self._send_message(message)
            else:
                assert self._writer is not None
                await write_message(self._writer, message, state, terminal=terminal)

    async def request(self, method: str, params: Any | None = None) -> Any:
        """Send a connection-scoped JSON-RPC request without a parent ID.

        Args:
            method: Host method name, for example ``kodelet.ui.input``.
            params: Optional JSON-serializable parameters.

        Returns:
            The host response ``result`` value.
        """

        return await self._request(None, method, params)

    async def request_for(
        self,
        state: _StdioRequestState,
        method: str,
        params: Any | None = None,
    ) -> Any:
        """Send a reverse-RPC request scoped to one active host request."""

        return await self._request(state, method, params)

    async def _request(
        self,
        state: _StdioRequestState | None,
        method: str,
        params: Any | None,
    ) -> Any:
        if self._closed:
            raise RuntimeError("Extension host connection is closed")
        if state is not None and not state.active:
            raise asyncio.CancelledError
        self._next_id += 1
        request_id = self._next_id
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._pending[request_id] = (state, future)
        message: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params,
        }
        if state is not None:
            message["parentId"] = state.request_id
        try:
            await self.send(message, state)
            return await future
        finally:
            self._pending.pop(request_id, None)
            # Sending may still be awaiting a transport ACK when cancellation
            # or close rejects this future. Preserve the send error, but do not
            # abandon an unobserved exception on the response we never awaited.
            if not future.done():
                future.cancel()
            elif not future.cancelled():
                future.exception()

    async def notify(self, method: str, params: Any | None = None) -> None:
        """Send a connection-scoped JSON-RPC notification."""

        await self.send({"jsonrpc": "2.0", "method": method, "params": params})

    def on_notification(
        self,
        handler: Callable[[str, Any], None],
    ) -> Callable[[], None]:
        """Subscribe to parentless notifications received from the host."""

        self._notification_handlers.add(handler)

        def unsubscribe() -> None:
            self._notification_handlers.discard(handler)

        return unsubscribe

    def handle_notification(self, method: str, params: Any) -> None:
        """Route one parentless host notification to subscribers."""

        if self._closed:
            return
        for handler in list(self._notification_handlers):
            handler(method, params)

    async def close(self, error: BaseException | None = None) -> None:
        """Reject all pending reverse RPC and stop notification delivery."""

        if self._closed:
            return
        self._closed = True
        _release_persistent_ui_state(self)
        terminal_error = error or RuntimeError("Extension host connection closed")
        for _, future in self._pending.values():
            if not future.done():
                future.set_exception(terminal_error)
        self._pending.clear()
        self._notification_handlers.clear()

    async def finish_request(
        self,
        state: _StdioRequestState,
        error: BaseException | None = None,
    ) -> None:
        """Invalidate one request generation and reject its outstanding reverse RPC."""

        await state.finish()
        terminal_error = error or RuntimeError("Extension request completed")
        for reverse_id, (pending_state, future) in list(self._pending.items()):
            if pending_state is not state:
                continue
            self._pending.pop(reverse_id, None)
            if not future.done():
                future.set_exception(terminal_error)

    def handle_response(self, response: Mapping[str, Any]) -> bool:
        """Resolve a pending reverse-RPC request from a host response.

        Args:
            response: Decoded JSON-RPC response.

        Returns:
            ``True`` when the response matched a pending request.
        """

        response_id = response.get("id")
        if not isinstance(response_id, int):
            return False
        pending = self._pending.pop(response_id, None)
        if pending is None:
            return False
        _, future = pending
        if future.done():
            return True
        if error := response.get("error"):
            if isinstance(error, Mapping):
                future.set_exception(HostRPCError(error))
            else:
                future.set_exception(RuntimeError("JSON-RPC error"))
        else:
            future.set_result(response.get("result"))
        return True


class _RequestScopedHostRPCClient:
    def __init__(self, client: StdioHostRPCClient, state: _StdioRequestState) -> None:
        self.persistent: HostRPCClient = client
        self._client = client
        self._state = state

    async def request(self, method: str, params: Any | None = None) -> Any:
        return await self._client.request_for(self._state, method, params)

    async def request_persistent(self, method: str, params: Any | None = None) -> Any:
        if self._state.active:
            return await self._client.request_for(self._state, method, params)
        return await self._client.request(method, params)


class ExtensionMessageDispatcher:
    """Dispatch raw extension JSON-RPC messages on one host connection.

    Requests run in independent tasks so reverse RPC can be serviced while a
    handler is waiting. Responses, cancellation, and notifications are routed
    before :meth:`handle_message` returns. The owner must call :meth:`close`
    when the connection ends.

    ``session.end`` handlers run at most once per connection: when the host
    sends the event, or else when an initialized connection closes.

    Args:
        host: Extension instance owned by this connection.
        host_client: Reverse-RPC client and response transport for the connection.
        installed: Only the installed stdio server can negotiate workspace RPC.
        on_error: Optional synchronous callback for asynchronous dispatch/send
            failures. Handler exceptions become JSON-RPC error responses instead.
            Without a callback, failures go to the event loop exception handler.
    """

    def __init__(
        self,
        host: Extension,
        host_client: StdioHostRPCClient,
        *,
        installed: bool = False,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._host = host
        self._host_client = host_client
        self._can_negotiate_rpc = installed
        self._workspace_rpc: WorkspaceRPC | None = None
        self._on_error = on_error
        self._pending_tasks: set[asyncio.Task[None]] = set()
        self._request_states: dict[int | str, _StdioRequestState] = {}
        self._session_end: asyncio.Task[dict[str, Any]] | None = None
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    async def handle_message(self, message: Mapping[str, Any]) -> None:
        """Accept a raw message without waiting for a request handler to finish.

        Raises:
            RuntimeError: If this dispatcher is closed.
        """

        if self._closed:
            raise RuntimeError("Extension message dispatcher is closed")
        if not message.get("method"):
            # Opposite directions have independent ID spaces. A late or
            # unknown response must never replace a live incoming request.
            self._host_client.handle_response(message)
            return

        method = message.get("method")
        request_id = message.get("id")
        if method == "$/cancelRequest" and request_id is None:
            params = message.get("params")
            if isinstance(params, Mapping) and isinstance(params.get("id"), int | str):
                state = self._request_states.get(params["id"])
                if state is not None and self._workspace_rpc is not None:
                    # The runner keeps a cancelled workspace call open until the handler
                    # stops and _dispatch_request replies.
                    state.cancel_handler()
                elif state is not None:
                    await state.cancel()
                    await self._host_client.finish_request(state, asyncio.CancelledError())
            return
        if isinstance(method, str) and request_id is None:
            self._host_client.handle_notification(method, message.get("params"))
            return
        if not isinstance(request_id, int | str):
            return

        # Pin the mode before scheduling any initialization hooks. A subsequent
        # initialize cannot repurpose an agent connection as a runner companion.
        if method == "extension.initialize" and self._can_negotiate_rpc:
            self._can_negotiate_rpc = False
            match message.get("params"):
                case {"capabilities": {"workspaceRpc": {"version": version}}}:
                    if type(version) is int and version == 1:
                        self._workspace_rpc = WorkspaceRPC(self._host)

        previous = self._request_states.get(request_id)
        if previous is not None:
            await previous.cancel()
            await self._host_client.finish_request(
                previous,
                RuntimeError("Extension request id was reused"),
            )
            if self._closed:
                raise RuntimeError("Extension message dispatcher is closed")
        state = _StdioRequestState(request_id)
        rpc = self._workspace_rpc
        task = asyncio.create_task(
            _dispatch_request(
                rpc.dispatch if rpc else self._route, self._host_client, message, state,
                reverse_rpc=rpc is None,
            )
        )
        state.task = task
        self._request_states[request_id] = state
        self._pending_tasks.add(task)

        def request_done(completed: asyncio.Task[None]) -> None:
            self._pending_tasks.discard(completed)
            if self._request_states.get(request_id) is state:
                self._request_states.pop(request_id, None)
            if completed.cancelled():
                return
            error = completed.exception()
            if error is not None:
                if self._on_error is not None and isinstance(error, Exception):
                    self._on_error(error)
                else:
                    completed.get_loop().call_exception_handler(
                        {
                            "message": "Extension message dispatch failed",
                            "exception": error,
                            "task": completed,
                        }
                    )

        task.add_done_callback(request_done)

    async def close(self) -> None:
        """Cancel handlers, reject pending reverse RPC, and release host state.

        Cleanup is shared by concurrent callers and continues if a caller is
        cancelled; calling ``close()`` again waits for that same cleanup.
        """

        self._closed = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        for state in list(self._request_states.values()):
            await state.cancel()
            await self._host_client.finish_request(state, asyncio.CancelledError())
        await self._host_client.close()
        if self._workspace_rpc is None:
            await self._finish_session_end()
        if self._pending_tasks:
            await asyncio.gather(*self._pending_tasks, return_exceptions=True)

    async def _route(self, request: Mapping[str, Any]) -> Any:
        params = request.get("params")
        if (
            request.get("method") == "extension.event.handle"
            and isinstance(params, Mapping)
            and params.get("event") == "session.end"
        ):
            # Shielded, so a disconnect lets cleanup finish instead of cancelling it.
            return await asyncio.shield(self._start_session_end(params))
        return await _dispatch(self._host, request)

    def _start_session_end(self, params: Mapping[str, Any]) -> asyncio.Task[dict[str, Any]]:
        if self._session_end is None:
            self._session_end = asyncio.create_task(self._host.handle_event(params))
        return self._session_end

    async def _finish_session_end(self) -> None:
        if self._host._init_params is None:
            return
        if self._session_end is not None and self._session_end.done():
            return
        params = {"id": "host-disconnected", "event": "session.end", "context": {}}

        async def start() -> asyncio.Task[dict[str, Any]]:
            return self._start_session_end(params)

        # The host is gone, so handlers get no client: UI helpers do nothing.
        task = await run_with_host_rpc_client(None, start)
        _, unfinished = await asyncio.wait({task}, timeout=_SHUTDOWN_TIMEOUT_SEC)
        if unfinished:
            task.cancel()
        elif not task.cancelled() and (error := task.exception()) is not None:
            asyncio.get_running_loop().call_exception_handler(
                {"message": "session.end handler failed", "exception": error, "task": task}
            )


async def run_extension(entrypoint: Extension | Entrypoint) -> None:
    """Run an extension entrypoint over stdio.

    Args:
        entrypoint: Existing :class:`kodelet_sdk.Extension` or callable that
            registers behavior on a new extension.
    """

    host = await create_extension_host(entrypoint)
    await run_stdio_server(host)


async def run_stdio_server(
    host: Extension,
    reader: BinaryReader | None = None,
    writer: BinaryWriter | None = None,
) -> None:
    """Serve the Kodelet JSON-RPC protocol on framed binary streams.

    Args:
        host: Extension host to dispatch requests to.
        reader: Binary input stream. Defaults to ``sys.stdin.buffer``.
        writer: Binary output stream. Defaults to ``sys.stdout.buffer``, and
            ``print`` then writes to stderr while the server runs, so that it
            cannot corrupt the protocol.
    """

    resolved_reader: BinaryReader = reader or cast(BinaryReader, sys.stdin.buffer)
    if writer is None:
        stdout = cast(BinaryWriter, sys.stdout.buffer)
        with redirect_stdout(sys.stderr):
            await _serve(host, resolved_reader, stdout)
    else:
        await _serve(host, resolved_reader, writer)


async def _serve(host: Extension, reader: BinaryReader, writer: BinaryWriter) -> None:
    host_client = StdioHostRPCClient(writer)
    dispatcher = ExtensionMessageDispatcher(host, host_client, installed=True)
    try:
        while True:
            payload = await asyncio.to_thread(read_frame, reader)
            if payload is None:
                break

            try:
                message = json.loads(payload.decode("utf-8"))
            except Exception as exc:
                await host_client.send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": str(exc)},
                    },
                )
                continue
            if not isinstance(message, Mapping):
                continue
            await dispatcher.handle_message(message)
    finally:
        await dispatcher.close()


async def _dispatch_request(
    dispatch: Callable[[Mapping[str, Any]], Awaitable[Any]],
    host_client: StdioHostRPCClient,
    message: Mapping[str, Any],
    state: _StdioRequestState,
    *,
    reverse_rpc: bool,
) -> None:
    request_client = _RequestScopedHostRPCClient(host_client, state) if reverse_rpc else None
    try:
        response: dict[str, Any] = {"jsonrpc": "2.0", "id": state.request_id}
        try:
            response["result"] = await run_with_host_rpc_client(
                request_client,
                lambda: dispatch(message),
            )
        except asyncio.CancelledError:
            if not state.handler_cancelled:
                raise
        except Exception as exc:
            # A handler may raise HostRPCError to choose the code sent to Kodelet.
            code = exc.code if isinstance(exc, HostRPCError) else _SERVER_ERROR
            response["error"] = {"code": code or _SERVER_ERROR, "message": str(exc)}
        state.handler_done = True
        if state.handler_cancelled:
            # Replaces any late result or error of a handler that swallowed the cancellation.
            response.pop("result", None)
            response["error"] = {"code": _SERVER_ERROR, "message": "Extension request cancelled"}
        should_respond = state.active
        await host_client.finish_request(state)
        if should_respond:
            # Transport failures must reach the dispatcher owner, not trigger a
            # second terminal write on the same failing connection.
            await host_client.send(response, state, terminal=True)
    except asyncio.CancelledError:
        return
    finally:
        await host_client.finish_request(state)
        await state.finish_terminal()


async def _dispatch(host: Extension, request: Mapping[str, Any]) -> Any:
    method = request.get("method")
    params = request.get("params")
    if not isinstance(params, Mapping):
        params = {}
    if method == "extension.initialize":
        return await host.initialize(params)
    if method == "extension.tool.execute":
        return await host.execute_tool(params)
    if method == "extension.command.execute":
        return await host.execute_command(params)
    if method == "extension.shortcut.execute":
        return await host.execute_shortcut(params)
    if method == "extension.event.handle":
        return await host.handle_event(params)
    raise HostRPCError(
        {"code": _METHOD_NOT_FOUND, "message": f"Unknown JSON-RPC method: {method}"}
    )


def _try_read_frame(buffer: bytes) -> tuple[bytes, bytes] | None:
    header_end = buffer.find(b"\r\n\r\n")
    separator_length = 4
    if header_end == -1:
        header_end = buffer.find(b"\n\n")
        separator_length = 2
    if header_end == -1:
        return None
    header = buffer[:header_end].decode("ascii", errors="replace")
    content_length = _parse_content_length(header)
    payload_start = header_end + separator_length
    payload_end = payload_start + content_length
    if len(buffer) < payload_end:
        return None
    return buffer[payload_start:payload_end], buffer[payload_end:]


def _parse_content_length(header: str) -> int:
    for line in header.splitlines():
        key, _, value = line.partition(":")
        if key.strip().lower() == "content-length":
            content_length = int(value.strip())
            if content_length >= 0:
                return content_length
    raise ValueError("Missing Content-Length header")


def read_frame(reader: BinaryReader) -> bytes | None:
    """Read one LSP-style framed JSON-RPC payload from a blocking stream.

    Unlike ``reader.read(4096)``, this returns as soon as one complete frame has
    arrived and does not wait for EOF or for the pipe buffer to fill.
    """

    header_lines: list[bytes] = []
    while True:
        line = reader.readline()
        if line == b"":
            return None
        if line in (b"\r\n", b"\n"):
            break
        header_lines.append(line)

    header = b"".join(header_lines).decode("ascii", errors="replace")
    content_length = _parse_content_length(header)
    payload = reader.read(content_length)
    if len(payload) != content_length:
        return None
    return payload


async def write_message(
    writer: BinaryWriter,
    message: Mapping[str, Any],
    state: _StdioRequestState | None = None,
    *,
    terminal: bool = False,
) -> None:
    """Write one LSP-style ``Content-Length`` framed JSON-RPC message.

    Args:
        writer: Binary output stream.
        message: JSON-serializable message mapping.
    """

    payload = json.dumps(message, separators=(",", ":")).encode("utf-8")
    frame = b"Content-Length: " + str(len(payload)).encode("ascii") + b"\r\n\r\n" + payload
    if state is None:
        await asyncio.to_thread(_write_and_flush, writer, frame)
        return
    await asyncio.to_thread(_write_and_flush_for_request, writer, frame, state, terminal)


def _write_and_flush(writer: BinaryWriter, frame: bytes) -> None:
    writer.write(frame)
    writer.flush()


def _write_and_flush_for_request(
    writer: BinaryWriter,
    frame: bytes,
    state: _StdioRequestState,
    terminal: bool,
) -> None:
    with state._write_guard:
        valid = state.terminal_valid if terminal else state.active
        if not valid:
            raise asyncio.CancelledError
        writer.write(frame)
        writer.flush()
