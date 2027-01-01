"""Local services for trusted Kodelet web plugins.

A plugin's browser code calls its service through the Kodelet server, which runs
the service as its own OS user and tells it who is calling. Validate inputs, and
authorize with :class:`ServiceContext`, never with identity from the input.

Requires Kodelet 0.10.0 or later with plugin services enabled.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import sys
import traceback
import unicodedata
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import ValidationError

from ._utils import maybe_await, to_plain, valid_rpc_method_name
from .runtime import BinaryReader, BinaryWriter, _write_and_flush
from .schemas import SchemaAdapter, SchemaLike, infer_schema_from_callable

_MAX_MESSAGE_BYTES = 1 << 20
_CALL_TIMEOUT_SEC = 30
_PLUGIN_NAME = re.compile(r"[a-z][a-z0-9-]{0,63}")
_RUNNER_ERRORS = frozenset({
    "invalid_input", "forbidden", "stale_target", "unavailable", "incompatible",
    "busy", "too_large", "timeout", "cancelled", "failed",
})

HandlerT = TypeVar("HandlerT", bound=Callable[..., Any])


class ServiceError(Exception):
    """An error whose code and message Kodelet passes on to the caller."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class ForbiddenError(ServiceError):
    """The caller may not do this."""

    def __init__(self) -> None:
        super().__init__(-32003, "Forbidden")


class ConflictError(ServiceError):
    """The change conflicts with the saved state.

    Args:
        message: Text that is safe for the caller to read, up to 512 bytes.
    """

    def __init__(self, message: str) -> None:
        text = "".join(" " if _is_control(char) else char for char in message).strip()
        super().__init__(-32009, text if 0 < len(text.encode()) <= 512 else "Conflict")


class RunnerError(RuntimeError):
    """A runner call failed. Inspect ``code`` in the service; never retry automatically."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class _UndrainedExchange(Exception):
    """A blocked pipe operation cannot be cancelled. Never reuse this stream."""


def _runner_request(request_id: str, method: str, value: Any) -> bytes:
    if not valid_rpc_method_name(method):
        raise RunnerError("invalid_input")
    try:
        body = _encode({
            "jsonrpc": "2.0", "id": request_id, "method": "rpc.runner.call",
            "params": {"method": method, "input": to_plain(value, exclude_none=False)},
        })
    except Exception:
        raise RunnerError("invalid_input") from None
    if len(body) > _MAX_MESSAGE_BYTES:
        raise RunnerError("too_large")
    return body + b"\n"


def _runner_reply(frame: bytes | None) -> dict[str, Any]:
    if not frame or len(frame) > _MAX_MESSAGE_BYTES:
        raise ValueError
    reply = json.loads(frame.decode("utf-8"))
    if not isinstance(reply, dict) or reply.get("jsonrpc") != "2.0":
        raise ValueError
    if reply.keys() == {"jsonrpc", "id", "result"}:
        return reply
    error = reply.get("error")
    if (
        reply.keys() == {"jsonrpc", "id", "error"}
        and isinstance(error, dict)
        and error.get("code") == -32000
        and error.get("message") in _RUNNER_ERRORS
    ):
        return reply
    raise ValueError


class ServiceRunner:
    """Access to the selected workspace for one bound service request only."""

    def __init__(
        self, outer: str, limit: int, source: BinaryReader, output: BinaryWriter, deadline: float,
    ) -> None:
        self._outer = outer
        self._limit = limit
        self._source = source
        self._output = output
        self._deadline = deadline
        self._sequence = 0
        self._closed = False
        self._queued: deque[tuple[str, Any, asyncio.Future[Any]]] = deque()
        self._pending: dict[str, asyncio.Future[Any]] = {}
        self._outgoing: deque[bytes] = deque()
        self._reader: asyncio.Task[None] | None = None
        self._writer: asyncio.Task[None] | None = None

    async def call(self, method: str, input: Any) -> Any:
        """Call a bound runner method and return its JSON result.

        Args:
            method: Exact method name approved in the plugin's ``runnerRpc``.
            input: JSON value or Pydantic model for that method.

        Independent calls may overlap. Await all work before returning; calls
        share the service deadline. Raises :class:`RunnerError` on failure.
        """

        if self._closed:
            raise RunnerError("stale_target")
        future = asyncio.get_running_loop().create_future()
        self._queued.append((method, input, future))
        self._flush()
        return await future

    def _flush(self) -> None:
        while self._queued and len(self._pending) < self._limit:
            method, value, future = self._queued.popleft()
            if future.cancelled():
                continue
            if asyncio.get_running_loop().time() >= self._deadline:
                future.set_exception(RunnerError("timeout"))
                continue
            request_id = f"{self._outer}:{self._sequence + 1}"
            try:
                frame = _runner_request(request_id, method, value)
            except RunnerError as exc:
                future.set_exception(exc)
                continue
            self._sequence += 1
            self._pending[request_id] = future
            self._outgoing.append(frame)

        # One reader and one ordered writer. Waiting for a large write before
        # reading can deadlock if the daemon is itself writing a large reply.
        if self._outgoing and (self._writer is None or self._writer.done()):
            self._writer = asyncio.create_task(self._write_requests())
        if self._pending and (self._reader is None or self._reader.done()):
            self._reader = asyncio.create_task(self._read_replies())

    async def _write_requests(self) -> None:
        try:
            while self._outgoing:
                await asyncio.to_thread(_write_and_flush, self._output, self._outgoing.popleft())
        except Exception:
            self._fail()

    async def _read_replies(self) -> None:
        try:
            while self._pending:
                reply = _runner_reply(await asyncio.to_thread(_read_frame, self._source))
                future = self._pending.pop(reply["id"])
                if not future.done():
                    if "error" in reply:
                        future.set_exception(RunnerError(reply["error"]["message"]))
                    else:
                        future.set_result(reply["result"])
                self._flush()
        except Exception:
            # Unknown or repeated IDs make further correlation unsafe.
            self._fail()

    def _stop_queue(self, code: str) -> None:
        self._closed = True
        while self._queued:
            _, _, future = self._queued.popleft()
            if not future.done():
                future.set_exception(RunnerError(code))

    def _fail(self, code: str = "failed") -> None:
        self._stop_queue(code)
        for future in self._pending.values():
            if not future.done():
                future.set_exception(RunnerError(code))
        self._pending.clear()

    async def _close(self) -> None:
        # Revoke first, then drain sent calls (including cancelled waiters)
        # before the outer request loop can consume another line.
        self._stop_queue("stale_target")
        tasks = [task for task in (self._writer, self._reader) if task and not task.done()]
        if tasks:
            remaining = self._deadline - asyncio.get_running_loop().time()
            _, pending = await asyncio.wait(tasks, timeout=max(0, remaining))
            if pending:
                self._fail("timeout")
                for task in pending:
                    task.cancel()
                raise _UndrainedExchange


@dataclass(frozen=True)
class ServiceContext:
    """The caller, as verified by Kodelet, and where this plugin keeps its data.

    ``project_id`` is set when the browser selected a project that the caller
    can read. All users and later versions of the plugin share ``data_dir``.
    ``runner`` is present only on workspace-bound calls (Kodelet 0.11+).
    """

    plugin: str
    user_id: str
    roles: tuple[str, ...]
    project_id: str | None
    data_dir: Path
    runner: ServiceRunner | None = None


@dataclass(frozen=True)
class _Method:
    schema: SchemaAdapter
    handler: Callable[[Any, ServiceContext], Awaitable[Any] | Any]


class Service:
    """A web plugin's methods, served to its browser code.

    Kodelet starts one process for all users and sends one call at a time::

        service = Service()

        @service.method("name.set", input_schema=NameInput)
        async def set_name(input: NameInput, ctx: ServiceContext) -> str: ...

        if __name__ == "__main__":
            service.run_sync()
    """

    def __init__(self) -> None:
        self._methods: dict[str, _Method] = {}

    def method(
        self,
        name: str,
        *,
        input_schema: SchemaLike = None,
    ) -> Callable[[HandlerT], HandlerT]:
        """Decorate a function that answers ``service.call(name, input)``.

        The function receives the validated input and a :class:`ServiceContext`,
        may be sync or async, and returns a JSON value or a Pydantic model. It is
        cancelled after 30 seconds. Raise :class:`ForbiddenError` or
        :class:`ConflictError` to tell the caller why a call failed; other
        errors reach them only as "plugin service failed".

        Args:
            name: Up to 128 letters, digits, underscores, dots, and dashes,
                starting with a letter but not with ``rpc.``.
            input_schema: Pydantic model or type adapter that validates the
                input. If omitted, a Pydantic annotation on the first parameter
                is used. A JSON Schema mapping is not enforced.

        Raises:
            ValueError: If the name is invalid or already registered.
        """

        if not valid_rpc_method_name(name):
            raise ValueError(f"Invalid service method name: {name}")
        if name in self._methods:
            raise ValueError(f"Duplicate service method: {name}")

        def decorator(func: HandlerT) -> HandlerT:
            schema = input_schema if input_schema is not None else infer_schema_from_callable(func)
            self._methods[name] = _Method(SchemaAdapter(schema), func)
            return func

        return decorator

    async def run(
        self,
        reader: BinaryReader | None = None,
        writer: BinaryWriter | None = None,
    ) -> None:
        """Answer calls until Kodelet closes stdin.

        ``print`` writes to stderr meanwhile, since stdout carries the replies.

        Args:
            reader: Binary input stream. Defaults to ``sys.stdin.buffer``.
            writer: Binary output stream. Defaults to ``sys.stdout.buffer``.

        Raises:
            RuntimeError: If Kodelet did not start this process as a service.
        """

        plugin, data_dir = _environment()
        source = reader or sys.stdin.buffer
        output = writer or sys.stdout.buffer
        with redirect_stdout(sys.stderr):
            while (frame := await asyncio.to_thread(_read_frame, source)) is not None:
                reply = await self._respond(frame, plugin, data_dir, source, output)
                if reply is None:
                    return
                _write_and_flush(output, reply + b"\n")

    def run_sync(self) -> None:
        """Run the service from ``if __name__ == "__main__"`` code."""

        asyncio.run(self.run())

    async def _respond(
        self, frame: bytes, plugin: str, data_dir: Path, source: BinaryReader, output: BinaryWriter,
    ) -> bytes | None:
        if len(frame) > _MAX_MESSAGE_BYTES:
            return _failure(None, -32600, "Request too large")
        try:
            request = json.loads(frame.decode("utf-8"))
        except (ValueError, RecursionError):
            return _failure(None, -32700, "Parse error")
        if (
            not isinstance(request, dict)
            or request.get("jsonrpc") != "2.0"
            or not _is_identifier(request.get("id"))
            or not isinstance(request.get("method"), str)
        ):
            return _failure(None, -32600, "Invalid request")
        request_id, name = request["id"], request["method"]
        try:
            params = request.get("params")
            if not isinstance(params, dict):
                raise ServiceError(-32602, "Invalid params")
            deadline = asyncio.get_running_loop().time() + _CALL_TIMEOUT_SEC
            ctx = _context(
                params.get("context"), plugin, data_dir,
                lambda limit: ServiceRunner(request_id, limit, source, output, deadline),
            )
            try:
                async with asyncio.timeout_at(deadline):
                    result = await self._call(name, params.get("input", {}), ctx)
            finally:
                if ctx.runner is not None:
                    await ctx.runner._close()
            reply = _encode({"jsonrpc": "2.0", "id": request_id, "result": result})
            if len(reply) <= _MAX_MESSAGE_BYTES:
                return reply
            print(f"{name}: the reply exceeds 1 MiB", file=sys.stderr)
        except _UndrainedExchange:
            return None
        except ServiceError as exc:
            return _failure(request_id, exc.code, str(exc))
        except Exception:
            # The caller must not see details, so they go to stderr only.
            traceback.print_exc()
        return _failure(request_id, -32603, "Internal error")

    async def _call(self, name: str, input: Any, ctx: ServiceContext) -> Any:
        method = self._methods.get(name)
        if method is None:
            raise ServiceError(-32601, "Method not found")
        try:
            value = method.schema.validate_value(input)
        except ValidationError:
            raise ServiceError(-32602, "Invalid input") from None
        return to_plain(await maybe_await(method.handler(value, ctx)), exclude_none=False)


class KeyValueStore:
    """JSON values of one user, or of one user in one project."""

    def __init__(self, connection: sqlite3.Connection, user_id: str, project_id: str) -> None:
        self._connection = connection
        self._scope = (user_id, project_id)

    def get(self, key: str, default: Any = None) -> Any:
        """Return the value of ``key``, or ``default`` if it has none."""

        row = self._connection.execute(
            "SELECT value FROM kv WHERE user_id = ? AND project_id = ? AND key = ?",
            (*self._scope, _require_identifier(key)),
        ).fetchone()
        return default if row is None else json.loads(row[0])

    def set(self, key: str, value: Any) -> None:
        """Save a JSON value or a Pydantic model."""

        encoded = _encode(to_plain(value, exclude_none=False)).decode()
        self._connection.execute(
            "INSERT INTO kv (user_id, project_id, key, value) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (user_id, project_id, key) DO UPDATE SET value = excluded.value",
            (*self._scope, _require_identifier(key), encoded),
        )

    def delete(self, key: str) -> bool:
        """Delete a value and return whether it existed."""

        cursor = self._connection.execute(
            "DELETE FROM kv WHERE user_id = ? AND project_id = ? AND key = ?",
            (*self._scope, _require_identifier(key)),
        )
        return cursor.rowcount != 0


class ServiceDatabase:
    """This plugin's key-value database, ``kv.sqlite`` in its data directory.

    The file has the same layout as the one of the TypeScript SDK. Close it when
    the service ends, or use it as a context manager.

    Raises:
        RuntimeError: If Kodelet did not start this process as a service.
    """

    def __init__(self) -> None:
        _, data_dir = _environment()
        # Autocommit, so every change is saved at once.
        self._connection = sqlite3.connect(data_dir / "kv.sqlite", isolation_level=None)
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS kv ("
            "user_id TEXT NOT NULL, project_id TEXT NOT NULL, key TEXT NOT NULL, "
            "value TEXT NOT NULL, PRIMARY KEY (user_id, project_id, key)) WITHOUT ROWID"
        )

    def user(self, ctx: ServiceContext) -> KeyValueStore:
        """Return the caller's values, shared by all projects."""

        return KeyValueStore(self._connection, ctx.user_id, "")

    def project(self, ctx: ServiceContext) -> KeyValueStore:
        """Return the caller's values in the selected project.

        Raises:
            ForbiddenError: If the call did not select a project.
        """

        if not ctx.project_id:
            raise ForbiddenError
        return KeyValueStore(self._connection, ctx.user_id, ctx.project_id)

    def close(self) -> None:
        """Close the database."""

        self._connection.close()

    def __enter__(self) -> ServiceDatabase:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _environment() -> tuple[str, Path]:
    plugin = os.environ.get("KODELET_PLUGIN_NAME", "")
    data_dir = Path(os.environ.get("KODELET_PLUGIN_DATA_DIR", ""))
    if not _PLUGIN_NAME.fullmatch(plugin):
        raise RuntimeError("Expected a valid KODELET_PLUGIN_NAME; Kodelet sets it for services")
    if not data_dir.is_absolute():
        raise RuntimeError("Expected an absolute KODELET_PLUGIN_DATA_DIR")
    return plugin, data_dir


def _context(
    value: Any, plugin: str, data_dir: Path, runner: Callable[[int], ServiceRunner],
) -> ServiceContext:
    value = value if isinstance(value, Mapping) else {}
    roles, project_id = value.get("roles"), value.get("projectId")
    limit = value.get("runnerConcurrency", 1)
    if (
        value.get("plugin") != plugin
        or not _is_identifier(value.get("userId"))
        or not isinstance(roles, list)
        or not all(_is_identifier(role) for role in roles)
        or ("projectId" in value and not _is_identifier(project_id))
        or type(limit) is not int or not 0 < limit < 2**53
    ):
        raise ForbiddenError
    return ServiceContext(
        plugin, value["userId"], tuple(roles), project_id, data_dir,
        runner(limit) if value.get("runner") is True else None,
    )


def _is_control(char: str) -> bool:
    return unicodedata.category(char) in ("Cc", "Cs")


def _is_identifier(value: Any) -> bool:
    return (
        isinstance(value, str)
        and value != ""
        and value == value.strip()
        and not any(_is_control(char) for char in value)
    )


def _require_identifier(key: str) -> str:
    if not _is_identifier(key):
        raise ValueError(f"Invalid key: {key!r}")
    return key


def _encode(value: Any) -> bytes:
    text = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    return text.encode("utf-8")


def _failure(request_id: str | None, code: int, message: str) -> bytes:
    error = {"code": code, "message": message}
    reply = _encode({"jsonrpc": "2.0", "id": request_id, "error": error})
    if len(reply) <= _MAX_MESSAGE_BYTES:
        return reply
    # The request ID alone can leave too little room.
    return _encode({"jsonrpc": "2.0", "id": None, "error": error})


def _read_frame(reader: BinaryReader) -> bytes | None:
    """Read one line without its LF, or ``None`` at the end of the input.

    A line over the limit is returned cut but still over it. An unterminated
    line is never a request.
    """

    line = reader.readline(_MAX_MESSAGE_BYTES + 1)
    if line.endswith(b"\n"):
        return line[:-1]
    if len(line) <= _MAX_MESSAGE_BYTES:
        return None
    while rest := reader.readline(_MAX_MESSAGE_BYTES):
        if rest.endswith(b"\n"):
            return line
    return None


__all__ = [
    "ConflictError",
    "ForbiddenError",
    "KeyValueStore",
    "RunnerError",
    "Service",
    "ServiceContext",
    "ServiceDatabase",
    "ServiceError",
    "ServiceRunner",
]
