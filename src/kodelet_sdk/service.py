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
from collections.abc import Awaitable, Callable, Mapping
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import ValidationError

from ._utils import maybe_await, to_plain
from .runtime import BinaryReader, BinaryWriter
from .schemas import SchemaAdapter, SchemaLike, infer_schema_from_callable

_MAX_MESSAGE_BYTES = 1 << 20
_CALL_TIMEOUT_SEC = 30
_PLUGIN_NAME = re.compile(r"[a-z][a-z0-9-]{0,63}")
_METHOD_NAME = re.compile(r"(?!rpc\.)[A-Za-z][A-Za-z0-9_.-]{0,127}")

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


@dataclass(frozen=True)
class ServiceContext:
    """The caller, as verified by Kodelet, and where this plugin keeps its data.

    ``project_id`` is set when the browser selected a project that the caller
    can read. All users and later versions of the plugin share ``data_dir``.
    """

    plugin: str
    user_id: str
    roles: tuple[str, ...]
    project_id: str | None
    data_dir: Path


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

        if not _METHOD_NAME.fullmatch(name):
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
                reply = await self._respond(frame, plugin, data_dir)
                output.write(reply + b"\n")
                output.flush()

    def run_sync(self) -> None:
        """Run the service from ``if __name__ == "__main__"`` code."""

        asyncio.run(self.run())

    async def _respond(self, frame: bytes, plugin: str, data_dir: Path) -> bytes:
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
            async with asyncio.timeout(_CALL_TIMEOUT_SEC):
                result = await self._call(name, request.get("params"), plugin, data_dir)
            reply = _encode({"jsonrpc": "2.0", "id": request_id, "result": result})
            if len(reply) <= _MAX_MESSAGE_BYTES:
                return reply
            print(f"{name}: the reply exceeds 1 MiB", file=sys.stderr)
        except ServiceError as exc:
            return _failure(request_id, exc.code, str(exc))
        except Exception:
            # The caller must not see details, so they go to stderr only.
            traceback.print_exc()
        return _failure(request_id, -32603, "Internal error")

    async def _call(self, name: str, params: Any, plugin: str, data_dir: Path) -> Any:
        if not isinstance(params, dict):
            raise ServiceError(-32602, "Invalid params")
        ctx = _context(params.get("context"), plugin, data_dir)
        method = self._methods.get(name)
        if method is None:
            raise ServiceError(-32601, "Method not found")
        try:
            value = method.schema.validate(params.get("input", {}))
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


def _context(value: Any, plugin: str, data_dir: Path) -> ServiceContext:
    value = value if isinstance(value, Mapping) else {}
    roles, project_id = value.get("roles"), value.get("projectId")
    if (
        value.get("plugin") != plugin
        or not _is_identifier(value.get("userId"))
        or not isinstance(roles, list)
        or not all(_is_identifier(role) for role in roles)
        or ("projectId" in value and not _is_identifier(project_id))
    ):
        raise ForbiddenError
    return ServiceContext(plugin, value["userId"], tuple(roles), project_id, data_dir)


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
    "Service",
    "ServiceContext",
    "ServiceDatabase",
    "ServiceError",
]
