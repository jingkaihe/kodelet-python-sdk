"""Runner-only extension methods for trusted web plugins (Kodelet 0.11+)."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, TypeAlias

from pydantic import BaseModel, TypeAdapter, ValidationError

from ._utils import maybe_await, valid_rpc_method_name
from .context import HostRPCError


@dataclass(frozen=True)
class RPCContext:
    """Workspace and caller selected by Kodelet for one runner RPC.

    Use ``cwd`` as the workspace root. Drafts have no ``conversation_id``.
    Only initialization supplies ``config``; the caller cannot override it.
    This isn't an agent session: no UI, reverse RPC, or background leases.
    """

    cwd: str
    runner_id: str
    conversation_id: str | None
    user_id: str
    roles: tuple[str, ...]
    plugin: str
    config: Mapping[str, Any]


RPCSchema: TypeAlias = type[BaseModel] | TypeAdapter[Any]
RPCHandler = Callable[[Any, RPCContext], Awaitable[Any] | Any]


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _context(value: Any, config: Mapping[str, Any]) -> RPCContext:
    if not isinstance(value, dict):
        raise ValueError
    for key in ("cwd", "runnerId", "userId", "plugin", "conversationId"):
        if key == "conversationId" and key not in value:
            continue
        if not isinstance(value.get(key), str) or not value[key]:
            raise ValueError
    roles = value.get("roles")
    if not isinstance(roles, list) or not all(isinstance(role, str) for role in roles):
        raise ValueError
    return RPCContext(
        value["cwd"], value["runnerId"], value.get("conversationId"),
        value["userId"], tuple(roles), value["plugin"], config,
    )


def _adapter(schema: RPCSchema) -> TypeAdapter[Any]:
    if isinstance(schema, TypeAdapter):
        return schema
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return TypeAdapter(schema)
    raise ValueError("RPC schemas must be Pydantic models or TypeAdapters")


@dataclass(frozen=True)
class _Method:
    declaration: dict[str, Any]
    input: TypeAdapter[Any]
    output: TypeAdapter[Any]
    execute: RPCHandler


def _failed() -> HostRPCError:
    return HostRPCError({"code": -32603, "message": "Workspace RPC failed"})


def _invalid_input() -> HostRPCError:
    return HostRPCError({"code": -32602, "message": "Invalid workspace RPC input"})


class WorkspaceRPC:
    """Separate dispatch table, connected only by the installed stdio runtime."""

    def __init__(
        self, initialize_metadata: Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]
    ) -> None:
        self._initialize_metadata = initialize_metadata
        self._methods: dict[str, _Method] = {}
        self._started = False
        self._config: Mapping[str, Any] | None = None

    def register(
        self, name: str, version: int, input_schema: RPCSchema, output_schema: RPCSchema,
        execute: RPCHandler,
    ) -> None:
        if not valid_rpc_method_name(name):
            raise ValueError(f"Invalid RPC method name: {name}")
        if type(version) is not int or not 0 < version < 2**53 or not callable(execute):
            raise ValueError("RPC methods need a positive integer version and an execute handler")
        if self._config is not None:
            raise ValueError("Cannot register RPC methods after initialization")
        if name in self._methods:
            raise ValueError(f"Duplicate RPC registration: {name}")
        inputs, outputs = _adapter(input_schema), _adapter(output_schema)
        declaration = {
            "name": name,
            "version": version,
            "inputSchema": inputs.json_schema(),
            "outputSchema": outputs.json_schema(mode="serialization"),
        }
        json.dumps(declaration, allow_nan=False)
        self._methods[name] = _Method(declaration, inputs, outputs, execute)

    async def dispatch(self, request: Mapping[str, Any]) -> Any:
        method, params = request.get("method"), request.get("params")
        if method == "extension.initialize" and not self._started:
            self._started = True
            try:
                if not isinstance(params, dict):
                    raise ValueError
                extension = params["extension"]
                if extension.get("host", "runner") != "runner":
                    raise ValueError
                metadata = await self._initialize_metadata(params)
                if metadata.get("host", "runner") != "runner":
                    raise ValueError
                config = extension.get("config")
                self._config = _freeze(config if isinstance(config, dict) else {})
                return {
                    **metadata,
                    "rpcMethods": [rpc.declaration for rpc in self._methods.values()],
                    "tools": [], "commands": [], "shortcuts": [], "subscriptions": [],
                }
            except Exception:
                raise _failed() from None
        if method != "extension.rpc.execute":
            raise HostRPCError({"code": -32601, "message": "Unknown JSON-RPC method"})
        try:
            if self._config is None or not isinstance(params, dict):
                raise ValueError
            rpc = self._methods[params["name"]]
            version = params["version"]
            if type(version) is not int or version != rpc.declaration["version"]:
                raise ValueError
            ctx = _context(params["context"], self._config)
            raw = json.dumps(params["input"], allow_nan=False)
        except (KeyError, ValueError, TypeError):
            raise _invalid_input() from None
        try:
            value = rpc.input.validate_json(raw, strict=True)
        except ValidationError:
            raise _invalid_input() from None
        except Exception:
            raise _failed() from None
        try:
            result = await maybe_await(rpc.execute(value, ctx))
            checked = rpc.output.validate_python(result, strict=True)
            output = rpc.output.dump_python(checked, mode="json", by_alias=True)
            json.dumps(output, allow_nan=False)
            return output
        except Exception:
            # Even an extension-raised HostRPCError must not expose a code or payload.
            raise _failed() from None
