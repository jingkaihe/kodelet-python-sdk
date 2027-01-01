"""Runner-only extension methods for trusted web plugins (Kodelet 0.11+)."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ._utils import maybe_await, valid_rpc_method_name
from .context import HostRPCError
from .schemas import RPCSchema, validation_adapter

if TYPE_CHECKING:
    from .api import Extension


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

    def required(key: str) -> str:
        item = value.get(key)
        if not isinstance(item, str) or not item:
            raise ValueError
        return item

    roles = value.get("roles")
    if not isinstance(roles, list) or not all(isinstance(role, str) for role in roles):
        raise ValueError
    return RPCContext(
        cwd=required("cwd"), runner_id=required("runnerId"),
        conversation_id=required("conversationId") if "conversationId" in value else None,
        user_id=required("userId"), roles=tuple(roles), plugin=required("plugin"), config=config,
    )


class RPCRegistration:
    """The validators behind one advertised method."""

    def __init__(
        self, name: str, version: int, input_schema: RPCSchema, output_schema: RPCSchema,
        execute: RPCHandler,
    ) -> None:
        if not valid_rpc_method_name(name):
            raise ValueError(f"Invalid RPC method name: {name}")
        if type(version) is not int or not 0 < version < 2**53 or not callable(execute):
            raise ValueError("RPC methods need a positive integer version and an execute handler")
        self.input = validation_adapter(input_schema)
        self.output = validation_adapter(output_schema)
        self.execute = execute
        self.declaration = {
            "name": name,
            "version": version,
            "inputSchema": self.input.json_schema(),
            "outputSchema": self.output.json_schema(mode="serialization"),
        }
        json.dumps(self.declaration, allow_nan=False)


def _failed() -> HostRPCError:
    return HostRPCError({"code": -32603, "message": "Workspace RPC failed"})


class WorkspaceRPC:
    """One dedicated stdio connection. Only registrations belong to the extension."""

    def __init__(self, host: Extension) -> None:
        self._host = host
        self._started = False
        self._config: Mapping[str, Any] | None = None

    async def dispatch(self, request: Mapping[str, Any]) -> Any:
        method, params = request.get("method"), request.get("params")
        if method == "extension.initialize" and not self._started:
            self._started = True
            try:
                return await self._initialize(params)
            except Exception:
                raise _failed() from None
        if method != "extension.rpc.execute":
            raise HostRPCError({"code": -32601, "message": "Unknown JSON-RPC method"})
        try:
            rpc, value, ctx = self._parse(params)
        except (KeyError, ValueError):
            raise HostRPCError({"code": -32602, "message": "Invalid workspace RPC input"}) from None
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

    async def _initialize(self, params: Any) -> dict[str, Any]:
        extension = params["extension"]
        if extension.get("host", "runner") != "runner":
            raise ValueError
        metadata = await self._host._initialize_metadata(params)
        if metadata.get("host", "runner") != "runner":
            raise ValueError
        config = extension.get("config")
        self._config = _freeze(config if isinstance(config, dict) else {})
        return {
            **metadata,
            "rpcMethods": [rpc.declaration for rpc in self._host._rpc_methods.values()],
            "tools": [], "commands": [], "shortcuts": [], "subscriptions": [],
        }

    def _parse(self, params: Any) -> tuple[RPCRegistration, Any, RPCContext]:
        if self._config is None or not isinstance(params, dict):
            raise ValueError
        name, version = params["name"], params["version"]
        if not isinstance(name, str) or type(version) is not int:
            raise ValueError
        rpc = self._host._rpc_methods[name]
        if version != rpc.declaration["version"]:
            raise ValueError
        ctx = _context(params["context"], self._config)
        raw = json.dumps(params["input"], allow_nan=False)
        return rpc, rpc.input.validate_json(raw, strict=True), ctx
