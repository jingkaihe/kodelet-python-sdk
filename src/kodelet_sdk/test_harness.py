from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from .api import Entrypoint, Extension, ShortcutResult, create_extension_host
from .context import HostRPCClient, run_with_host_rpc_client


class ExtensionTestHarness:
    """In-process harness for testing extension registrations and handlers."""

    def __init__(self, host: Extension, host_rpc_client: HostRPCClient | None = None) -> None:
        self._host = host
        self._host_rpc_client = host_rpc_client
        self._initialized = False
        self._default_init: dict[str, Any] = {
            "protocolVersion": "2026-05-30",
            "kodelet": {"version": "test"},
            "extension": {
                "id": "test-extension",
                "cwd": os.getcwd(),
                "dataDir": "",
                "config": {},
            },
            "capabilities": {"toolUpdates": True, "shortcuts": {"submit": True}},
        }

    async def initialize(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Initialize the extension with test defaults.

        Args:
            params: Partial initialization parameters. Nested ``extension``
                values are merged with sensible defaults.

        Returns:
            The same initialization result Kodelet would receive.
        """

        params = params or {}
        extension_param = params.get("extension")
        extension = extension_param if isinstance(extension_param, Mapping) else {}
        merged = {
            **self._default_init,
            **dict(params),
            "extension": {
                **self._default_init["extension"],
                **{str(key): value for key, value in extension.items()},
            },
        }
        result = await self._host.initialize(merged)
        self._initialized = True
        return result

    async def execute_tool(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Execute a registered tool through the extension host."""

        await self._ensure_initialized()
        return await run_with_host_rpc_client(
            self._host_rpc_client,
            lambda: self._host.execute_tool(params),
        )

    async def execute_command(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Execute a registered command through the extension host."""

        await self._ensure_initialized()
        return await run_with_host_rpc_client(
            self._host_rpc_client,
            lambda: self._host.execute_command(params),
        )

    async def execute_shortcut(self, params: Mapping[str, Any]) -> ShortcutResult | None:
        """Execute a registered shortcut through the extension host."""

        await self._ensure_initialized()
        return await run_with_host_rpc_client(
            self._host_rpc_client,
            lambda: self._host.execute_shortcut(params),
        )

    async def handle_event(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Dispatch an event to registered event handlers."""

        await self._ensure_initialized()
        return await run_with_host_rpc_client(
            self._host_rpc_client,
            lambda: self._host.handle_event(params),
        )

    async def _ensure_initialized(self) -> None:
        if not self._initialized:
            await self.initialize()


async def create_test_harness(
    entrypoint: Extension | Entrypoint,
    host_rpc_client: HostRPCClient | None = None,
) -> ExtensionTestHarness:
    """Create a test harness for an extension.

    Args:
        entrypoint: Existing extension or registration callable.
        host_rpc_client: Optional fake reverse-RPC client for testing
            ``ctx.ui`` and ``ctx.update`` interactions.

    Returns:
        An :class:`ExtensionTestHarness` ready for initialize/execute/event
        calls.
    """

    host = await create_extension_host(entrypoint)
    return ExtensionTestHarness(host, host_rpc_client)
