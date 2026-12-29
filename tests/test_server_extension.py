from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest

from kodelet_sdk import (
    ConversationQueryUnavailableError,
    Extension,
    ExtensionHostKind,
    HostRPCError,
    InitializeParams,
    ToolContext,
    configured_host,
    create_test_harness,
)

SERVER_INIT = {
    "extension": {"id": "central", "host": "daemon"},
    "capabilities": {"conversations": {"query": True}},
}
RESULT = {
    "columns": ["title", "n"],
    "rows": [["One", 1], [None, 2.5]],
    "truncated": False,
    "truncatedCells": 0,
    "indexPending": 0,
    "elapsedMs": 1,
}


class FakeHost:
    def __init__(self, response: Any = RESULT) -> None:
        self.response = response
        self.requests: list[tuple[str, Any]] = []

    async def request(self, method: str, params: Any | None = None) -> Any:
        self.requests.append((method, params))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


async def test_host_comes_from_the_constructor_or_metadata() -> None:
    by_constructor = await create_test_harness(Extension(name="central", host="daemon"))
    assert (await by_constructor.initialize())["host"] == "daemon"

    ext = Extension()
    ext.set_metadata(host="daemon")
    ext.set_metadata({"host": None, "version": "1.0.0"})
    init = await (await create_test_harness(ext)).initialize()
    assert (init["host"], init["version"]) == ("daemon", "1.0.0")

    with pytest.raises(ValueError, match='"runner" or "daemon"'):
        ext.set_metadata(host="server")


@pytest.mark.parametrize(
    ("config", "expected"),
    [(None, "daemon"), ({}, "daemon"), ({"host": None}, "daemon"), ({"host": "runner"}, "runner")],
)
async def test_users_choose_the_host_in_an_initialize_handler(
    config: Mapping[str, Any] | None, expected: str
) -> None:
    ext = Extension()

    @ext.on_initialize
    def choose_host(params: InitializeParams) -> None:
        ext.set_metadata(host=configured_host(params["extension"].get("config"), "daemon"))

    harness = await create_test_harness(ext)
    assert (await harness.initialize({"extension": {"config": config}}))["host"] == expected


@pytest.mark.parametrize("value", ["server", "", 1, ["daemon"]])
def test_configured_host_rejects_other_values(value: Any) -> None:
    fallback: ExtensionHostKind = "runner"
    with pytest.raises(ValueError, match="must be daemon or runner"):
        configured_host({"host": value}, fallback)


def test_runner_id_of_the_call_replaces_the_one_of_the_process() -> None:
    init = {"extension": {"runnerId": "own-runner"}}
    assert ToolContext(init, {"runnerId": "calling-runner"}).runner_id == "calling-runner"
    assert ToolContext(init, {}).runner_id == "own-runner"
    assert ToolContext(SERVER_INIT, {"runnerId": "runner-7"}).runner_id == "runner-7"


def test_server_extension_keeps_the_folder_of_another_machine(tmp_path: Path) -> None:
    folder, link = tmp_path / "folder", tmp_path / "link"
    folder.mkdir()
    link.symlink_to(folder)
    context = {"cwd": str(link)}
    assert ToolContext(SERVER_INIT, context).cwd == str(link)
    assert ToolContext({}, context).cwd == str(folder.resolve())


async def test_query_conversations_sends_a_trimmed_statement_and_its_limits() -> None:
    ext = Extension(host="daemon")

    @ext.tool("ask", description="Ask")
    async def ask(_input: Any, ctx: ToolContext) -> dict[str, Any]:
        assert ctx.can_query_conversations
        await ctx.query_conversations("SELECT 1")
        result = await ctx.query_conversations(" SELECT 2\n", max_rows=2, max_cell_chars=3)
        return {"content": f"{ctx.runner_id}", "structuredContent": result}

    host = FakeHost()
    harness = await create_test_harness(ext, host)
    await harness.initialize(SERVER_INIT)
    result = await harness.execute_tool({"name": "ask", "context": {"runnerId": "runner-7"}})
    assert result == {"content": "runner-7", "structuredContent": RESULT}
    assert host.requests == [
        ("kodelet.conversations.query", {"sql": "SELECT 1"}),
        ("kodelet.conversations.query", {"sql": "SELECT 2", "maxRows": 2, "maxCellChars": 3}),
    ]


async def query(init: Mapping[str, Any], host: FakeHost | None, sql: str = "SELECT 1") -> Any:
    ext = Extension()

    @ext.tool("ask", description="Ask")
    async def ask(_input: Any, ctx: ToolContext) -> Any:
        return {"content": "", "structuredContent": await ctx.query_conversations(sql)}

    harness = await create_test_harness(ext, host)
    await harness.initialize(init)
    return await harness.execute_tool({"name": "ask"})


async def test_query_conversations_needs_a_host_that_answers() -> None:
    host = FakeHost()
    for init in ({}, {"capabilities": {"conversations": {"query": "yes"}}}):
        with pytest.raises(ConversationQueryUnavailableError, match="only to daemon extensions"):
            await query(init, host)
    assert host.requests == []
    with pytest.raises(ConversationQueryUnavailableError):
        await query(SERVER_INIT, None)


async def test_query_conversations_reports_rejected_and_invalid_responses() -> None:
    rejected = HostRPCError({"code": -32000, "message": "no such column: nope"})
    with pytest.raises(HostRPCError, match="no such column"):
        await query(SERVER_INIT, FakeHost(rejected))
    for response in (None, {}, {"columns": ["a"]}, {"columns": None, "rows": []}):
        with pytest.raises(RuntimeError, match="Invalid conversation query response"):
            await query(SERVER_INIT, FakeHost(response))
    with pytest.raises(ValueError, match="non-empty"):
        await query(SERVER_INIT, FakeHost(), " ")


def test_contexts_expose_host_capabilities() -> None:
    init = cast(dict[str, Any], {"capabilities": {"ui": {"widgets": True}}})
    ctx = ToolContext(init)
    assert ctx.capabilities == {"ui": {"widgets": True}}
    cast(dict[str, Any], ctx.capabilities).clear()
    assert ToolContext(init).capabilities == {"ui": {"widgets": True}}
    assert ToolContext(None).capabilities == {}
    assert not ToolContext(None).can_query_conversations
