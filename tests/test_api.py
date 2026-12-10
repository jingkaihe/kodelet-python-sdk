from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable
from copy import deepcopy
from pathlib import Path
from types import CoroutineType
from typing import TYPE_CHECKING, Any, assert_type, cast

import pytest

from kodelet_sdk import (
    AgentFinishedEvent,
    AgentInitEvent,
    BackgroundTaskLease,
    BaseModel,
    BrowserConnection,
    BrowserContext,
    CommandContext,
    CommandResult,
    ConversationForkUnavailableError,
    EventContext,
    EventName,
    EventResult,
    Extension,
    FollowUp,
    HostRPCError,
    InitializeParams,
    Jinja2,
    JSONSchema,
    Pydantic,
    ShortcutContext,
    ShortcutResult,
    ShortcutSubmitResult,
    ToolAttachment,
    ToolCallEvent,
    ToolContext,
    ToolExecutionResult,
    ToolInputSchema,
    ToolPresentation,
    ToolUpdateEvent,
    UIConfirmRequest,
    UIFrameLine,
    UIInputRequest,
    UIMargin,
    UINotifyRequest,
    UISelectRequest,
    UIStyle,
    UISurfaceOpenOptions,
    UITranscriptAppendRequest,
    UIWidgetPlacement,
    create_test_harness,
    define_extension,
    pydantic,
    render_template,
    run_with_host_rpc_client,
)


class WeatherInput(BaseModel):
    location: str


async def test_agent_finished_event() -> None:
    ext = Extension()
    event_name: EventName = "agent.finished"
    payload = {"status": "canceled", "reason": "canceled", "error": "context canceled"}
    received: list[dict[str, Any]] = []

    @ext.on(event_name)
    def finished(event: AgentFinishedEvent, ctx: EventContext) -> None:
        assert event.event == event_name
        assert event.status == payload["status"]
        assert event.get("reason") == payload.get("reason")
        assert event.get("error") == payload.get("error")
        assert ctx.conversation_id == "finished-conversation"
        received.append(dict(event))

    harness = await create_test_harness(ext)
    init = await harness.initialize({"extension": {"id": "cleanup", "cwd": os.getcwd()}})
    assert init["subscriptions"] == [{"event": event_name, "priority": 0}]
    result = await harness.handle_event(
        {
            "id": "finished-1",
            "event": event_name,
            "payload": payload,
            "context": {"conversationId": "finished-conversation"},
        }
    )
    assert result == {}
    assert received == [{"id": "finished-1", "event": event_name, **payload}]


@pytest.mark.asyncio
async def test_empty_extension_registration_shape() -> None:
    assert await Extension(name="empty", version="1.0.0").initialize({}) == {
        "name": "empty",
        "version": "1.0.0",
        "tools": [],
        "commands": [],
        "shortcuts": [],
        "subscriptions": [],
    }


@pytest.mark.asyncio
async def test_remote_profile_manifest_roundtrip_and_snapshot_isolation() -> None:
    ext = Extension(name="code-search")
    options: dict[str, Any] = {
        "provider": "openai",
        "model": "gpt-5.6-luna",
        "reasoning_effort": "none",
        "weak_model": "gpt-5.6-luna",
        "max_tokens": 4096,
        "weak_model_max_tokens": 1024,
        "thinking_budget_tokens": 0,
        "openai": {
            "platform": "codex",
            "api_mode": "responses",
            "service_tier": "fast",
        },
        "hidden": True,
    }
    assert ext.register_profile("search", **options) == "search"
    options["model"] = "changed"
    options["openai"]["service_tier"] = "scale"
    anthropic = {"platform": "anthropic"}
    assert ext.register_profile(
        "visible",
        provider="anthropic",
        model="claude-sonnet-4-6",
        anthropic=anthropic,
        anthropic_api_access="subscription",
        hidden=False,
    ) == "visible"
    anthropic["platform"] = "copilot"
    ext.register_profile(
        "standard",
        provider="openai",
        model="gpt-5.6-luna",
    )
    params = {"capabilities": {"profiles": {"remote": True}}}
    manifest = await ext.initialize(params)
    expected = [
        {
            "name": "search",
            "options": {
                "provider": "openai",
                "model": "gpt-5.6-luna",
                "reasoning_effort": "none",
                "weak_model": "gpt-5.6-luna",
                "max_tokens": 4096,
                "weak_model_max_tokens": 1024,
                "thinking_budget_tokens": 0,
                "openai": {
                    "platform": "codex",
                    "api_mode": "responses",
                    "service_tier": "fast",
                },
            },
            "hidden": True,
        },
        {
            "name": "visible",
            "options": {
                "provider": "anthropic",
                "model": "claude-sonnet-4-6",
                "anthropic": {"platform": "anthropic"},
                "anthropic_api_access": "subscription",
            },
            "hidden": False,
        },
        {
            "name": "standard",
            "options": {
                "provider": "openai",
                "model": "gpt-5.6-luna",
            },
            "hidden": False,
        },
    ]
    assert json.loads(json.dumps(manifest))["profiles"] == expected
    assert manifest["name"] == "code-search"
    manifest["profiles"][0]["options"]["model"] = "mutated"
    manifest["profiles"][0]["options"]["openai"]["platform"] = "openai"
    manifest["profiles"][1]["options"]["anthropic"]["platform"] = "copilot"
    manifest["profiles"][0]["hidden"] = False
    manifest["profiles"].pop()
    assert (await ext.initialize(params))["profiles"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic", "google"])
async def test_remote_profiles_preserve_native_profile_json(provider: str) -> None:
    ext = Extension()
    settings: dict[str, Any] = {
        "platform": {"openai": "codex", "anthropic": "copilot", "google": "vertex"}[provider],
        "api_mode": "chat_completions",
        "service_tier": "custom-tier",
        "base_url": "https://provider.invalid",
        "api_key": "test-key",
        "api_key_env_var": "PROVIDER_KEY",
        "account": "work",
        "future_setting": {"values": [True, None, 1.5, "value"], "optional": None},
    }
    expected_settings = json.loads(json.dumps(settings))
    arguments: dict[str, Any] = {
        "provider": provider,
        "model": "test-model",
        "allowed_tools": ["file_read"],
        "enable_fs_search_tools": False,
        "skills": {"enabled": False},
        "retry": {"attempts": 0},
        "compact_ratio": 0.75,
        "future_setting": None,
        provider: settings,
    }
    if provider == "anthropic":
        arguments["anthropic_api_access"] = "subscription"
        arguments["anthropic_account"] = "work"
    assert ext.register_profile("search", **arguments) == "search"
    settings["future_setting"]["values"].append("mutated-input")
    params = {"capabilities": {"profiles": {"remote": True}}}
    manifest = await ext.initialize(params)
    expected = [{
        "name": "search",
        "options": {
            **arguments,
            provider: expected_settings,
        },
        "hidden": False,
    }]
    assert json.loads(json.dumps(manifest))["profiles"] == expected
    manifest["profiles"][0]["options"][provider]["future_setting"]["values"].append("mutated-output")
    assert (await ext.initialize(params))["profiles"] == expected
    arguments[provider] = {}
    ext.register_profile("empty", **arguments)
    assert (await ext.initialize(params))["profiles"][1]["options"][provider] == {}


@pytest.mark.parametrize("name", ["", "a/b", "a b", "-search", "_search", ".search",
                                  "écho", "search\n", "a\x00b", "a" * 129])
def test_remote_profiles_reject_invalid_names(name: str) -> None:
    with pytest.raises(ValueError, match="slug"):
        Extension().register_profile(
            name,
            provider="openai",
            model="gpt-5.6-luna",
        )


@pytest.mark.parametrize("name", ["default", "DEFAULT", "Default"])
def test_remote_profiles_reject_reserved_names(name: str) -> None:
    with pytest.raises(ValueError, match="reserved"):
        Extension().register_profile(
            name,
            provider="openai",
            model="gpt-5.6-luna",
        )


@pytest.mark.asyncio
async def test_remote_profiles_are_independent_of_extension_metadata() -> None:
    ext = Extension()
    profile = ext.register_profile(
        "search",
        provider="openai",
        model="gpt-5.6-luna",
    )
    assert profile == "search"
    params = {"capabilities": {"profiles": {"remote": True}}}
    manifest = await ext.initialize(params)
    for name in ("code-search", "default", "renamed extension"):
        ext.set_metadata(
            name=name,
            version="2",
        )
        updated = await ext.initialize(params)
        assert updated["name"] == name
        assert updated["version"] == "2"
        assert updated["profiles"] == manifest["profiles"]
        assert updated["profiles"][0]["name"] == profile
    with pytest.raises(ValueError, match="Duplicate"):
        ext.register_profile(
            "search",
            provider="openai",
            model="different",
        )
    assert (await ext.initialize(params))["profiles"] == manifest["profiles"]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["A", "A" + "a" * 127, "0" + "._-" * 42 + "z"])
async def test_remote_profiles_accept_slug_boundaries(name: str) -> None:
    ext = Extension()
    assert ext.register_profile(
        name,
        provider="openai",
        model="gpt-5.6-luna",
        reasoning_effort="none",
    ) == name
    manifest = await ext.initialize({"capabilities": {"profiles": {"remote": True}}})
    assert manifest["profiles"] == [
        {
            "name": name,
            "options": {
                "provider": "openai",
                "model": "gpt-5.6-luna",
                "reasoning_effort": "none",
            },
            "hidden": False,
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [
    {"provider": "unknown"}, {"provider": None},
    {"model": ""}, {"model": None}, {"model": " \n"}, {"model": "a\x00b"}, {"model": 123},
    {"hidden": "false"}, {"hidden": 0}, {"hidden": None},
    {"future_setting": object()}, {"openai": {1: "non-string-key"}},
    {"future_setting": {"nested": float("nan")}},
])
async def test_remote_profiles_reject_invalid_identity_or_non_json(
    options: dict[str, Any],
) -> None:
    ext = Extension(name="code-search")
    arguments: dict[str, Any] = {
        "provider": "openai",
        "model": "gpt-5.6-luna",
        **options,
    }
    with pytest.raises(ValueError):
        ext.register_profile("search", **arguments)
    assert "profiles" not in await ext.initialize({})


@pytest.mark.parametrize("options", [{}, {"provider": "openai"}, {"model": "gpt-5.6-luna"}])
def test_remote_profiles_require_provider_and_model(options: dict[str, Any]) -> None:
    with pytest.raises(TypeError):
        Extension(name="code-search").register_profile("search", **options)


@pytest.mark.asyncio
@pytest.mark.parametrize("capabilities", [
    None, {}, {"profiles": None}, {"profiles": {}}, {"profiles": []},
    {"profiles": {"remote": False}}, {"profiles": {"remote": "true"}},
    {"profiles": {"remote": 1}},
])
async def test_remote_profiles_require_explicit_host_support(capabilities: Any) -> None:
    params = {} if capabilities is None else {"capabilities": capabilities}
    ext = Extension(name="code-search")
    ext.register_profile(
        "search",
        provider="openai",
        model="gpt-5.6-luna",
    )
    with pytest.raises(RuntimeError, match="update the Kodelet daemon and runner"):
        await ext.initialize(params)
    assert "profiles" not in await Extension(name="ordinary").initialize(params)


@pytest.mark.asyncio
async def test_on_initialize_registers_tools_and_profiles_from_config() -> None:
    def entrypoint(ext: Extension) -> None:
        @ext.tool("status", description="Status")
        def status(_input: Any, _ctx: ToolContext) -> str:
            return "ok"

        @ext.on_initialize
        async def configure(params: InitializeParams) -> None:
            await asyncio.sleep(0)
            config = params.get("extension", {}).get("config", {})
            if config.get("allow_writes") is True:
                envs = [str(item) for item in config.get("environments", [])]
                ext.register_tool(
                    name="deploy",
                    description="Deploy to one of: " + ", ".join(envs),
                    input_schema={"type": "object", "properties": {"env": {"type": "string"}}},
                    execute=lambda data, _ctx: "deployed " + str(data["env"]),
                )
            if isinstance(config.get("model"), str):
                ext.register_profile(
                    "review",
                    provider="google",
                    model=config["model"],
                    hidden=True,
                )

    configured = await create_test_harness(entrypoint)
    init = await configured.initialize({
        "extension": {
            "id": "deploy",
            "config": {
                "allow_writes": True,
                "environments": ["staging", "production"],
                "model": "gemini-3.8-flash",
            },
        },
        "capabilities": {"profiles": {"remote": True}},
    })
    assert [(tool["name"], tool["description"]) for tool in init["tools"]] == [
        ("status", "Status"),
        ("deploy", "Deploy to one of: staging, production"),
    ]
    assert init["profiles"] == [{
        "name": "review",
        "options": {"provider": "google", "model": "gemini-3.8-flash"},
        "hidden": True,
    }]
    assert await configured.execute_tool({"name": "deploy", "input": {"env": "staging"}}) == {
        "content": "deployed staging",
    }

    unconfigured = await create_test_harness(entrypoint)
    plain = await unconfigured.initialize()
    assert [tool["name"] for tool in plain["tools"]] == ["status"]
    assert "profiles" not in plain


@pytest.mark.asyncio
async def test_on_initialize_runs_once_in_order_and_caches_failure() -> None:
    calls: list[str] = []
    first_started = asyncio.Event()
    gate = asyncio.Event()
    ext = Extension()

    @ext.on_initialize()
    async def first(params: InitializeParams) -> None:
        calls.append("first:" + params.get("extension", {}).get("id", ""))
        first_started.set()
        await gate.wait()
        ext.register_tool(name="late", description="Late", execute=lambda _i, _c: "late")

    def second() -> None:
        calls.append("second")
        ext.on_initialize(lambda _p: calls.append("added during init"))

    ext.on_initialize(second)
    params = {"protocolVersion": "test", "extension": {"id": "ordered"}}
    pending = [
        asyncio.create_task(ext.initialize(params)),
        asyncio.create_task(ext.initialize({"extension": {"id": "concurrent"}})),
    ]
    await asyncio.wait_for(first_started.wait(), timeout=2)
    assert calls == ["first:ordered"]
    gate.set()
    results = await asyncio.gather(*pending)
    assert [[tool["name"] for tool in result["tools"]] for result in results] == [
        ["late"],
        ["late"],
    ]
    assert [tool["name"] for tool in (await ext.initialize(params))["tools"]] == ["late"]
    assert calls == ["first:ordered", "second"]
    with pytest.raises(TypeError, match="on_initialize requires a callable"):
        ext.on_initialize(cast(Any, None))

    fail_calls = 0

    def failing(failing_ext: Extension) -> None:
        failing_ext.register_tool(name="noop", description="Noop", execute=lambda _i, _c: "noop")

        @failing_ext.on_initialize
        def fail(_params: InitializeParams) -> None:
            nonlocal fail_calls
            fail_calls += 1
            raise ValueError("invalid config")

    harness = await create_test_harness(failing)
    with pytest.raises(ValueError, match="invalid config"):
        await harness.initialize()
    with pytest.raises(ValueError, match="invalid config"):
        await harness.initialize()
    with pytest.raises(ValueError, match="invalid config"):
        await harness.execute_tool({"name": "noop", "input": {}})
    assert fail_calls == 1

    profile_ext = Extension()
    profile_ext.on_initialize(
        lambda _p: profile_ext.register_profile("review", provider="openai", model="gpt-5.6-luna")
    )
    with pytest.raises(RuntimeError, match="update the Kodelet daemon and runner"):
        await profile_ext.initialize({"protocolVersion": "test", "extension": {"id": "test"}})


def test_reexports_pydantic_and_jinja2() -> None:
    class Model(Pydantic.BaseModel):
        name: str = Pydantic.Field(min_length=1)

    assert pydantic is Pydantic
    assert Model(name="kodelet").name == "kodelet"
    assert Jinja2.Template("Hello {{ name }}").render(name="Kodelet") == "Hello Kodelet"


@pytest.mark.parametrize("inline,failed", [(False, False), (True, True)])
async def test_image_attachment_result_passthrough(inline: bool, failed: bool) -> None:
    attachment: ToolAttachment
    if inline:
        attachment = {
            "type": "image",
            "data": (
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0l"
                "EQVR42mP8/x8AAwMCAO+aX1sAAAAASUVORK5CYII="
            ),
            "mimeType": "image/png",
        }
    else:
        attachment = {
            "type": "image",
            "path": "/runner/generated.png",
            "filename": "generated.png",
            "mimeType": "image/png",
            "alt": "Generated illustration",
        }
    expected: ToolExecutionResult = {
        "content": "Generated an illustration",
        "structuredContent": {"complete": not failed},
        "attachments": [attachment],
    }
    if failed:
        expected["error"] = "Partial generation failure"
    ext = Extension()

    @ext.tool("generate_image", description="Generate an image", input_schema={"type": "object"})
    async def generate_image(_input: Any, _ctx: ToolContext) -> ToolExecutionResult:
        return expected

    harness = await create_test_harness(ext)
    result = await harness.execute_tool({"name": "generate_image", "input": {}})
    assert result == expected


async def test_tool_output_schema_snapshot_and_structured_result() -> None:
    output_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"value": {"type": ["string", "null"], "default": None}},
        "additionalProperties": False,
    }
    expected_schema = deepcopy(output_schema)
    expected: ToolExecutionResult = {
        "content": "Human readable summary",
        "data": {"presentation": {"summary": "Summary"}},
        "structuredContent": {"value": None},
    }
    ext = Extension()

    def execute(_input: Any, _ctx: ToolContext) -> ToolExecutionResult:
        return expected

    ext.register_tool(
        name="structured", description="Structured output", input_schema={},
        output_schema=output_schema, group="mcp/server_with_underscores",
        short="Return a structured value.", execute=execute,
    )
    output_schema["properties"]["value"]["type"].append("mutated-input")
    harness = await create_test_harness(ext)
    tool = (await harness.initialize())["tools"][0]
    assert tool["outputSchema"] == expected_schema
    assert tool["group"] == "mcp/server_with_underscores"
    assert tool["short"] == "Return a structured value."
    tool["outputSchema"]["properties"]["value"] = "mutated-output"
    assert (await harness.initialize())["tools"][0]["outputSchema"] == expected_schema
    assert await harness.execute_tool({"name": "structured", "input": {}}) == expected


@pytest.mark.parametrize("value", [False, 0, "", None, [1, False, None, {"value": None}]])
async def test_structured_results_preserve_json_values(value: Any) -> None:
    ext = Extension()

    @ext.tool("value")
    def execute() -> ToolExecutionResult:
        return {"content": "summary", "structuredContent": value}

    harness = await create_test_harness(ext)
    tool = (await harness.initialize())["tools"][0]
    assert not {"outputSchema", "group", "short"}.intersection(tool)
    assert await harness.execute_tool({"name": "value", "input": {}}) == {
        "content": "summary", "structuredContent": value,
    }


async def test_structured_result_preserves_nulls_in_pydantic_models() -> None:
    class Value(BaseModel):
        value: str | None = None

    class Result(BaseModel):
        content: str = "summary"
        structuredContent: Value = Value()

    ext = Extension()

    @ext.tool("model")
    def execute() -> Result:
        return Result()

    harness = await create_test_harness(ext)
    assert await harness.execute_tool({"name": "model", "input": {}}) == {
        "content": "summary", "structuredContent": {"value": None},
    }


def test_public_typing_surface() -> None:
    ext = Extension()
    update_event_name: EventName = "tool.update"
    assert update_event_name == "tool.update"
    presentation: ToolPresentation = {
        "summary": "Echo complete",
        "body": "Returned `hello`.",
        "format": "markdown",
    }
    presented_result: ToolExecutionResult = {
        "content": "hello",
        "data": {"presentation": presentation, "source": "typing-test"},
    }
    assert_type(presentation, ToolPresentation)
    assert_type(presented_result, ToolExecutionResult)
    assert presented_result["data"]["presentation"] == presentation
    style: UIStyle = {"foreground": "#00ff00", "bold": True}
    frame_line: UIFrameLine = {"spans": [{"text": "ready", "style": style}]}
    margin: UIMargin = {"top": 1, "bottom": 1}
    surface_options: UISurfaceOpenOptions = {
        "id": "status",
        "initialLines": [frame_line],
        "width": "75%",
        "anchor": "center",
        "margin": margin,
    }
    transcript: UITranscriptAppendRequest = {"title": "Saved", "message": "drawing.png"}
    placement: UIWidgetPlacement = "belowComposer"
    assert surface_options["id"] == "status"
    assert transcript["message"] == "drawing.png"
    assert placement == "belowComposer"

    class EchoInput(BaseModel):
        text: str

    @ext.tool("echo", description="Echo", input_schema=EchoInput)
    async def echo(input: EchoInput, ctx: ToolContext) -> ToolExecutionResult:
        request: UIInputRequest = {"title": "Text", "required": True}
        answer = await ctx.ui.input(request)
        assert_type(answer, str | None)
        return {"content": input.text}

    echo_handler: Callable[[EchoInput, ToolContext], Awaitable[ToolExecutionResult]] = echo
    assert echo_handler is echo
    if TYPE_CHECKING:
        echo_result = echo(EchoInput(text="hello"), ToolContext(None))
        assert_type(echo_result, CoroutineType[Any, Any, ToolExecutionResult])

    @ext.command("ask", description="Ask", input_schema=EchoInput)
    async def ask(input: EchoInput, ctx: CommandContext) -> CommandResult:
        confirm: UIConfirmRequest = {"title": "Continue?"}
        select: UISelectRequest = {"title": "Pick", "options": ["A", "B"]}
        notify: UINotifyRequest = {"message": "Done"}
        confirmed = await ctx.ui.confirm(confirm)
        selection = await ctx.ui.select(select)
        await ctx.ui.notify(notify)
        assert_type(confirmed, bool)
        assert_type(selection, str | None)
        return {"action": "respond", "response": f"{ctx.input['commandName']}: {input.text}"}

    ask_handler: Callable[[EchoInput, CommandContext], Awaitable[CommandResult]] = ask
    assert ask_handler is ask
    if TYPE_CHECKING:
        ask_result = ask(
            EchoInput(text="hello"),
            CommandContext(
                None,
                None,
                {"raw": "/ask", "commandName": "ask", "args": [], "flags": {}},
            ),
        )
        assert_type(ask_result, CoroutineType[Any, Any, CommandResult])

    @ext.shortcut("ctrl+alt+r", description="Refresh project context")
    async def refresh(ctx: ShortcutContext) -> ShortcutResult:
        assert_type(ctx.cwd, str)
        return {"action": "submit", "message": "/refresh"}

    refresh_handler: Callable[[ShortcutContext], Awaitable[ShortcutResult]] = refresh
    assert refresh_handler is refresh
    if TYPE_CHECKING:
        refresh_result = refresh(ShortcutContext(None))
        assert_type(refresh_result, CoroutineType[Any, Any, ShortcutResult])
        submit_result: ShortcutSubmitResult = {"action": "submit", "message": "/refresh"}
        assert_type(submit_result, ShortcutSubmitResult)

    @ext.on("tool.call")
    def approve(event: ToolCallEvent, _ctx: EventContext) -> EventResult:
        assert_type(event.tool.name, str)
        return {"message": event.tool.name}

    approve_handler: Callable[[ToolCallEvent, EventContext], EventResult] = approve
    assert approve_handler is approve
    if TYPE_CHECKING:
        approve_result = approve(
            ToolCallEvent(
                {
                    "id": "evt",
                    "event": "tool.call",
                    "tool": {"name": "bash", "callId": "call", "input": {}},
                }
            ),
            EventContext(None),
        )
        assert_type(approve_result, EventResult)

    @ext.on("tool.update")
    def sanitize_update(event: ToolUpdateEvent, _ctx: EventContext) -> EventResult:
        assert_type(event.tool.name, str)
        assert_type(event.tool.output, Any)
        return {"output": event.tool.output}

    update_handler: Callable[[ToolUpdateEvent, EventContext], EventResult] = sanitize_update
    assert update_handler is sanitize_update
    if TYPE_CHECKING:
        update_result = sanitize_update(
            ToolUpdateEvent(
                {
                    "id": "evt",
                    "event": "tool.update",
                    "tool": {
                        "name": "bash",
                        "callId": "call",
                        "input": {},
                        "output": {"content": "partial"},
                    },
                }
            ),
            EventContext(None),
        )
        assert_type(update_result, EventResult)


@pytest.mark.asyncio
async def test_registers_tools_commands_events_and_executes_handlers() -> None:
    shortcut_context: dict[str, str | None] = {}

    async def entrypoint(ext: Extension) -> None:
        ext.set_metadata(name="weather", version="0.1.0")

        @ext.tool(
            "get_weather",
            description="Get weather",
            input_schema=WeatherInput,
            timeout_in_sec=600,
        )
        async def get_weather(input: WeatherInput, _ctx: Any) -> dict[str, Any]:
            return {
                "content": f"Weather for {input.location}",
                "data": {"location": input.location},
            }

        class DoctorInput(BaseModel):
            verbose: bool = False

        @ext.command(
            "doctor",
            aliases=["/doctor"],
            description="Inspect extension health",
            input_schema=DoctorInput,
            timeout_in_sec=30,
        )
        async def doctor(input: DoctorInput, ctx: Any) -> dict[str, str]:
            return {
                "action": "respond",
                "response": f"{ctx.input['commandName']}: {'healthy' if input.verbose else 'ok'}",
            }

        @ext.shortcut("option+control+r", description="Refresh project context")
        async def refresh(ctx: ShortcutContext) -> ShortcutResult:
            shortcut_context.update(
                {
                    "conversation_id": ctx.conversation_id,
                    "cwd": ctx.cwd,
                    "profile": ctx.profile,
                    "recipe_name": ctx.recipe_name,
                    "invoked_by": ctx.invoked_by,
                }
            )
            return {"action": "submit", "message": "/refresh"}

        @ext.on("tool.call", priority=10, timeout_in_sec=5)
        async def rewrite_weather(event: Any, _ctx: Any) -> dict[str, Any] | None:
            if event.tool.name == "get_weather":
                return {"input": {"location": "Paris"}}
            return None

        @ext.on("agent.end")
        def agent_end(_event: Any, _ctx: Any) -> dict[str, list[str]]:
            return {"followUpMessages": ["inspect tests"]}

    harness = await create_test_harness(define_extension(entrypoint))
    init = await harness.initialize({"extension": {"id": "weather", "cwd": os.getcwd()}})

    assert init["name"] == "weather"
    assert init["version"] == "0.1.0"
    assert init["tools"][0]["name"] == "get_weather"
    assert init["tools"][0]["timeoutInSec"] == 600
    assert init["tools"][0]["inputSchema"]["type"] == "object"
    assert init["commands"][0]["name"] == "doctor"
    assert init["commands"][0]["timeoutInSec"] == 30
    assert init["shortcuts"] == [{"key": "ctrl+alt+r", "description": "Refresh project context"}]
    assert init["subscriptions"] == [
        {"event": "tool.call", "priority": 10, "timeoutInSec": 5},
        {"event": "agent.end", "priority": 0},
    ]

    tool_result = await harness.execute_tool(
        {"name": "get_weather", "input": {"location": "London"}}
    )
    assert tool_result == {"content": "Weather for London", "data": {"location": "London"}}

    command_result = await harness.execute_command(
        {
            "name": "/doctor",
            "input": {"verbose": True},
            "invocation": {
                "raw": "/doctor verbose=true",
                "commandName": "doctor",
                "args": ["verbose=true"],
                "flags": {"verbose": "true"},
            },
        }
    )
    assert command_result == {"action": "respond", "response": "doctor: healthy"}

    assert await harness.execute_shortcut(
        {
            "key": "ALT+CTRL+R",
            "context": {
                "conversationId": "conv-shortcut",
                "cwd": os.getcwd(),
                "profile": "default",
                "recipeName": "review",
                "invokedBy": "main",
            },
        }
    ) == {"action": "submit", "message": "/refresh"}
    assert shortcut_context == {
        "conversation_id": "conv-shortcut",
        "cwd": os.getcwd(),
        "profile": "default",
        "recipe_name": "review",
        "invoked_by": "main",
    }

    event_result = await harness.handle_event(
        {
            "id": "evt_1",
            "event": "tool.call",
            "payload": {"tool": {"name": "get_weather", "input": {"location": "London"}}},
        }
    )
    assert event_result == {"input": {"location": "Paris"}}

    agent_end_result = await harness.handle_event(
        {
            "id": "evt_2",
            "event": "agent.end",
            "payload": {"messages": [{"role": "assistant", "content": "done"}]},
        }
    )
    assert agent_end_result == {"followUpMessages": ["inspect tests"]}


@pytest.mark.parametrize(
    ("event_name", "payload"),
    [
        ("turn.end", {"response": "", "turnNumber": 1}),
        ("turn.end", {"response": "Done", "turnNumber": 2}),
        ("agent.end", {"messages": []}),
    ],
)
async def test_follow_ups_aggregate_by_priority_and_registration_order(
    event_name: str, payload: dict[str, Any],
) -> None:
    ext = Extension()
    high: FollowUp = {
        "text": "new mail", "visibility": "hidden",
        "key": "mailbox:owner:contact", "revision": 42,
    }
    low: FollowUp = {"text": "visible notification"}
    last: FollowUp = {"text": "another notification", "visibility": "visible"}

    @ext.on(event_name)
    def low_priority(_event: Any, _ctx: EventContext) -> EventResult:
        return {"followUps": [low], "followUpMessages": ["legacy low"]}

    @ext.on(event_name, priority=10)
    async def high_priority(event: Any, _ctx: EventContext) -> EventResult:
        assert event.event == event_name
        for key, value in payload.items():
            assert event[key] == value
        return {"followUps": (high,), "followUpMessages": ("legacy high",)}

    @ext.on(event_name)
    def same_priority(_event: Any, _ctx: EventContext) -> EventResult:
        return {"followUps": [last]}

    @ext.on(event_name)
    def observer(_event: Any, _ctx: EventContext) -> None:
        return None

    @ext.on(event_name)
    def empty_follow_ups(_event: Any, _ctx: EventContext) -> EventResult:
        return {"followUps": [], "followUpMessages": []}

    harness = await create_test_harness(ext)
    result = await harness.handle_event({
        "id": "follow-up", "event": event_name, "payload": payload,
    })
    assert result == {
        "followUps": [high, low, last],
        "followUpMessages": ["legacy high", "legacy low"],
    }
    assert low == {"text": "visible notification"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("shortcut", "expected"),
    [
        ("Control+R", "ctrl+r"),
        ("option+p", "alt+p"),
        ("ALT+5", "alt+5"),
        ("option+control+r", "ctrl+alt+r"),
        ("F12", "f12"),
    ],
)
async def test_normalizes_supported_shortcut_forms(shortcut: str, expected: str) -> None:
    ext = Extension()

    def handler(_ctx: ShortcutContext) -> None:
        return None

    ext.register_shortcut(shortcut, handler=handler)
    init = await ext.initialize({"extension": {"id": "shortcut"}})
    assert init["shortcuts"] == [{"key": expected}]


def test_rejects_duplicate_shortcut_registrations() -> None:
    ext = Extension()

    def handler(_ctx: ShortcutContext) -> None:
        return None

    ext.register_shortcut("ctrl+alt+r", handler=handler)
    with pytest.raises(
        ValueError, match=r"Duplicate extension shortcut registration: ctrl\+alt\+r"
    ):
        ext.register_shortcut("option+control+r", handler=handler)


@pytest.mark.parametrize(
    "shortcut",
    [
        "",
        "r",
        "shift+r",
        "ctrl+shift+r",
        "command+r",
        "ctrl+r extra",
        "ctrl+ctrl+r",
        "ctrl+i",
        "ctrl+m",
        "ctrl+alt+i",
        "ctrl+1",
        "alt+space",
        "alt+f5",
        "ctrl+up",
        "f13",
        "ctrl+unknown",
        "ctrl+é",
        "alt+İ",
        "alt+K",
    ],
)
def test_rejects_unsupported_and_terminal_ambiguous_shortcuts(shortcut: str) -> None:
    ext = Extension()

    def handler(_ctx: ShortcutContext) -> None:
        return None

    with pytest.raises(
        ValueError,
        match=(
            r"Extension shortcut key is required|"
            r"Invalid extension shortcut|"
            r"Unsupported extension shortcut"
        ),
    ):
        ext.register_shortcut(shortcut, handler=handler)


@pytest.mark.asyncio
async def test_execute_shortcut_rejects_unknown_key() -> None:
    harness = await create_test_harness(Extension())
    with pytest.raises(ValueError, match=r"Unknown extension shortcut: ctrl\+r"):
        await harness.execute_shortcut({"key": "ctrl+r"})


@pytest.mark.asyncio
async def test_shortcut_submit_requires_host_capability() -> None:
    ext = Extension()

    @ext.shortcut("ctrl+r")
    def refresh(_ctx: ShortcutContext) -> ShortcutResult:
        return {"action": "submit", "message": "/refresh"}

    harness = await create_test_harness(ext)
    await harness.initialize({"capabilities": {}})

    with pytest.raises(
        RuntimeError,
        match="Shortcut submit results are not supported by this host",
    ):
        await harness.execute_shortcut({"key": "ctrl+r"})


@pytest.mark.asyncio
async def test_shortcut_without_result_remains_supported() -> None:
    ext = Extension()

    @ext.shortcut("ctrl+r")
    def refresh(_ctx: ShortcutContext) -> None:
        return None

    harness = await create_test_harness(ext)
    await harness.initialize({"capabilities": {}})

    assert await harness.execute_shortcut({"key": "ctrl+r"}) is None


@pytest.mark.asyncio
async def test_raw_json_schema_is_preserved_and_input_is_passed_through() -> None:
    ext = Extension()
    raw_schema: JSONSchema = {
        "type": "object",
        "description": "Raw JSON Schema",
        "properties": {
            "mode": {"type": "string", "enum": ["fast", "safe"]},
            "target": {"type": ["string", "null"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10},
        },
        "required": ["mode"],
        "additionalProperties": False,
        "oneOf": [
            {"properties": {"mode": {"const": "fast"}}},
            {"properties": {"mode": {"const": "safe"}}},
        ],
        "x-kodelet-test": {"preserved": True},
    }
    tool_schema: ToolInputSchema = raw_schema
    received: list[Any] = []

    @ext.tool("raw_schema", description="Raw schema", input_schema=tool_schema)
    async def raw_schema_tool(input: Any, _ctx: ToolContext) -> str:
        received.append(input)
        return json.dumps(input, sort_keys=True)

    harness = await create_test_harness(ext)
    init = await harness.initialize()
    assert init["tools"][0]["inputSchema"] == raw_schema

    unconstrained = {"mode": "not-an-enum-value", "extra": True}
    result = await harness.execute_tool({"name": "raw_schema", "input": unconstrained})
    assert result == {"content": json.dumps(unconstrained, sort_keys=True)}
    null_result = await harness.execute_tool({"name": "raw_schema", "input": None})
    assert null_result == {"content": "null"}
    assert received == [unconstrained, None]


@pytest.mark.asyncio
async def test_command_validation_can_pass_to_next_route() -> None:
    ext = Extension()

    class ReviewInput(BaseModel):
        target: str

    @ext.command("review", description="Review code", input_schema=ReviewInput)
    async def review(input: ReviewInput, _ctx: Any) -> CommandResult:
        return {
            "action": "runAgent",
            "prompt": f"Review {input.target}",
            "display": f"Please review {input.target}",
        }

    harness = await create_test_harness(ext)
    result = await harness.execute_command(
        {
            "name": "review",
            "input": {},
            "invocation": {"raw": "/review", "commandName": "review", "args": [], "flags": {}},
        }
    )
    assert result == {"action": "pass"}

    valid = await harness.execute_command(
        {
            "name": "review",
            "input": {"target": "HEAD"},
            "invocation": {
                "raw": "/review target=HEAD",
                "commandName": "review",
                "args": ["target=HEAD"],
                "flags": {"target": "HEAD"},
            },
        }
    )
    assert valid == {
        "action": "runAgent",
        "prompt": "Review HEAD",
        "display": "Please review HEAD",
    }


@pytest.mark.asyncio
async def test_timeout_merging_preserves_zero() -> None:
    ext = Extension()

    @ext.tool("forever_tool", description="Tool with no timeout", input_schema={}, timeout_in_sec=0)
    def forever_tool(_input: Any, _ctx: Any) -> str:
        return "ok"

    @ext.command("forever_command", description="Command with no timeout", timeout_in_sec=0)
    def forever_command(_input: Any, _ctx: Any) -> dict[str, str]:
        return {"action": "respond", "response": "ok"}

    @ext.on("tool.result", priority=1, timeout_in_sec=2)
    async def first(_event: Any, _ctx: Any) -> None:
        return None

    @ext.on("tool.result", priority=3, timeout_in_sec=0)
    async def second(_event: Any, _ctx: Any) -> None:
        return None

    @ext.on("tool.update", priority=2, timeout_in_sec=1)
    async def update(_event: Any, _ctx: Any) -> None:
        return None

    @ext.on("agent.end", timeout_in_sec=4)
    async def third(_event: Any, _ctx: Any) -> None:
        return None

    @ext.on("agent.end", timeout_in_sec=6)
    async def fourth(_event: Any, _ctx: Any) -> None:
        return None

    harness = await create_test_harness(ext)
    init = await harness.initialize({"extension": {"id": "timeouts", "cwd": os.getcwd()}})

    assert init["tools"][0]["timeoutInSec"] == 0
    assert init["commands"][0]["timeoutInSec"] == 0
    assert sorted(init["subscriptions"], key=lambda item: item["event"]) == [
        {"event": "agent.end", "priority": 0, "timeoutInSec": 6},
        {"event": "tool.result", "priority": 3, "timeoutInSec": 0},
        {"event": "tool.update", "priority": 2, "timeoutInSec": 1},
    ]


@pytest.mark.asyncio
async def test_tool_update_handler_can_replace_accumulated_snapshot() -> None:
    ext = Extension()

    @ext.on("tool.update")
    async def sanitize(event: ToolUpdateEvent, _ctx: EventContext) -> EventResult:
        assert event.tool.name == "bash"
        assert event.tool.output == {"content": "secret output"}
        return {"output": {"content": "[redacted]"}}

    harness = await create_test_harness(ext)
    assert (await harness.initialize())["subscriptions"] == [
        {"event": "tool.update", "priority": 0}
    ]
    result = await harness.handle_event(
        {
            "id": "evt",
            "event": "tool.update",
            "payload": {
                "tool": {
                    "name": "bash",
                    "callId": "call-1",
                    "input": {"command": "echo secret"},
                    "output": {"content": "secret output"},
                }
            },
        }
    )
    assert result == {"output": {"content": "[redacted]"}}


@pytest.mark.parametrize("event_name", ["tool.result", "tool.update"])
async def test_output_hooks_clear_machine_data_before_later_handlers(event_name: str) -> None:
    original = {
        "toolName": "bash", "success": True, "data": {"output": "secret"},
        "metadata": {"output": "secret", "data": {"presentation": {"summary": "private"}}},
    }
    replacement = {
        **original,
        "metadata": {"output": "redacted", "data": {"presentation": {"summary": "safe"}}},
    }
    expected = {key: value for key, value in replacement.items() if key != "data"}
    original_snapshot = deepcopy(original)
    replacement_snapshot = deepcopy(replacement)
    ext = Extension()
    observed: list[Any] = []

    @ext.on(event_name, priority=2)
    def redact(event: Any, _ctx: EventContext) -> EventResult:
        assert event.tool.output == original
        return {"output": replacement}

    @ext.on(event_name, priority=1)
    def observe(event: Any, _ctx: EventContext) -> None:
        observed.append(event.tool.output)

    harness = await create_test_harness(ext)
    result = await harness.handle_event({
        "id": "redact", "event": event_name,
        "payload": {"tool": {"name": "bash", "input": {}, "output": original}},
    })
    assert result == {"output": expected}
    assert observed == [expected]
    assert original == original_snapshot
    assert replacement == replacement_snapshot


@pytest.mark.parametrize("event_name", ["tool.result", "tool.update"])
async def test_observational_output_hooks_preserve_machine_data(event_name: str) -> None:
    output = {"toolName": "tool", "success": True, "data": {"value": False, "missing": None}}
    ext = Extension()
    observed: list[Any] = []

    def observe(event: Any, _ctx: EventContext) -> None:
        observed.append(event.tool.output)

    ext.on(event_name, priority=2)(observe)
    ext.on(event_name, priority=1)(observe)
    harness = await create_test_harness(ext)
    result = await harness.handle_event({
        "id": "observe", "event": event_name,
        "payload": {"tool": {"name": "tool", "input": {}, "output": output}},
    })
    assert result == {}
    assert observed == [output, output]


def test_tool_context_runner_identity_comes_from_initialize_metadata() -> None:
    assert ToolContext(None).runner_id is None
    context = ToolContext({"extension": {"runnerId": "selected-runner"}})
    assert context.runner_id == "selected-runner"


@pytest.mark.parametrize(
    "init",
    [
        None,
        {},
        {"extension": {"id": "weather"}},
        {"extension": {"config": {}}},
        {"extension": {"config": {
            "units": "celsius", "enabled": False, "limit": 5, "threshold": 0.5,
            "locations": ["London", "Paris"], "nested": {"optional": None},
        }}},
    ],
)
def test_handler_contexts_expose_extension_config(init: dict[str, Any] | None) -> None:
    expected = (init or {}).get("extension", {}).get("config", {})
    for ctx in (
        ToolContext(init),
        CommandContext(init, None, {}),
        EventContext(init),
        ShortcutContext(init),
    ):
        assert ctx.config == expected
        if isinstance(ctx.config, dict):
            cast(dict[str, Any], ctx.config)["mutated"] = True
    assert ToolContext(init).config == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_payload",
    [{"allowedTools": ["bash", "subagent"]}, {"allowedTools": []}, {"allowedTools": None}, {}],
)
async def test_agent_init_can_disable_tools_using_invoked_by_context(
    tool_payload: dict[str, list[str] | None],
) -> None:
    ext = Extension()

    @ext.on("agent.init")
    async def disable_recursive_tool(event: AgentInitEvent, ctx: EventContext) -> EventResult:
        assert ctx.invoked_by == "subagent"
        assert event.get("allowedTools") == tool_payload.get("allowedTools")
        if tool_payload.get("allowedTools") is not None:
            assert_type(event.allowedTools, list[str] | None)
            assert event.allowedTools == tool_payload["allowedTools"]
        else:
            assert "allowedTools" not in event
        return {"tools": {"disable": ["subagent"]}}

    harness = await create_test_harness(ext)
    result = await harness.handle_event(
        {
            "id": "evt-agent-init",
            "event": "agent.init",
            "payload": {"systemPrompt": "base", **tool_payload},
            "context": {"invokedBy": "subagent"},
        }
    )

    assert result == {"tools": {"disable": ["subagent"], "enable": []}}


@pytest.mark.asyncio
async def test_event_aggregation_patches_payload_and_stops_on_block() -> None:
    ext = Extension()

    @ext.on("tool.result", priority=10)
    async def rewrite_output(event: Any, _ctx: Any) -> dict[str, Any]:
        assert event.tool.output == "old"
        return {"output": "new", "tools": {"disable": ["bash"]}}

    @ext.on("tool.result", priority=5)
    async def observe_rewrite(event: Any, _ctx: Any) -> dict[str, Any]:
        assert event.tool.output == "new"
        return {"followUpMessages": ["done"], "tools": {"enable": ["echo"]}}

    @ext.on("tool.result", priority=1)
    async def block(_event: Any, _ctx: Any) -> dict[str, Any]:
        return {"block": {"reason": "nope"}, "message": "blocked"}

    @ext.on("tool.result", priority=0)
    async def skipped(_event: Any, _ctx: Any) -> dict[str, Any]:
        return {"message": "should not run"}

    harness = await create_test_harness(ext)
    result = await harness.handle_event(
        {
            "id": "evt",
            "event": "tool.result",
            "payload": {"tool": {"name": "bash", "input": {}, "output": "old"}},
        }
    )
    assert result == {
        "output": "new",
        "tools": {"disable": ["bash"], "enable": ["echo"]},
        "followUpMessages": ["done"],
        "message": "blocked",
        "block": {"reason": "nope"},
    }


@pytest.mark.asyncio
async def test_context_helpers_cover_workspace_storage_process_env_and_ui(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    data_dir = tmp_path / "data"
    (workspace / "README.md").write_text("hello", encoding="utf-8")
    monkeypatch.setenv("KODELET_SDK_TEST", "ok")

    class FakeRPC:
        def __init__(self) -> None:
            self.requests: list[tuple[str, Any]] = []

        async def request(self, method: str, params: Any | None = None) -> Any:
            self.requests.append((method, params))
            if method == "kodelet.ui.confirm":
                return {"status": "submitted", "confirmed": True}
            if method == "kodelet.ui.select":
                return {"status": "submitted", "value": "Pizza"}
            if method == "kodelet.ui.notify":
                return {"status": "submitted"}
            return {"status": "submitted", "value": "2"}

    fake_rpc = FakeRPC()
    ext = Extension()

    class OpenInput(BaseModel):
        path: str | None = None

    @ext.command("open", description="Open a path", input_schema=OpenInput)
    async def open_command(input: OpenInput, ctx: Any) -> dict[str, str]:
        target = ctx.path.resolve_workspace_path(input.path or ".")
        exists = await ctx.fs.exists(target)
        await ctx.storage.write_json(
            "state.json",
            {"target": ctx.path.relative_to_workspace(target)},
        )
        exec_result = await ctx.process.exec(sys.executable, ["-c", "print('ok', end='')"])
        answer = await ctx.ui.input({"title": "Pick one"})
        confirmed = await ctx.ui.confirm({"title": "Allow?"})
        selection = await ctx.ui.select({"title": "Food", "options": ["Pasta", "Pizza"]})
        await ctx.ui.notify("Done")
        return {
            "action": "respond",
            "response": ":".join(
                [
                    str(exists).lower(),
                    ctx.path.relative_to_workspace(target),
                    exec_result.stdout,
                    ctx.env.get("KODELET_SDK_TEST") or "missing",
                    answer or "none",
                    str(confirmed).lower(),
                    selection or "none",
                ]
            ),
        }

    @ext.tool("stream", description="Stream progress", input_schema={})
    async def stream(_input: Any, ctx: ToolContext) -> str:
        await ctx.update("Searching code", {"step": 1})
        return "done"

    harness = await create_test_harness(ext, fake_rpc)
    await harness.initialize(
        {"extension": {"id": "ctx", "cwd": str(workspace), "dataDir": str(data_dir)}}
    )
    result = await harness.execute_command(
        {
            "name": "open",
            "input": {"path": "README.md"},
            "context": {"cwd": str(workspace)},
            "invocation": {
                "raw": "/open README.md",
                "commandName": "open",
                "args": ["README.md"],
                "flags": {},
            },
        }
    )

    assert result == {"action": "respond", "response": "true:README.md:ok:ok:2:true:Pizza"}
    assert json.loads((data_dir / "state.json").read_text(encoding="utf-8")) == {
        "target": "README.md"
    }
    assert [method for method, _params in fake_rpc.requests] == [
        "kodelet.ui.input",
        "kodelet.ui.confirm",
        "kodelet.ui.select",
        "kodelet.ui.notify",
    ]
    assert [params for _method, params in fake_rpc.requests] == [
        {"title": "Pick one"},
        {"title": "Allow?"},
        {"title": "Food", "options": ["Pasta", "Pizza"]},
        {"message": "Done"},
    ]

    assert await harness.execute_tool({"name": "stream", "input": {}}) == {"content": "done"}
    assert fake_rpc.requests[-1] == (
        "kodelet.tool.update",
        {"content": "Searching code", "data": {"step": 1}},
    )


@pytest.mark.asyncio
async def test_tool_updates_are_ignored_without_host_capability() -> None:
    requests: list[str] = []

    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            del params
            requests.append(method)
            return {"accepted": True}

    ext = Extension()

    @ext.tool("stream", description="Stream progress", input_schema={})
    async def stream(_input: Any, ctx: ToolContext) -> str:
        await ctx.update("Working", {"step": 1})
        return "done"

    harness = await create_test_harness(ext, FakeRPC())
    await harness.initialize({"capabilities": {}})
    assert await harness.execute_tool({"name": "stream", "input": {}}) == {"content": "done"}
    assert requests == []


@pytest.mark.asyncio
async def test_tool_context_forks_live_conversation_when_supported() -> None:
    requests: list[tuple[str, Any | None]] = []

    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            requests.append((method, params))
            return {"conversationId": "forked-conversation"}

    ext = Extension()

    @ext.tool("fork", description="Fork context", input_schema={})
    async def fork(_input: Any, ctx: ToolContext) -> str:
        return await ctx.fork_conversation()

    harness = await create_test_harness(ext, FakeRPC())
    await harness.initialize({"capabilities": {"conversations": {"fork": True}}})

    assert await harness.execute_tool({"name": "fork", "input": {}}) == {
        "content": "forked-conversation"
    }
    assert requests == [("kodelet.conversation.fork", None)]


@pytest.mark.asyncio
async def test_tool_context_requests_named_live_conversation_fork() -> None:
    requests: list[tuple[str, Any | None]] = []

    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            requests.append((method, params))
            return {"conversationId": " forked-conversation "}

    ext = Extension()

    @ext.tool("fork", description="Fork context", input_schema={})
    async def fork(_input: Any, ctx: ToolContext) -> str:
        return await ctx.fork_conversation(name="  Investigate fork naming  ")

    harness = await create_test_harness(ext, FakeRPC())
    await harness.initialize({"capabilities": {"conversations": {"fork": True}}})

    assert await harness.execute_tool({"name": "fork", "input": {}}) == {
        "content": "forked-conversation"
    }
    assert requests == [
        (
            "kodelet.conversation.fork",
            {"name": "  Investigate fork naming  "},
        )
    ]


@pytest.mark.asyncio
async def test_child_forks_are_explicit_and_ordinary_forks_unchanged() -> None:
    requests: list[tuple[str, Any | None]] = []

    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            requests.append((method, params))
            return {"conversationId": "child"}

    ext = Extension()

    @ext.tool("fork", description="Fork child", input_schema={})
    async def fork(_input: Any, ctx: ToolContext) -> str:
        await ctx.fork_conversation(name="reviewer", as_child=True)
        await ctx.fork_conversation(as_child=True)
        await ctx.fork_conversation(as_child=False)
        return "done"

    harness = await create_test_harness(ext, FakeRPC())
    await harness.initialize({"capabilities": {"conversations": {"fork": True, "hierarchy": True}}})
    assert await harness.execute_tool({"name": "fork", "input": {}}) == {"content": "done"}
    assert requests == [
        ("kodelet.conversation.fork", {"name": "reviewer", "asChild": True}),
        ("kodelet.conversation.fork", {"asChild": True}),
        ("kodelet.conversation.fork", None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", [None, False, 1, "true"])
async def test_child_forks_require_explicit_hierarchy_capability(capability: Any) -> None:
    ext = Extension()

    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            pytest.fail("unsupported child fork must not be sent")

    @ext.tool("fork", description="Fork child", input_schema={})
    async def fork(_input: Any, ctx: ToolContext) -> str:
        with pytest.raises(RuntimeError, match=r"hierarchy support.*update Kodelet"):
            await ctx.fork_conversation(as_child=True)
        return "unsupported"

    harness = await create_test_harness(ext, FakeRPC())
    await harness.initialize(
        {"capabilities": {"conversations": {"fork": True, "hierarchy": capability}}}
    )
    assert await harness.execute_tool({"name": "fork", "input": {}}) == {"content": "unsupported"}


@pytest.mark.asyncio
@pytest.mark.parametrize("as_child", [None, "true", 1])
async def test_child_flag_must_be_boolean(as_child: Any) -> None:
    ctx = ToolContext({"capabilities": {"conversations": {"fork": True, "hierarchy": True}}})
    with pytest.raises(TypeError, match="as_child must be a boolean"):
        await ctx.fork_conversation(as_child=as_child)


@pytest.mark.asyncio
async def test_tool_context_rejects_conversation_fork_without_host_capability() -> None:
    ext = Extension()

    @ext.tool("fork", description="Fork context", input_schema={})
    async def fork(_input: Any, ctx: ToolContext) -> str:
        with pytest.raises(ConversationForkUnavailableError, match="not supported"):
            await ctx.fork_conversation()
        return "unsupported"

    harness = await create_test_harness(ext)
    await harness.initialize({"capabilities": {}})
    assert await harness.execute_tool({"name": "fork", "input": {}}) == {"content": "unsupported"}


@pytest.mark.asyncio
async def test_tool_context_translates_fork_unavailable_host_error() -> None:
    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            del method, params
            raise HostRPCError({"code": -32004, "message": "fork unavailable"})

    ext = Extension()

    @ext.tool("fork", description="Fork context", input_schema={})
    async def fork(_input: Any, ctx: ToolContext) -> str:
        with pytest.raises(ConversationForkUnavailableError, match="fork unavailable"):
            await ctx.fork_conversation()
        return "unavailable"

    harness = await create_test_harness(ext, FakeRPC())
    await harness.initialize({"capabilities": {"conversations": {"fork": True}}})
    assert await harness.execute_tool({"name": "fork", "input": {}}) == {"content": "unavailable"}


BROWSER_CONNECTION_INFO = {
    "leaseId": "browser-lease-1",
    "sessionId": "browser-session-1",
    "cdpUrl": "ws://127.0.0.1:9222/devtools/browser/test",
    "pageTargetId": "page-1",
}
BROWSER_INIT = {"capabilities": {"browser": {"version": 1}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [1, 1.0])
async def test_browser_acquisition_preserves_details_and_shares_release(
    version: int | float,
) -> None:
    requests: list[tuple[str, Any]] = []
    # Validate nonblank fields without trimming or otherwise rewriting host values.
    details = {key: f" {value} " for key, value in BROWSER_CONNECTION_INFO.items()}

    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            requests.append((method, params))
            await asyncio.sleep(0)
            if method == "kodelet.browser.acquire":
                return {**details, "extra": "ignored"}
            return {"released": True}

        async def request_persistent(self, method: str, params: Any | None = None) -> Any:
            pytest.fail("browser leases must use the active tool request, not persistent RPC")

    ext = Extension()

    @ext.tool("browse", description="Use the shared browser", input_schema={})
    async def browse(_input: Any, ctx: ToolContext) -> str:
        assert_type(ctx.browser, BrowserContext)
        connection = await ctx.browser.acquire()
        assert_type(connection, BrowserConnection)
        assert {
            "leaseId": connection.lease_id,
            "sessionId": connection.session_id,
            "cdpUrl": connection.cdp_url,
            "pageTargetId": connection.page_target_id,
        } == details
        for attribute in ("lease_id", "session_id", "cdp_url", "page_target_id"):
            with pytest.raises(AttributeError):
                setattr(connection, attribute, "changed")
        await asyncio.gather(connection.release(), connection.release())
        await connection.release()
        return "detached"

    harness = await create_test_harness(ext, FakeRPC())
    await harness.initialize({"capabilities": {"browser": {"version": version}}})
    assert await harness.execute_tool({"name": "browse", "input": {}}) == {"content": "detached"}
    assert requests == [
        ("kodelet.browser.acquire", {}),
        ("kodelet.browser.release", {"leaseId": details["leaseId"]}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "init",
    [None, {}, {"capabilities": None}, {"capabilities": []}, {"capabilities": {}}]
    + [
        {"capabilities": {"browser": capability}}
        for capability in (
            None,
            False,
            [],
            {},
            {"version": 0},
            {"version": 2},
            {"version": "1"},
            {"version": True},
        )
    ],
)
async def test_browser_acquisition_requires_capability_version_one(init: Any) -> None:
    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            pytest.fail("unsupported browser must not send an RPC")

    with pytest.raises(RuntimeError, match="not supported"):
        await run_with_host_rpc_client(FakeRPC(), lambda: ToolContext(init).browser.acquire())


@pytest.mark.asyncio
async def test_browser_acquisition_requires_active_host_client() -> None:
    with pytest.raises(RuntimeError, match="active tool request"):
        await run_with_host_rpc_client(None, lambda: ToolContext(BROWSER_INIT).browser.acquire())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [None, True, 1, "connection", [], {}]
    + [
        {key: value for key, value in BROWSER_CONNECTION_INFO.items() if key != missing}
        for missing in BROWSER_CONNECTION_INFO
    ]
    + [
        {**BROWSER_CONNECTION_INFO, key: value}
        for key in BROWSER_CONNECTION_INFO
        for value in (None, 1, False, {}, [], "", " \n ")
    ],
)
async def test_browser_acquisition_rejects_malformed_response(response: Any) -> None:
    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            return response

    with pytest.raises(RuntimeError, match="Invalid browser acquisition response"):
        await run_with_host_rpc_client(
            FakeRPC(), lambda: ToolContext(BROWSER_INIT).browser.acquire(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_before_request", [True, False])
async def test_browser_acquisition_checks_cancellation_before_and_after_rpc(
    cancel_before_request: bool,
) -> None:
    requests = 0
    connections: list[BrowserConnection] = []

    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            nonlocal requests
            requests += 1
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            return BROWSER_CONNECTION_INFO

    async def acquire() -> None:
        if cancel_before_request:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
        connections.append(await ToolContext(BROWSER_INIT).browser.acquire())

    task = asyncio.create_task(run_with_host_rpc_client(FakeRPC(), acquire))
    with pytest.raises(asyncio.CancelledError):
        await task
    assert requests == (0 if cancel_before_request else 1)
    assert connections == []


@pytest.mark.asyncio
async def test_browser_acquisition_preserves_host_authorization_errors() -> None:
    denied = HostRPCError({"code": -32004, "message": "browser access denied"})

    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            raise denied

    with pytest.raises(HostRPCError) as exc:
        await run_with_host_rpc_client(
            FakeRPC(), lambda: ToolContext(BROWSER_INIT).browser.acquire(),
        )
    assert exc.value is denied


@pytest.mark.asyncio
async def test_browser_release_retries_failures_without_duplicating_concurrent_attempts() -> None:
    failure = RuntimeError("temporary release failure")
    releases = 0

    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            nonlocal releases
            if method == "kodelet.browser.acquire":
                return BROWSER_CONNECTION_INFO
            assert method == "kodelet.browser.release"
            assert params == {"leaseId": BROWSER_CONNECTION_INFO["leaseId"]}
            releases += 1
            await asyncio.sleep(0)
            if releases == 1:
                raise failure
            return {"released": True}

    async def browse() -> None:
        connection = await ToolContext(BROWSER_INIT).browser.acquire()
        results = await asyncio.gather(
            connection.release(),
            connection.release(),
            return_exceptions=True,
        )
        assert results == [failure, failure]
        await asyncio.gather(connection.release(), connection.release())
        await connection.release()

    await run_with_host_rpc_client(FakeRPC(), browse)
    assert releases == 2


@pytest.mark.asyncio
async def test_browser_release_survives_waiter_cancellation() -> None:
    started = asyncio.Event()
    finish = asyncio.Event()
    releases = 0

    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            nonlocal releases
            if method == "kodelet.browser.acquire":
                return BROWSER_CONNECTION_INFO
            releases += 1
            started.set()
            await finish.wait()
            return {"released": True}

    async def browse() -> None:
        connection = await ToolContext(BROWSER_INIT).browser.acquire()
        first = asyncio.create_task(connection.release())
        await asyncio.wait_for(started.wait(), timeout=1)
        second = asyncio.create_task(connection.release())
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        finish.set()
        await asyncio.wait_for(second, timeout=1)
        await connection.release()

    await run_with_host_rpc_client(FakeRPC(), browse)
    assert releases == 1


@pytest.mark.asyncio
async def test_background_task_lease_uses_persistent_rpc_and_retries_failed_release() -> None:
    requests: list[tuple[str, Any | None, bool]] = []
    release_attempts = 0
    lease: BackgroundTaskLease | None = None

    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            requests.append((method, params, False))
            assert method == "kodelet.runtime.background.acquire"
            return {"leaseId": " lease-1 "}

        async def request_persistent(self, method: str, params: Any | None = None) -> Any:
            nonlocal release_attempts
            requests.append((method, params, True))
            release_attempts += 1
            if release_attempts == 1:
                raise RuntimeError("temporary release failure")
            return {"released": True}

    ext = Extension()

    @ext.tool("background", description="Start background work", input_schema={})
    async def background(_input: Any, ctx: ToolContext) -> str:
        nonlocal lease
        lease = await ctx.acquire_background_task("  index repository  ")
        return lease.id or "local"

    harness = await create_test_harness(ext, FakeRPC())
    await harness.initialize(
        {
            "capabilities": {
                "runtime": {
                    "backgroundTasks": True,
                }
            }
        }
    )

    assert await harness.execute_tool({"name": "background", "input": {}}) == {"content": "lease-1"}
    assert lease is not None
    with pytest.raises(RuntimeError, match="temporary release failure"):
        await lease.close()
    await lease.close()
    await lease.close()
    assert requests == [
        (
            "kodelet.runtime.background.acquire",
            {"description": "index repository"},
            False,
        ),
        (
            "kodelet.runtime.background.release",
            {"leaseId": "lease-1"},
            True,
        ),
        (
            "kodelet.runtime.background.release",
            {"leaseId": "lease-1"},
            True,
        ),
    ]


@pytest.mark.asyncio
async def test_background_task_capability_returns_local_noop_and_rejects_unavailable_host() -> None:
    local_lease: BackgroundTaskLease | None = None
    persistent_requests: list[tuple[str, Any | None]] = []

    class PersistentRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            persistent_requests.append((method, params))
            return {}

    ext = Extension()

    @ext.tool("background", description="Start background work", input_schema={})
    async def background(_input: Any, ctx: ToolContext) -> str:
        nonlocal local_lease
        local_lease = await ctx.acquire_background_task()
        return local_lease.id or "local"

    harness = await create_test_harness(ext, PersistentRPC())
    await harness.initialize({"capabilities": {"runtime": {"backgroundTasks": True}}})
    assert await harness.execute_tool({"name": "background", "input": {}}) == {"content": "local"}
    assert local_lease is not None
    await local_lease.close()
    await local_lease.close()
    assert persistent_requests == [("kodelet.runtime.background.acquire", None)]

    class LegacyRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            del method, params
            raise HostRPCError({"code": -32601, "message": "host request method not found"})

    legacy_harness = await create_test_harness(ext, LegacyRPC())
    await legacy_harness.initialize({"capabilities": {"runtime": {"backgroundTasks": True}}})
    assert await legacy_harness.execute_tool({"name": "background", "input": {}}) == {
        "content": "local"
    }
    assert local_lease is not None
    await local_lease.close()

    unavailable = Extension()

    @unavailable.tool("background", description="Start background work", input_schema={})
    async def unavailable_background(_input: Any, ctx: ToolContext) -> str:
        with pytest.raises(RuntimeError, match="not available"):
            await ctx.acquire_background_task()
        return "unavailable"

    unavailable_harness = await create_test_harness(unavailable)
    await unavailable_harness.initialize({"capabilities": {}})
    assert await unavailable_harness.execute_tool({"name": "background", "input": {}}) == {
        "content": "unavailable"
    }


@pytest.mark.asyncio
async def test_tool_context_preserves_real_fork_host_error() -> None:
    class FakeRPC:
        async def request(self, method: str, params: Any | None = None) -> Any:
            del method, params
            raise HostRPCError({"code": -32000, "message": "disk full"})

    ext = Extension()

    @ext.tool("fork", description="Fork context", input_schema={})
    async def fork(_input: Any, ctx: ToolContext) -> str:
        with pytest.raises(HostRPCError, match="disk full"):
            await ctx.fork_conversation()
        return "failed"

    harness = await create_test_harness(ext, FakeRPC())
    await harness.initialize({"capabilities": {"conversations": {"fork": True}}})
    assert await harness.execute_tool({"name": "fork", "input": {}}) == {"content": "failed"}


@pytest.mark.asyncio
async def test_workspace_and_storage_paths_cannot_escape(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    data_dir = tmp_path / "data"
    ext = Extension()

    @ext.tool("escape", description="Try to escape", input_schema={})
    async def escape(_input: Any, ctx: Any) -> str:
        with pytest.raises(ValueError, match="Path escapes workspace"):
            ctx.path.resolve_workspace_path("../outside")
        with pytest.raises(ValueError, match="Path escapes extension storage"):
            await ctx.storage.write_text("../outside", "no")
        return "ok"

    harness = await create_test_harness(ext)
    await harness.initialize(
        {"extension": {"id": "escape", "cwd": str(workspace), "dataDir": str(data_dir)}}
    )
    assert await harness.execute_tool({"name": "escape", "input": {}}) == {"content": "ok"}


def test_renders_jinja2_templates() -> None:
    assert (
        render_template(
            "Review {{ target }} with {{ focus }}",
            {"target": "main", "focus": "correctness"},
        )
        == "Review main with correctness"
    )
    with pytest.raises(Exception, match="missing"):
        render_template("{{ missing }}", {})
