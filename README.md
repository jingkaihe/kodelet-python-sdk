# kodelet-sdk

Run [Kodelet](https://github.com/jingkaihe/kodelet) sessions and write tools, commands, and event handlers in Python.

## Quick start

```bash
uv add kodelet-sdk
```

An executable extension registers handlers and serves them over stdio:

```python
from kodelet_sdk import BaseModel, Extension, ToolContext, ToolExecutionResult

ext = Extension(name="weather", version="0.1.0")


class WeatherInput(BaseModel):
    location: str


@ext.tool("get_weather", description="Get weather", input_schema=WeatherInput)
async def get_weather(input: WeatherInput, ctx: ToolContext) -> ToolExecutionResult:
    return {"content": f"Weather for {input.location}"}


@ext.on("session.start")
async def session_start(event, ctx):
    ctx.log.info("extension started")


if __name__ == "__main__":
    ext.run_sync()
```

## Agent sessions

`Client` uses your configured `kodelet` CLI to connect to a daemon and runner. Set `server` and `runner` on `Client` to select them explicitly. Provider credentials stay on the daemon; session `cwd` refers to the runner's workspace.

Run the following snippets inside an async function. The inline-extension example below includes a complete script.

```python
from kodelet_sdk import Client

client = Client()
session = await client.create_session()
response = await session.run_and_wait(message="what is the meaning of life?")

print(response.content)
await client.close()
```

### Streaming

Choose a profile and subscribe to session events:

```python
from kodelet_sdk import Client

client = Client()
session = await client.create_session(
    profile="work",  # A model profile configured on your daemon.
    max_turns=4,
    streaming=True,
)

session.on(
    "assistant.message_delta",
    lambda event: print(event.data.deltaContent, end="", flush=True),
)
session.on(
    "tool.update",
    lambda event: print(f"partial {event.data.toolCallId}: {event.data.result}"),
)
session.on(
    "tool.result",
    lambda event: print(f"final {event.data.toolCallId}: {event.data.result}"),
)

response = await session.run_and_wait(message="help me choose an approach")
print("\nfinal:", response.content)
await client.close()
```

Or iterate over one run's events. Leaving the `aclosing` block cancels a run that is still going, and a failed run raises after its events:

```python
from contextlib import aclosing

async with aclosing(session.stream("help me choose an approach")) as events:
    async for event in events:
        if event.type == "assistant.message_delta":
            print(event.data.deltaContent, end="", flush=True)
        elif event.type == "agent.end":
            print("\nfinal:", event.data.content)
```

`tool.update` replaces the previous snapshot for that tool call; it is not a delta. Listeners receive every update, while `response.events` keeps only the latest snapshot and the final result.

Session options include:

| Option | Purpose |
| --- | --- |
| `profile` | A daemon profile name, `Profile`, or inline model settings |
| `options` | An `ExecutionOptions` instance or mapping of execution limits and restrictions |
| `environment_profile` | A runner-owned environment profile |
| `cwd` | Working directory on the runner |
| `resume` | An existing conversation ID |

Pass an `ExecutionOptions` instance directly as `create_session(options=...)` for model settings, execution limits, and tool selection. The optional `profile="work"` selects a model profile already configured on the daemon; omit it to use the daemon's default. Inline settings cannot include provider secrets, endpoints, or local prompt paths.

Set `ExecutionOptions(code_mode="on")` to expose both direct tools and code execution, `"only"` for code execution without direct tool exposure, or `"off"` to disable code mode. This overrides the runner's configured `code_mode`; omit it to inherit. Mappings accept both `code_mode` and the wire spelling `codeMode`.

### Extension model profiles

```python
ext = Extension()
SEARCH_PROFILE = ext.register_profile(
    "code-search",
    provider="openai",
    model="gpt-5.6-luna",
    reasoning_effort="none",
    hidden=True,
)
CLAUDE_PROFILE = ext.register_profile(
    "claude",
    provider="anthropic",
    model="claude-sonnet-4-6",
    anthropic={"platform": "anthropic"},
    anthropic_api_access="subscription",
)
GEMINI_PROFILE = ext.register_profile(
    "gemini",
    provider="google",
    model="gemini-4-neon",
)
session = await client.create_session(profile=SEARCH_PROFILE)
```

`register_profile(name, *, provider, model, hidden=False, **options)` accepts native profile JSON with snake_case keys (no camelCase conversion), using built-in defaults rather than inheriting daemon model/provider settings. Credentials remain daemon-resolved and host restrictions still apply. It returns the name unchanged: an ASCII slug of 1–128 characters (`default` is reserved). `hidden=True` hides the profile from pickers.

### Inline extensions

Pass `extensions=[ext]` to expose local Python callbacks as agent tools. This calculator runs in your Python process; the agent runs on the selected daemon and runner.

```python
import asyncio

from kodelet_sdk import BaseModel, Client, Extension


ext = Extension(name="calculator", version="0.1.0")


class CalculatorInput(BaseModel):
    a: int
    b: int


@ext.tool("calculator", description="Add two integers", input_schema=CalculatorInput)
async def calculator(input: CalculatorInput) -> str:
    return str(input.a + input.b)


async def main() -> None:
    client = Client()
    try:
        session = await client.create_session(extensions=[ext])
        response = await session.run_and_wait("Use calculator to add 123 and 456")
        print(response.content)
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
```

Inline extensions require ACP session-extension protocol v1; older hosts fail with a clear error. On resume, reattach extensions in the same order. Callbacks are not saved or replayed, and pending work is cancelled when the channel or session closes.

To customize the prompt, attach an inline `agent.init` handler that returns a `systemPrompt` patch and leave extensions enabled. Prompt hooks work alongside typed session options.

Host calls such as `ctx.update()` and `ctx.fork_conversation()` go to the runner. File, process, and storage helpers remain local. Legacy `extension_transport="unix"` and `"tcp"` options are accepted but ignored; ACP manages the connection.

### Steering

Call `session.steer()` after an event confirms the run is active:

```python
import asyncio

run_active = asyncio.Event()
session.once("assistant.thinking_start", lambda _event: run_active.set())
run_task = asyncio.create_task(session.run_and_wait("Review the persistence implementation"))

await run_active.wait()
steered = await session.steer("Also check transaction boundaries")
response = await run_task
```

Steering requires host support. `injected` means guidance was queued, not necessarily consumed. If the turn has just ended, the result is `promptRequired`; steering never starts a new turn automatically.

### Inspecting, stopping, searching, and querying conversations

Check a conversation's status, stop a running turn, search saved conversations, and read a transcript without opening a session or shelling out to `kodelet conversation`:

```python
from kodelet_sdk import Client

client = Client()
status = await client.get_conversation_status(conversation_id)
if status["running"]:
    await client.stop_conversation(conversation_id)

results = await client.search_conversations('"search index" sqlite', cwd="/srv/project", limit=5)
for found in results["conversations"]:
    print(found["id"], found["title"], [match["snippet"] for match in found["matches"]])

# Raises ConversationNotFoundError for an unknown conversation.
conversation = await client.get_conversation(results["conversations"][0]["id"])
print(conversation["markdown"])
```

`get_conversation_status()` returns a lightweight status snapshot without loading message history, including `running`, `messageCount`, `usage`, and `latestTurn`, raising `ConversationNotFoundError` for an unknown conversation. `stop_conversation(conversation_id, turn_id=...)` asks the daemon to cancel the running turn (or a specific queued/running `turn_id`) and returns once accepted; poll `get_conversation_status()` for the final turn state.

Search follows `kodelet conversation search`, most relevant first: bare words match as prefixes, `"quoted text"` matches an exact phrase, and all terms must appear in the same message. `cwd` and `runner_id` filter results; `limit` (1-100, default 10) and `offset` page through them; and `matches` (1-10, default 3) sets the highlighted excerpts per conversation, with matched terms wrapped in `**`. `total` counts every match, and a nonzero `searchPending` means the index is still catching up. `get_conversation()` returns `markdown` by default, the transcript with tool calls and results after a metadata header, as `kodelet conversation show --format markdown` prints it; `format="messages"` returns role and content `messages` instead, and `truncate_tool_results=True` shortens verbose tool results in Markdown. Each call runs a short-lived `kodelet acp` that never selects a runner and requires a Kodelet release with ACP conversation methods.

`client.query_conversations(sql, max_rows=..., max_cell_chars=...)` runs one read-only SQL statement (`SELECT`, `WITH`, or `VALUES`) against the daemon's conversation event log, whose tables are listed by `kodelet conversation query --help`:

```python
result = await client.query_conversations(
    "SELECT conversation_id, entry_index, content FROM events WHERE kind = 'tool-result' AND is_error",
    max_rows=10,
)
for row in result["rows"]:
    print(dict(zip(result["columns"], row)))
```

`max_rows` is 1-1000 (default 100) and `max_cell_chars` 1-100000 (default 4000); cut text ends with `… [+N chars]`, and integers beyond ±(2^53-1) arrive as decimal strings. `truncated`, `truncatedCells`, and `indexPending` report rows left out, values cut, and conversations not yet indexed. A rejected query, such as a syntax error, raises `kodelet_sdk.agent.RPCError` with the reason. Queries require Kodelet 0.8.41-beta or newer.

## Extension registration

Create an `Extension(name=..., version=...)`, then register synchronous or asynchronous handlers:

| API | Purpose |
| --- | --- |
| `@ext.tool(...)` | Model-callable tool with an input schema |
| `@ext.rpc(...)` | Runner method for a trusted web plugin, never a model tool |
| `@ext.command(...)` | Slash command or recipe, with optional aliases |
| `@ext.on(event, ...)` | Lifecycle handler, such as `session.start`, `tool.call`, or `agent.end` |
| `@ext.on_initialize` | Config-driven registration hook run once during `extension.initialize` |
| `@ext.shortcut(...)` | Native TUI keyboard shortcut |
| `ext.register_tool_card(...)` | HTML card for a tool's results in the Web UI |
| `ext.register_composer_button(...)` | Web UI button that runs a command |
| `ext.register_panel_template(...)` | Panel that projects can add |
| `ext.run_sync()` / `await ext.run()` | Serve an executable extension over stdio |

`turn.end` runs after every completed model iteration and its tool results, including tool-only iterations with an empty `response`. Both `turn.end` and `agent.end` can return follow-ups to continue the run; neither is a termination notification. `agent.finished` reports the final outcome, including cancellation. `AgentFinishedEvent` carries `status` (`succeeded`, `failed`, or `canceled`) and optional `reason` and `error`; handler results are ignored.

### Extension configuration

Configure installed extensions by discovered ID in Kodelet YAML (requires `v0.8.21-beta` or newer):

```yaml
extensions:
  config:
    org@repo/weather:
      units: celsius
```

All handlers receive an isolated copy of these settings as `ctx.config` (default `{}`). To register tools or model profiles dynamically from configuration before declarations are returned to the host, use `@ext.on_initialize` (or `ext.on_initialize(fn)`), which runs once in registration order during the first `extension.initialize` request with the initialize params mapping (`params["extension"]["config"]`). Resource reload restarts installed extensions with fresh settings; see [reload behavior](https://github.com/jingkaihe/kodelet/blob/main/docs/MANUAL.md#reloading-extensions).

### Tool results and progress

Return a string or a mapping with `content` and optional `data`, `structuredContent`, `error`, and `attachments` fields. Use `data["presentation"]` to customize the displayed result without changing what the model receives:

```python
from kodelet_sdk import ToolExecutionResult, ToolPresentation

presentation: ToolPresentation = {
    "summary": "Found 2 matches",
    "body": "- `src/api.py`\n- `tests/test_api.py`",
    "format": "markdown",
}
result: ToolExecutionResult = {
    "content": "Found 2 matches.",
    "data": {"presentation": presentation},
    "structuredContent": {"matches": ["src/api.py", "tests/test_api.py"]},
}
```

`summary` is required; `body` is optional and supports `text` or `markdown`. Hosts may sanitize or truncate display content.

`structuredContent` is the canonical JSON result for programmatic callers, separate from presentation `data`. Values such as `False`, `0`, `""`, `None` (JSON `null`), arrays, and objects are preserved, including nested nulls. Both `@ext.tool(...)` and `ext.register_tool(...)` accept an optional raw JSON `output_schema` describing this value. Output schemas are snapshotted at registration and initialization, not used for local result validation.

For code-mode catalog listings, tools also accept `group` and `short`, for example `group="project/search", short="Search project files."`. Omit `group` to use the owning extension's group on the host; omit `short` to use the first sentence of `description`.

For live progress, call `ctx.update()`. Updates replace earlier snapshots; only the final return value is persisted and sent to the model:

```python
@ext.tool("search", description="Search a project")
async def search(input, ctx: ToolContext) -> str:
    await ctx.update("Searching code", {"filesScanned": 12})
    return "Search complete"
```

`ctx.update()` is a no-op on hosts without progress support. For multi-step tasks, `TaskProgress` tracks activities and can attach to session events; `await progress.finish(...)` ends tracking and detaches listeners.

### Image results

Return image attachments with exactly one source: `{"type": "image", "path": "chart.png"}` for a runner-local file, or inline base64 bytes:

```python
import base64


def image_result(png_bytes: bytes) -> ToolExecutionResult:
    return {
        "content": "Generated a chart.",
        "attachments": [{
            "type": "image",
            "data": base64.b64encode(png_bytes).decode("ascii"),
            "mimeType": "image/png",
        }],
    }
```

Optional attachment metadata includes `filename`, `mimeType`, and `alt`. Inline data must be strict base64, not a data URL. The runner accepts at most eight images per final result and 32 MiB per decoded image, validates and stores them as persistent artifacts, and replaces the source with artifact references. Attachments belong on final results, not progress updates, and can accompany an `error` to preserve partial images.

An image attachment is user-visible but is not automatically sent as pixels to the model. Direct `view_image` can inspect it; inside code mode, use `emit.image(reply.attachments[0])` for model-visible pixels or `emit.artifact(reply.attachments[0])` to retain it without pixels. Returning an ID alone does not select media.

### Commands and events

```python
from kodelet_sdk import (
    CommandContext,
    CommandResult,
    EventContext,
    ToolCallEvent,
    ToolUpdateEvent,
)


@ext.command("doctor", description="Check health", input_schema=WeatherInput)
async def doctor(input: WeatherInput, ctx: CommandContext) -> CommandResult:
    return {"action": "respond", "response": ctx.input["commandName"]}


@ext.on("tool.call")
def approve(event: ToolCallEvent, ctx: EventContext):
    return {"message": event.tool.name}


@ext.on("tool.update")
def sanitize_partial_output(event: ToolUpdateEvent, ctx: EventContext):
    return {"output": event.tool.output}
```

Commands return one of:

- `{"action": "pass"}` — let another route handle the command.
- `{"action": "respond", "response": "..."}` — respond directly to the user.
- `{"action": "runAgent", "prompt": "..."}` — run the agent with a replacement prompt; optional `display` controls the visible user message.

If you sanitize `tool.result`, apply the same policy to `tool.update` so partial output is also safe to display. Without an update handler, Kodelet suppresses partial output for result-subscribing extensions.

When a handler replaces `tool.result` or `tool.update` output, the SDK removes its top-level machine `data` before passing it to later handlers, so stale machine content cannot bypass a display-only redaction. Nested presentation metadata is preserved. Observational handlers that do not return replacement output leave machine data intact.

### Follow-up notifications

With Kodelet `v0.8.21-beta` or newer, `turn.end` and `agent.end` handlers can return `EventResult.followUps` using the exported `FollowUp` type:

```python
return {"followUps": [{
    "text": "New mail is available.", "visibility": "hidden",
    "key": "mailbox", "revision": 42,
}]}
```

Only `text` is required; visibility defaults to `visible`. Hidden notifications reach the model but not normal transcripts. Stable keys and increasing positive revisions deduplicate per extension/conversation across resumes. Legacy `followUpMessages` remains supported; both lists merge by handler priority. Unkeyed follow-ups can loop indefinitely with `max_turns=0`. See [follow-up semantics](https://github.com/jingkaihe/kodelet/blob/main/docs/MANUAL.md#extension-events) for validation and persistence details.

### Web UI cards, buttons, and panels

These need Kodelet 0.10.0 or later; older versions ignore them. After registering the `changed_files` tool and the `review-changes` command:

```python
from pathlib import Path

from kodelet_sdk import BaseModel

HERE = Path(__file__).parent


class ReviewNote(BaseModel):
    title: str
    resolved: bool


ext.register_tool_card(tool="changed_files", html=(HERE / "card.html").read_text())
ext.register_composer_button(command="review-changes", title="Review changes", icon="check")
ext.register_panel_template(
    name="review-notes",
    title="Review notes",
    icon="checklist",
    html=(HERE / "panel.html").read_text(),
    collections=[
        {"name": "review-notes", "description": "Review findings.", "schema": ReviewNote},
    ],
    sidebar={
        "title": "Open review notes",
        "collection": "review-notes",
        "label": "title",
        "where": {"resolved": False},
    },
)
```

- **Cards** are self-contained HTML of up to 64 KiB, saved with each result. They read `window.kodelet.result`, which has `tool`, `success`, and the `output`, `error`, and `data` that the tool returned.
- **Buttons** send the command without arguments and keep the user's draft. Titles have up to 40 characters; icons are `check`, `play`, `sparkles`, `search`, `terminal`, and `wand`.
- **Panel templates** are web pages over a project's data. Users add one in the Web UI, or ask an agent to. `sites` lists the HTTPS hosts that the page loads from, which users must approve. A collection's `schema` is a Pydantic model or a JSON Schema mapping. The optional `sidebar` lists matching items below the project.

Put untrusted text on the page with `textContent`, never `innerHTML`. See [`examples/changes`](examples/changes) for a working card and panel, and [the Kodelet reference](https://github.com/jingkaihe/kodelet/blob/main/docs/extension-design.md#panel-templates) for limits and the panel API.

### Runner RPC for web plugins

With Kodelet 0.11.0 or later, a [workspace panel](https://github.com/jingkaihe/kodelet/blob/main/docs/web-plugins/README.md#call-a-runner-extension) can call a Python extension on the selected runner without starting a model turn. For example, put this in an executable `extensions/info/kodelet-extension-info` in a global plugin on the runner:

```python
#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["kodelet-sdk>=0.11"]
# ///
from pathlib import Path

from kodelet_sdk import BaseModel, Extension, RPCContext

ext = Extension()


class Empty(BaseModel, extra="forbid"):
    pass


@ext.rpc("workspace.name", version=1)
def workspace_name(_input: Empty, ctx: RPCContext) -> str:
    return Path(ctx.cwd).name


if __name__ == "__main__":
    ext.run_sync()
```

The decorator infers both schemas from annotations, or accepts `input_schema=` and `output_schema=` as Pydantic models or `TypeAdapter` instances. For explicit registration, use `ext.register_rpc(name=..., version=..., input_schema=..., output_schema=..., execute=...)`. Both directions are validated. Return one JSON value or a Pydantic model, not a tool result.

In the web plugin's `plugin.json`, bind the exact global plugin extension ID, contract version (independent of package versions) and allowed methods:

```json
{"runnerRpc": {"extension": "owner@repo/info", "version": 1, "methods": ["workspace.name"]}}
```

In a component, get `const workspace = api.useWorkspace()`. When `workspace?.runner` exists, call `await workspace.runner.call("workspace.name", {})` from an event handler. The daemon needs authenticated web access and administrator approval. Only terminal users and administrators can call the methods, but they can do so without your UI. Validate inputs and restrict paths to the workspace. The runner must allow the global plugin; a local extension or executable on `PATH` won't do.

Only the dedicated runner process advertises RPC methods. It runs initialization hooks, but not agent lifecycle handlers. `RPCContext` provides `cwd`, `runner_id`, `conversation_id` (`None` for drafts), `user_id`, `roles`, `plugin` and read-only extension `config`. Use `ctx.cwd`, not a directory supplied by the caller. There are no UI or background APIs. Respect cancellation, the 30-second deadline and 1 MiB limit including envelopes. Invalid inputs and handler failures return generic errors; even `HostRPCError` cannot expose handler details.

### Extensions in the server

An extension normally runs beside a workspace. With Kodelet 0.10.0 or later, one that needs only Kodelet's own data can run in the server instead, once for every conversation:

```python
ext = Extension(name="history", host="daemon")


@ext.tool("count_chats", description="Count the saved conversations of this runner")
async def count_chats(_input, ctx: ToolContext) -> str:
    runner = (ctx.runner_id or "").replace("'", "''")
    result = await ctx.query_conversations(
        f"SELECT count(*) FROM conversations WHERE runner_id = '{runner}'"
    )
    return str(result["rows"][0][0])
```

Install it where the server runs, in `~/.kodelet/extensions`, a plugin, or `PATH`, then run `/reload`. Older Kodelet versions ignore `host` and run it beside the workspace, where queries are unavailable. It can register only tools and their cards. Calls come from many conversations at once: `ctx.runner_id` names the conversation's runner, and `ctx.cwd` is a folder on that machine, which may not be this one.

`ctx.query_conversations(sql, max_rows=..., max_cell_chars=...)` works during a tool call and returns the same result as [`client.query_conversations()`](#inspecting-stopping-searching-and-querying-conversations). It raises `HostRPCError` for a rejected statement and `ConversationQueryUnavailableError` outside the server; check `ctx.can_query_conversations` first if the extension supports both.

To let users choose with a `host` setting, declare it in an initialize handler. `params["extension"].get("host")` is `"daemon"` when the server is starting the extension:

```python
from kodelet_sdk import configured_host


@ext.on_initialize
def choose_host(params):
    ext.set_metadata(host=configured_host(params["extension"].get("config"), "daemon"))
```

### Keyboard shortcuts

Shortcuts run in local native `kodelet chat` sessions:

```python
from kodelet_sdk import ShortcutContext


@ext.shortcut("ctrl+alt+r", description="Refresh project context")
async def refresh(ctx: ShortcutContext) -> None:
    await ctx.ui.notify("Project context refreshed")
```

Supported chords are `ctrl+<letter>`, `alt+<letter-or-digit>`, `ctrl+alt+<letter>`, and `f1`–`f12` (ASCII, case-insensitive). `ctrl+i` and `ctrl+m` are excluded because terminals treat them as Tab and Enter. Reserved host bindings take precedence.

Handlers can return `{"action": "submit", "message": "/dictate"}` when the host supports shortcut submission.

## Schemas and templates

The SDK re-exports Pydantic types and provides Jinja2 rendering:

```python
from kodelet_sdk import BaseModel, Field, render_template


class ReviewInput(BaseModel):
    target: str = Field(min_length=1)


assert render_template("Review {{ target }}", {"target": "main"}) == "Review main"
```

Pydantic schemas validate inputs before handlers run and generate JSON Schema for the host. Invalid command inputs return `{"action": "pass"}`. Tools and commands also accept raw JSON Schema mappings, but these do not perform local input validation.

## Context helpers

Handlers receive `ctx` with call metadata and these helpers:

- `ctx.config` for extension-specific initialization settings (default `{}`; treat as read-only).
- `ctx.capabilities` for what the host supports, as advertised at initialization.
- `ctx.storage.read_text/write_text/read_json/write_json(...)` for extension data files.
- `ctx.path.resolve_workspace_path(...)` and `ctx.path.relative_to_workspace(...)`.
- `ctx.fs.exists/read_text/write_text/list(...)` for workspace file access.
- `ctx.process.exec(...)` and `ctx.process.spawn(...)` for async process execution.
- `ctx.env.get(...)` for environment access.
- `ctx.log.debug/info/warn/error(...)` for JSON logs to stderr.
- `await ctx.fork_conversation(name=...)` to snapshot the active tool's conversation for an ACP session.
- `await ctx.query_conversations(sql)` to query saved conversations from an [extension in the server](#extensions-in-the-server).
- `await ctx.browser.acquire()` for runner-local access to the conversation's shared browser from an installed tool.
- `await ctx.acquire_background_task(...)` to keep runtime resources alive after a handler returns.
- `ctx.ui.input/confirm/select/notify(...)` for host UI reverse-RPC calls.
- `ctx.ui.append_transcript(...)`, `ctx.ui.set_widget(...)`, and `ctx.ui.open_surface(...)` for capability-gated persistent native-TUI content.

### Agent work inside tools

Use `Client.create_session(options=ExecutionOptions(...))` with normal client credentials and server/runner targeting. Attach `TaskProgress` for activity updates and await client/progress cleanup on every exit path. A cancelled response is not success, even with partial text.

Sessions start fresh. For inherited context, call `ctx.fork_conversation(name="worker-name")` inside the active tool, then pass the returned ID as `resume`. `inherit_context` remains unsupported. Reuse or resume the session for follow-ups; steering only affects a running turn.

For hierarchy, use `client.create_session(parent_conversation_id=ctx.conversation_id)` for a fresh child, or `ctx.fork_conversation(name="worker", as_child=True)` for a child fork. Core stores `metadata.parent_conversation_id`, independently of fork history. Parent options cannot accompany `resume`; ordinary forks remain unrelated. Fresh children require ACP `conversationHierarchy` version 1, and child forks require `capabilities.conversations.hierarchy: true`; older hosts receive an upgrade error.

### Runner-local browser connections

Installed extension tools can call `connection = await ctx.browser.acquire()` to obtain a `BrowserConnection` with read-only `lease_id`, `session_id`, `cdp_url`, and `page_target_id` attributes plus `await connection.release()`. This connects to the same Chrome session as the conversation's Web UI. The host must advertise `capabilities.browser: {"version": 1}`, and the daemon must authorize browser access. Inline SDK extensions cannot acquire runner-local endpoints.

Connect an automation client to `connection.cdp_url` and resolve the exact `connection.page_target_id`; do not assume the first context or page is the shared page. The extension owns automation, confirmation policy, and outcome reporting. Honor asyncio cancellation, disconnect the automation client, and call `await connection.release()` in `finally`, leaving Chrome and the shared page open for the human. Concurrent release calls share one request; a failed release can be retried while the tool invocation remains active.

Both acquisition and release are scoped to the originating tool request. Leases end automatically on tool completion, failure, cancellation, or extension disconnect, and cannot be retained with a background-task lease. Release does not close Chrome or revoke raw CDP access. This is broad browser access for trusted installed extensions, not a sandbox or per-action permission boundary; `page_target_id` identifies a page but does not restrict access to it. Do not expose connection details in model-facing results.

### Background work

To let extension work outlive its handler, acquire a lease with `await ctx.acquire_background_task(...)` while the handler is active. Retain and manage the background task yourself, close any ACP client it owns, and release the lease after the work and final UI updates finish. A lease keeps extension resources alive; it does not authorize ACP sessions or keep a completed tool's `ctx.update()` channel open.

Runner leases last at most one hour and end on release, cancellation, or runner/extension shutdown. They keep resources alive, not Python task state; background tasks must be recreated after a restart.

### User input

Executable extensions use the host's UI. For inline extensions, pass `ui={"select": handler, ...}` to `create_session()` to handle requests locally. A local handler needs no terminal unless it uses one; requests without a handler depend on the runner's UI support.

```python
from kodelet_sdk import UIInputRequest, UISelectRequest

input_request: UIInputRequest = {"title": "Branch name", "required": True}
select_request: UISelectRequest = {"title": "Mode", "options": ["fast", "thorough"]}

branch = await ctx.ui.input(input_request)
mode = await ctx.ui.select(select_request)
```

### Persistent TUI content

Use transcript entries, widgets, and surfaces for longer-lived UI. Widget and surface IDs are scoped to the originating conversation.

```python
await ctx.ui.append_transcript({"title": "Drawing saved", "message": "./drawing.png"})
await ctx.ui.set_widget("status", ["Indexing repository…"])

surface = await ctx.ui.open_surface(
    {
        "id": "preview",
        "initialLines": ["Loading…"],
        "width": "75%",
        "height": "80%",
        "anchor": "center",
    }
)

surface.on_resize(
    lambda event: surface.update([f"Surface size: {event['width']}×{event['height']}"])
)
surface.on_close(lambda: print("preview closed"))
surface.update(["Preview ready"])
await surface.close()
await ctx.ui.set_widget("status", None)  # Remove the widget.
```

`append_transcript()` and `set_widget()` are no-ops without host support; `open_surface()` raises `RuntimeError`. Surface updates replace existing content. If `surface.close()` fails, the handle remains valid for retry. `on_close()` handlers run once when the surface closes, also when the host closes it or disconnects.

## Runtime behavior

- Requests run concurrently. Cancellation or disconnection raises `asyncio.CancelledError` in async handlers; late request-scoped UI calls and updates are rejected.
- In agent sessions, `session.end` handlers run once: when the host sends the event, or else when it disconnects. After a disconnect they have one second, and UI helpers do nothing.
- `print()` writes to stderr while an extension runs, since stdout carries the protocol.
- Outside runner RPC, a handler can raise `HostRPCError({"code": ..., "message": ...})` to choose the error code sent to Kodelet.
- Persistent widgets and surfaces can outlive the handler that opened them, but remain scoped to their conversation.
- ACP messages are limited to 64 MiB each. Pipe failures and oversized messages fail pending requests and stop the subprocess.

## Web plugin services

`kodelet_sdk.service` writes the optional server side of a [trusted web plugin](https://github.com/jingkaihe/kodelet/blob/main/docs/web-plugins/README.md) in Python. It needs Kodelet 0.10.0 or later with [plugin services enabled](https://github.com/jingkaihe/kodelet/blob/main/docs/MANUAL.md#trusted-web-plugins).

```python
#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["kodelet-sdk>=0.10"]
# ///
from kodelet_sdk import BaseModel, Field
from kodelet_sdk.service import Service, ServiceContext, ServiceDatabase

service = Service()
db = ServiceDatabase()


class Name(BaseModel):
    name: str = Field(min_length=1, max_length=80)


@service.method("name.get")
def get_name(_input, ctx: ServiceContext):
    return db.user(ctx).get("name")


@service.method("name.set", input_schema=Name)
def set_name(input: Name, ctx: ServiceContext):
    db.user(ctx).set("name", input.name)


if __name__ == "__main__":
    service.run_sync()
```

Copy the executable to the server yourself and give its absolute path in `plugin.json`: `"service": {"transport": "stdio", "command": "/srv/notebook/service.py"}`. The plugin's JavaScript then calls `await service.call("name.set", { name: "Ada" })`.

The service runs as the server's OS user, for all users, one call at a time with a limit of 30 seconds. Authorize with `ctx.user_id`, `ctx.roles`, and the optional `ctx.project_id`, not with identity from the input. Raise `ForbiddenError()` or `ConflictError(message)` to tell the caller why a call failed; they see other errors only as "plugin service failed". Tracebacks and `print()` go to stderr, which Kodelet 0.10.0 discards, so log to a file under `ctx.data_dir` if you need to. `ServiceDatabase` keeps JSON values in `kv.sqlite` under `ctx.data_dir`: `db.user(ctx)` for each user, and `db.project(ctx)` for each user in the selected project.

### Calling the runner from a service

With Kodelet 0.11.0 or later, declare both `service` and [`runnerRpc`](#runner-rpc-for-web-plugins) in the same manifest. When `workspace?.service` exists, calling `await workspace.service.call("workspace.label", {})` grants access to the selected workspace for **one request**. Ordinary `api.service.call(...)` never grants access. Add the following to the service above, before `service.run_sync()`:

```python
from kodelet_sdk import TypeAdapter
from kodelet_sdk.service import ForbiddenError, RunnerError


@service.method("workspace.label")
async def workspace_label(_input, ctx: ServiceContext) -> str:
    if ctx.runner is None:
        raise ForbiddenError()
    try:
        value = await ctx.runner.call("workspace.name", {})
    except RunnerError as exc:
        if exc.code == "forbidden":
            raise ForbiddenError() from None
        raise
    workspace = TypeAdapter(str).validate_python(value, strict=True)
    return f"{db.user(ctx).get('name', 'Guest')} — {workspace}"
```

Use `asyncio.gather` for independent calls. The SDK queues work beyond the daemon's concurrency limit (currently four, one if unspecified) and matches replies by ID. There is no total call cap, but every call shares the original 30-second deadline. Await dependent operations in order, especially writes, and don't retry automatically. A `RunnerError` is private to the service; its `code` is a string such as `"busy"` or `"stale_target"`. Don't save the handle or use it for background work. `project_id` scopes storage, not the workspace.

## Testing extensions

Test handlers without a subprocess:

```python
from kodelet_sdk import Extension, create_test_harness


async def test_tool():
    ext = Extension(name="example")

    @ext.tool("echo", description="Echo", input_schema={"type": "object"})
    async def echo(input, ctx):
        return {"content": input["text"]}

    harness = await create_test_harness(ext)
    result = await harness.execute_tool({"name": "echo", "input": {"text": "hi"}})
    assert result == {"content": "hi"}
```

## Examples

Run the inline calculator from a checkout with a configured Kodelet daemon:

```bash
uv run -s examples/sdk/inline-extension-session
```

Other examples:

- `examples/sdk/basic-agent-session` — one prompt and its final response.
- `examples/sdk/streaming-agent-session` — live assistant and tool output.
- `examples/changes/kodelet-extension-changes` — tool card, composer button, and panel template for the Web UI.
- `examples/history/kodelet-extension-history` — extension that runs in the server and queries saved conversations.
- `examples/review/kodelet-extension-review` — review command extension.
- `examples/workspace/kodelet-extension-workspace` — workspace helper/policy extension.
