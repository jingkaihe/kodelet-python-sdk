"""Opt-in real-host gate: set KODELET_TEST_BINARY to an absolute Kodelet binary.

Only the model HTTP endpoint is a fixture. ACP, daemon, runner, persistence, and
the installed extension all run through real Kodelet/SDK code in isolated state.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

import kodelet_sdk
from kodelet_sdk import Client, ExecutionOptions
from kodelet_sdk.agent import RPCError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

pytestmark = pytest.mark.skipif(
    not os.getenv("KODELET_TEST_BINARY"), reason="set KODELET_TEST_BINARY"
)


@pytest.fixture
def tmp_path() -> Iterator[Path]:
    """Replace pytest's folder, which macOS keeps under the /var link.

    Kodelet saves a session's folder there without the /private prefix, and then
    refuses to resume the session with the full path.
    """

    with tempfile.TemporaryDirectory(
        prefix=".kodelet-sdk-test-", dir=Path.home(), ignore_cleanup_errors=True
    ) as path:
        yield Path(path)


def copy_search_binaries(home: Path) -> None:
    """Copy managed search binaries to avoid downloads without touching the live home."""

    for name in ("rg", "fd"):
        managed = Path.home() / ".kodelet/bin" / name
        shutil.copy2(
            managed if managed.is_file() else shutil.which(name) or name,
            home / ".kodelet/bin" / name,
        )


async def test_real_host_config_follow_ups_reload_and_resume(tmp_path: Path) -> None:
    binary = await asyncio.to_thread(
        Path(os.environ["KODELET_TEST_BINARY"]).resolve,
        strict=True,
    )
    sdk_source = (await asyncio.to_thread(Path(kodelet_sdk.__file__).resolve)).parents[1]
    home, state, workspace = (tmp_path / name for name in ("home", "state", "workspace"))
    for directory in (home / ".kodelet/bin", state, workspace / ".kodelet/extensions"):
        directory.mkdir(parents=True)
    copy_search_binaries(home)
    receipts = workspace / "receipts.jsonl"
    extension = workspace / ".kodelet/extensions/kodelet-extension-proof"
    extension.write_text(
        f"""#!{sys.executable}
import sys
sys.path.insert(0, {str(sdk_source)!r})
"""
        + r"""
import json
import os
from pathlib import Path
from kodelet_sdk import BaseModel, Extension

ext = Extension(name="proof")
settings = None


class Settings(BaseModel):
    marker: str
    hidden: str
    visible: str
    revision: int
    nested: dict


def record(event, ctx):
    receipt = {
        "event": dict(event),
        "pid": os.getpid(),
        "config": getattr(ctx, "config", None),
    }
    with (Path(ctx.cwd) / "receipts.jsonl").open("a") as output:
        output.write(json.dumps(receipt) + "\n")


@ext.on("session.start")
def configure(event, ctx):
    global settings
    record(event, ctx)
    settings = Settings.model_validate(ctx.config)


@ext.on_initialize
def register_from_config(params):
    config = params.get("extension", {}).get("config", {})
    if config.get("marker"):
        @ext.tool("configured_value", description="Read initialized extension settings")
        def configured_value(_input, ctx):
            assert settings.marker == ctx.config["marker"]
            content = {
                "marker": settings.marker,
                "nested": settings.nested,
            }
            return {"content": json.dumps(content)}
    if isinstance(config.get("google_model"), str):
        ext.register_profile(
            "proof-google",
            provider="google",
            model=config["google_model"],
            hidden=True,
        )


@ext.on("turn.end")
def turn_end(event, ctx):
    record(event, ctx)
    return {
        "followUps": [
            {
                "text": settings.hidden,
                "visibility": "hidden",
                "key": "hidden-stream",
                "revision": settings.revision,
            },
        ],
    }


@ext.on("agent.end")
def agent_end(event, ctx):
    record(event, ctx)
    return {
        "followUps": [
            {
                "text": settings.visible,
                "key": "visible-stream",
                "revision": settings.revision,
            },
        ],
    }


ext.run_sync()
""",
    )
    extension.chmod(0o700)
    requests: list[dict[str, Any]] = []
    hold_started = asyncio.Event()
    release_hold = asyncio.Event()

    def user_texts(request: dict[str, Any]) -> list[str]:
        return [
            "".join(part["text"] for part in msg["content"])
            for msg in request["messages"]
            if msg["role"] == "user"
        ]

    async def provider(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            headers = (await reader.readuntil(b"\r\n\r\n")).decode()
            size = next(
                int(line.split(":", 1)[1])
                for line in headers.split("\r\n")
                if line.lower().startswith("content-length:")
            )
            request = json.loads(await reader.readexactly(size))
            streaming = request.get("stream", False)
            if streaming:
                requests.append(request)
                (tmp_path / "model-requests.json").write_text(json.dumps(requests, indent=2))
                if any("HOLD_FOR_STOP" in text for text in user_texts(request)):
                    hold_started.set()
                    await release_hold.wait()
            message: dict[str, Any] = {"role": "assistant", "content": "fixture answer"}
            finish = "stop"
            if streaming and len(requests) == 1:
                message = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "read-config",
                            "type": "function",
                            "function": {"name": "configured_value", "arguments": "{}"},
                        }
                    ],
                }
                finish = "tool_calls"
            response = {
                "id": "fixture",
                "object": "chat.completion.chunk" if streaming else "chat.completion",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "delta" if streaming else "message": message,
                        "finish_reason": finish,
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }
            body = json.dumps(response).encode()
            content_type = "application/json"
            if streaming:
                body = b"data: " + body + b"\n\ndata: [DONE]\n\n"
                content_type = "text/event-stream"
            response_headers = (
                "HTTP/1.1 200 OK\r\n"
                f"Content-Type: {content_type}\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            )
            writer.write(response_headers.encode() + body)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    model = await asyncio.start_server(provider, "127.0.0.1", 0)
    model_port = model.sockets[0].getsockname()[1]
    settings: dict[str, Any] = {
        "marker": uuid4().hex,
        "hidden": uuid4().hex,
        "visible": uuid4().hex,
        "revision": 1,
        "google_model": "gemini-3.8-flash",
        "nested": {
            "enabled": False,
            "ratio": 0.5,
            "items": [1, "two"],
        },
    }
    config: dict[str, Any] = {
        "profile": "proof",
        "profiles": {
            "proof": {
                "provider": "openai",
                "model": "gpt-4o",
                "weak_model": "gpt-4o",
                "max_tokens": 256,
                "openai": {
                    "platform": "openai",
                    "base_url": f"http://127.0.0.1:{model_port}",
                    "api_mode": "chat_completions",
                    "api_key_env_var": "KODELET_PROOF_KEY",
                },
            }
        },
        "extensions": {
            "enabled": True,
            "discover_path": False,
            "config": {"proof": settings},
        },
        "skills": {"enabled": False},
        "tracing": {"enabled": False},
        "serve": {
            "host": "127.0.0.1",
            "port": 0,
            "web_auth_mode": "token",
            "runner_auth_mode": "token",
            "embedded_runner": True,
            "runner_workspace": str(workspace),
            "runner_settings": {"skills": {"enabled": False}, "code_mode": "off"},
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(json.dumps(config))  # JSON is valid YAML.
    config_path.chmod(0o600)
    env = {
        **os.environ,
        "HOME": str(home),
        "KODELET_BASE_PATH": str(state),
        "KODELET_CONFIG_FILE": str(config_path),
        "KODELET_CONFIG_FILE_MODE": "isolated",
        "KODELET_SERVER": "",
        "KODELET_AUTH_TOKEN": "",
        "KODELET_PROOF_KEY": "local-fixture-only",
    }

    async def cli(*args: str) -> str:
        process = await asyncio.create_subprocess_exec(
            str(binary),
            *args,
            cwd=workspace,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=30)
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        assert process.returncode == 0, stderr.decode()
        return stdout.decode()

    client: Client | None = None
    try:
        version = json.loads(await cli("version"))
        await cli("server", "start")
        connection = json.loads((state / "server/connection.json").read_text())
        assert connection["url"].startswith("http://127.0.0.1:")
        env["KODELET_AUTH_TOKEN"] = (state / "server/client-token").read_text().strip()
        client = Client(
            command=str(binary),
            cwd=workspace,
            env=env,
            server=connection["url"],
        )
        options = ExecutionOptions(allowed_tools=["configured_value"], code_mode="off")
        session = await client.create_session(options=options, max_turns=8)
        response = await asyncio.wait_for(session.run_and_wait("Exercise the extension"), 30)
        recorded = [json.loads(line) for line in receipts.read_text().splitlines()]
        initialized = [entry for entry in recorded if entry["event"]["event"] == "session.start"]
        assert initialized and all(entry["config"] == settings for entry in initialized), (
            "host YAML did not reach session.start as ctx.config",
            initialized,
        )
        assert all(entry["pid"] not in (os.getpid(), connection["pid"]) for entry in recorded)
        assert len(requests) == 3, "tool iteration + hidden continuation + visible continuation"
        assert any(
            entry["event"]["event"] == "turn.end" and entry["event"].get("response") == ""
            for entry in recorded
        )
        tool_messages = [msg for msg in requests[1]["messages"] if msg["role"] == "tool"]
        assert len(tool_messages) == 1
        tool_content = tool_messages[0]["content"].removeprefix("<result>\n")
        assert json.loads(tool_content.removesuffix("\n</result>\n")) == {
            "marker": settings["marker"],
            "nested": settings["nested"],
        }
        for index, expected in enumerate(
            ([], [settings["hidden"]], [settings["hidden"], settings["visible"]])
        ):
            actual = [
                text
                for text in user_texts(requests[index])
                if text in (settings["hidden"], settings["visible"])
            ]
            assert actual == expected
        updates = [
            event.data
            for event in response.events
            if event.type == "event" and event.data.get("sessionUpdate") == "user_message_chunk"
        ]
        (tmp_path / "acp-events.json").write_text(json.dumps(response.events, indent=2))
        assert len(updates) == 1
        assert updates[0]["_meta"]["kodelet/extensionId"] == "proof"
        assert updates[0]["content"]["text"] == f"Extension: proof\n\n{settings['visible']}"
        assert settings["hidden"] not in json.dumps(response.events)
        assert settings["visible"] not in response.content
        histories: dict[str, str] = {}
        for format_name in ("text", "markdown", "json", "raw"):
            history = await cli(
                "--server",
                connection["url"],
                "conversation",
                "show",
                session.id,
                "--format",
                format_name,
            )
            (tmp_path / f"history-{format_name}.txt").write_text(history)
            histories[format_name] = history
            assert settings["visible"] in history
            assert (settings["hidden"] in history) == (format_name == "raw")
        print(
            "PASS: YAML -> session.start/Pydantic -> tool; tool-only turn.end; "
            "both follow-up hooks; ACP attribution; hidden/visible history"
        )

        # The saved conversation is searchable and readable through ACP, matching the CLI.
        found: list[dict[str, Any]] = []
        for _ in range(50):
            results = await client.search_conversations('"Exercise the extension"', matches=1)
            found = [dict(item) for item in results["conversations"] if item["id"] == session.id]
            if found:
                break
            await asyncio.sleep(0.2)
        assert found, ("search never returned the saved conversation", results)
        assert found[0]["matches"] == [{
            "entryIndex": 0,
            "role": "user",
            "kind": "text",
            "snippet": "**Exercise the extension**",
        }]
        saved = await client.get_conversation(session.id)
        assert saved.get("markdown") == histories["markdown"], "ACP and CLI markdown differ"
        messages = (await client.get_conversation(session.id, format="messages")).get("messages")
        assert messages and messages[0] == {"role": "user", "content": "Exercise the extension"}
        with pytest.raises(kodelet_sdk.ConversationNotFoundError):
            await client.get_conversation(f"missing-{uuid4().hex}")
        print("PASS: ACP conversation search + get match the saved transcript and CLI markdown")

        # The event log answers read-only SQL over the same conversation, matching the CLI.
        sql = (
            "SELECT entry_index, role, kind, content FROM events "
            f"WHERE conversation_id = '{session.id}' ORDER BY entry_index LIMIT 1"
        )
        queried = await client.query_conversations(sql)
        for _ in range(50):
            if queried["rows"]:
                break
            await asyncio.sleep(0.2)
            queried = await client.query_conversations(sql)
        assert queried["columns"] == ["entry_index", "role", "kind", "content"]
        assert queried["rows"] == [[0, "user", "text", "Exercise the extension"]], queried
        cli_query = await cli(
            "--server",
            connection["url"],
            "conversation",
            "query",
            "--json",
            sql,
        )
        assert json.loads(cli_query)["rows"] == queried["rows"], "ACP and CLI query rows differ"
        with pytest.raises(RPCError, match="no such column"):
            await client.query_conversations("SELECT nope FROM events")
        print("PASS: ACP conversation query reads the saved event log like the CLI")

        # Status reflects the finished conversation, and stop cancels an in-flight turn.
        idle_status = await client.get_conversation_status(session.id)
        assert idle_status["id"] == session.id
        assert idle_status["running"] is False
        assert idle_status["messageCount"] >= 2
        assert idle_status["usage"]["inputTokens"] > 0
        with pytest.raises(kodelet_sdk.ConversationNotFoundError):
            await client.get_conversation_status(f"missing-{uuid4().hex}")

        held_run = asyncio.create_task(session.run_and_wait("HOLD_FOR_STOP"))
        await asyncio.wait_for(hold_started.wait(), 15)
        running_status = await client.get_conversation_status(session.id)
        assert running_status["running"] is True
        latest = running_status.get("latestTurn")
        assert latest is not None and latest["status"] in ("accepted", "running")
        await client.stop_conversation(session.id, turn_id=latest["id"])
        for _ in range(50):
            stopped_status = await client.get_conversation_status(session.id)
            if not stopped_status["running"]:
                break
            await asyncio.sleep(0.1)
        assert stopped_status["running"] is False
        stopped_turn = stopped_status.get("latestTurn")
        assert stopped_turn is not None and stopped_turn["status"] == "cancelled"
        release_hold.set()
        await asyncio.wait_for(held_run, 15)
        print("PASS: ACP conversation status + stop observe and cancel a running turn")

        # Restart both ACP and the daemon: deduplication must come from saved state.
        conversation_id = session.id
        await client.close()
        await cli("server", "restart")
        restarted = json.loads((state / "server/connection.json").read_text())
        assert restarted["instanceId"] != connection["instanceId"]
        env["KODELET_AUTH_TOKEN"] = (state / "server/client-token").read_text().strip()
        client = Client(
            command=str(binary),
            cwd=workspace,
            env=env,
            server=restarted["url"],
        )
        session = await client.create_session(
            resume=conversation_id,
            options=options,
            max_turns=8,
        )
        await asyncio.wait_for(
            session.run_and_wait("Resume without duplicate notifications"),
            30,
        )
        assert len(requests) == 5, "persisted revisions must suppress both duplicate follow-ups"
        for text in (settings["hidden"], settings["visible"]):
            assert user_texts(requests[-1]).count(text) == 1
        print("PASS: daemon restart + saved resume suppress duplicate revisions (one model call)")

        # Change trusted config without restarting the daemon, then reload resources.
        settings.update(hidden=uuid4().hex, visible=uuid4().hex, revision=2)
        config_path.write_text(json.dumps(config))
        await asyncio.wait_for(session.run_and_wait("/reload"), 30)
        assert len(requests) == 5, "resource reload must not call the model"
        await asyncio.wait_for(session.run_and_wait("Consume the revised notifications"), 30)
        assert len(requests) == 8, "higher revisions must trigger both continuations"
        for text in (settings["hidden"], settings["visible"]):
            assert user_texts(requests[-1]).count(text) == 1
        recorded = [json.loads(line) for line in receipts.read_text().splitlines()]
        refreshed = [
            entry
            for entry in recorded
            if entry["event"]["event"] == "session.start" and entry["config"] == settings
        ]
        assert refreshed, "resource reload must initialize Python with updated config"
        assert refreshed[-1]["pid"] != initialized[0]["pid"]
        current = json.loads((state / "server/connection.json").read_text())
        assert current["instanceId"] == restarted["instanceId"], "reload restarted the daemon"
        print("PASS: /reload refreshes ctx.config without daemon restart; revision 2 accepted once")
        sdk_hashes = {}
        for name in ("__init__.py", "api.py", "context.py"):
            source = sdk_source / "kodelet_sdk" / name
            sdk_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        evidence = {
            "host": version,
            "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "sdk_sha256": sdk_hashes,
            "sdk_source": str(sdk_source),
            "model_requests": len(requests),
            "conversation_id": conversation_id,
            "isolation": str(tmp_path),
            "provider": "local deterministic HTTP fixture, not a live LLM",
        }
        (tmp_path / "evidence.json").write_text(json.dumps(evidence, indent=2))
        print(json.dumps(evidence, indent=2))
    finally:
        try:
            if client is not None:
                await client.close()
        finally:
            try:
                await cli("server", "stop")
            finally:
                model.close()
                await model.wait_closed()


async def _scripted_model(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Turn the message ``CALL <tool> <json>`` into that tool call."""

    headers = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
    size = int(headers.split("content-length:", 1)[1].split("\r\n", 1)[0])
    request = json.loads(await reader.readexactly(size))
    last = request["messages"][-1]
    text = "".join(part["text"] for part in last["content"]) if last["role"] == "user" else ""
    message: dict[str, Any] = {"role": "assistant", "content": "done"}
    streaming = request.get("stream", False)
    if streaming and text.startswith("CALL "):
        _, name, arguments = text.split(" ", 2)
        function = {"name": name, "arguments": arguments}
        call = {"index": 0, "id": f"call-{name}", "type": "function", "function": function}
        message = {"role": "assistant", "tool_calls": [call]}
    body = json.dumps({
        "id": "fixture",
        "object": "chat.completion.chunk" if streaming else "chat.completion",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "delta" if streaming else "message": message,
            "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
        }],
    }).encode()
    if streaming:
        body = b"data: " + body + b"\n\ndata: [DONE]\n\n"
    content_type = "text/event-stream" if streaming else "application/json"
    writer.write(
        f"HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body
    )
    await writer.drain()
    writer.close()


class _Host:
    """An isolated Kodelet server on its own port, with its own home and data."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.workspace = root / "workspace"
        self.url = ""
        self.env = {
            **os.environ,
            "HOME": str(root / "home"),
            "KODELET_BASE_PATH": str(root / "state"),
            "KODELET_CONFIG_FILE": str(root / "config.yaml"),
            "KODELET_CONFIG_FILE_MODE": "isolated",
            "KODELET_SERVER": "",
            "KODELET_AUTH_TOKEN": "",
            "KODELET_PROOF_KEY": "local-fixture-only",
        }

    async def cli(self, *args: str) -> str:
        def run() -> str:
            return subprocess.run(
                [os.environ["KODELET_TEST_BINARY"], *args],
                cwd=self.workspace, env=self.env, check=True, capture_output=True, timeout=30,
            ).stdout.decode()

        return await asyncio.to_thread(run)

    async def api(self, path: str, body: Any = None) -> Any:
        """Call the server as its Web UI does, and return an error's status."""

        def request() -> Any:
            message = urllib.request.Request(
                f"{self.url}/api{path}",
                data=None if body is None else json.dumps(body).encode(),
                headers={
                    "Authorization": f"Bearer {self.env['KODELET_AUTH_TOKEN']}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(message, timeout=30) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as exc:
                return exc.code

        return await asyncio.to_thread(request)


@asynccontextmanager
async def _running_host(root: Path, executables: dict[str, str]) -> AsyncIterator[_Host]:
    host = _Host(root)
    extensions = root / "home/.kodelet/extensions"
    for directory in (extensions, root / "home/.kodelet/bin", root / "state", host.workspace):
        directory.mkdir(parents=True)
    copy_search_binaries(root / "home")
    for name, script in executables.items():
        path = extensions / f"kodelet-extension-{name}"
        path.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{script}'\n")
        path.chmod(0o700)
    model = await asyncio.start_server(_scripted_model, "127.0.0.1", 0)
    port = model.sockets[0].getsockname()[1]
    profile = {
        "provider": "openai",
        "model": "gpt-4o",
        "weak_model": "gpt-4o",
        "openai": {
            "base_url": f"http://127.0.0.1:{port}",
            "api_mode": "chat_completions",
            "api_key_env_var": "KODELET_PROOF_KEY",
        },
    }
    config = {
        "profile": "proof",
        "profiles": {"proof": profile},
        "extensions": {"enabled": True, "discover_path": False},
        "skills": {"enabled": False},
        "serve": {
            "host": "127.0.0.1",
            "port": 0,
            "web_plugin_services": {"enabled": True},
            "runner_workspace": str(host.workspace),
            "runner_settings": {"skills": {"enabled": False}, "code_mode": "off"},
        },
    }
    (root / "config.yaml").write_text(json.dumps(config))
    (root / "config.yaml").chmod(0o600)
    try:
        await host.cli("server", "start")
        host.url = json.loads((root / "state/server/connection.json").read_text())["url"]
        token = root / "state/server/client-token"
        host.env["KODELET_AUTH_TOKEN"] = token.read_text().strip()
        yield host
    finally:
        try:
            await host.cli("server", "stop")
        finally:
            model.close()
            await model.wait_closed()


async def _eventually(check: Callable[[], Awaitable[Any]]) -> Any:
    for _ in range(50):
        if result := await check():
            return result
        await asyncio.sleep(0.1)
    raise AssertionError("the server never answered as expected")


def _create_changed_repository(folder: Path) -> None:
    (folder / "app.py").write_text("one\n")
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    for args in (["init"], ["add", "."], ["commit", "-m", "init"]):
        subprocess.run(["git", *identity, *args], cwd=folder, check=True, capture_output=True)
    (folder / "app.py").write_text("one\ntwo\n")


async def test_real_host_panels_cards_buttons_and_server_extension(tmp_path: Path) -> None:
    """The examples, written with the public API, against Kodelet 0.10.0 or later."""

    examples = {
        name: str(EXAMPLES / name / f"kodelet-extension-{name}") for name in ("changes", "history")
    }
    async with _running_host(tmp_path, examples) as host:
        _create_changed_repository(host.workspace)

        # A project copies the panel, and its sidebar lists the matching items.
        await host.cli("project", "create", "Demo", "--cwd", str(host.workspace))
        project = (await host.api("/projects"))["projects"][0]
        base = f"/projects/{project['id']}"
        templates = (await host.api(f"{base}/panel-templates"))["templates"]
        assert [(item["id"], item["added"]) for item in templates] == [
            ("changes/review-notes", False)
        ]
        await host.api(f"{base}/panel-templates", {"id": "changes/review-notes"})
        panels = (await host.api(f"{base}/panels"))["panels"]
        assert [panel["name"] for panel in panels] == ["review-notes"]
        notes = [{"title": "Open one", "resolved": False}, {"title": "Old one", "resolved": True}]
        items = [{"data": note} for note in notes]
        change = {"collection": "review-notes", "items": items}
        assert len((await host.api(f"{base}/data/apply", change))["items"]) == 2
        invalid = {"collection": "review-notes", "items": [{"data": {"title": ""}}]}
        assert await host.api(f"{base}/data/apply", invalid) == 400
        sections = (await host.api(f"{base}/sidebar"))["sections"]
        assert [row["label"] for row in sections[0]["rows"]] == ["Open one"]
        print("PASS: panel template listed, added to a project, and shown in its sidebar")

        # The button names a command that the composer can run.
        query = f"runnerId={project['runnerId']}&cwd={host.workspace}"
        commands = (await host.api(f"/chat/slash-commands?{query}"))["commands"]
        buttons = {item["name"]: item["button"] for item in commands if "button" in item}
        assert buttons == {"review-changes": {"title": "Review changes", "icon": "check"}}
        print("PASS: composer button listed with its command")

        client = Client(
            command=os.environ["KODELET_TEST_BINARY"],
            cwd=host.workspace, env=host.env, server=host.url,
        )
        try:
            # A result is saved with its own copy of the card.
            session = await client.create_session()
            await asyncio.wait_for(session.run_and_wait("CALL changed_files {}"), 30)
            saved = await host.api(f"/conversations/{session.id}/tools/call-changed_files")
            metadata = saved["result"]["metadata"]
            assert metadata["cardHtml"] == (EXAMPLES / "changes/card.html").read_text()
            assert metadata["data"]["files"] == [{"path": "app.py", "added": 1, "removed": 0}]
            print("PASS: tool card saved with its result")

            # The server extension knows the calling runner, whose failure it finds.
            failing = await client.create_session()
            await asyncio.wait_for(
                failing.run_and_wait('CALL changed_files {"target": "no-such-ref"}'), 30
            )
            inventory = (await host.api(f"/chat/tool-inventory?{query}"))["extensions"]
            assert {item["id"]: item["scope"] for item in inventory}["history"] == "daemon"

            async def failures() -> str | None:
                asking = await client.create_session()
                answer = [event async for event in asking.stream("CALL failed_tools {}")]
                results = [event.data.result for event in answer if event.type == "tool.result"]
                return results[0] if "no-such-ref" in results[0] else None

            assert "changed_files" in await asyncio.wait_for(_eventually(failures), 60)
            print("PASS: server extension queried conversations for the calling runner")
        finally:
            await client.close()


async def test_real_host_calls_a_python_plugin_service(tmp_path: Path) -> None:
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    service = plugin / "service.py"
    service.write_text(
        f"""#!{sys.executable}
from kodelet_sdk import BaseModel
from kodelet_sdk.service import ConflictError, Service, ServiceContext, ServiceDatabase

service = Service()
db = ServiceDatabase()


class Name(BaseModel):
    name: str


@service.method("name.set", input_schema=Name)
def set_name(input: Name, ctx: ServiceContext) -> str:
    if input.name == "taken":
        raise ConflictError("That name is taken")
    db.user(ctx).set("name", input.name)
    return db.user(ctx).get("name")


service.run_sync()
"""
    )
    service.chmod(0o700)
    (plugin / "index.js").write_text("export default function activate() {}\n")
    transport = {"transport": "stdio", "command": str(service)}
    manifest = {"name": "notebook", "apiVersion": 1, "service": transport}
    (plugin / "plugin.json").write_text(json.dumps(manifest))
    async with _running_host(tmp_path / "host", {}) as host:
        await host.cli("web-plugin", "install", "--trust", "--trust-service", str(plugin))
        installed = (await host.api("/web-plugins"))["plugins"][0]

        async def call(name: Any) -> Any:
            body = {"method": "name.set", "params": {"name": name}}
            return await host.api(f"/web-plugins/notebook/{installed['digest']}/rpc", body)

        assert await call("Ada") == {"result": "Ada"}
        assert await call(None) == 400
        assert await call("taken") == 409
        print("PASS: Python plugin service called through the server")


async def test_real_host_direct_and_service_bound_workspace_rpc(tmp_path: Path) -> None:
    """Both Web UI endpoints reach the same installed Python companion on 0.11+."""

    async with _running_host(tmp_path, {}) as host:
        runner = (await host.api("/runners"))["runners"][0]
        if runner["kodeletVersion"].startswith("0.10."):
            pytest.skip("runner RPC requires Kodelet 0.11.0")
        assert runner["workspaceRpc"]
        companion = tmp_path / "home/.kodelet/plugins/test@sdk/extensions/echo"
        companion.mkdir(parents=True)
        executable = companion / "kodelet-extension-echo"
        executable.write_text(
            f"""#!{sys.executable}
import asyncio
from pathlib import Path
from kodelet_sdk import Extension, RPCContext

ext = Extension()

@ext.rpc("workspace.echo", version=2)
async def echo(index: int, ctx: RPCContext) -> list[int | str | None]:
    if index == 1:
        await asyncio.sleep(0.1)
    marker = (Path(ctx.cwd) / "marker").read_text()
    return [index, marker, ctx.plugin, ctx.runner_id, ctx.user_id, ctx.conversation_id]

ext.run_sync()
"""
        )
        executable.chmod(0o700)
        plugin = tmp_path / "plugin"
        plugin.mkdir()
        service = plugin / "service.py"
        service.write_text(
            f"""#!{sys.executable}
import asyncio
from kodelet_sdk.service import ForbiddenError, Service

service = Service()

@service.method("batch")
async def batch(_input, ctx):
    if ctx.runner is None:
        raise ForbiddenError()
    return await asyncio.gather(*(ctx.runner.call("workspace.echo", i) for i in range(1, 41)))

service.run_sync()
"""
        )
        service.chmod(0o700)
        manifest = {
            "name": "probe", "apiVersion": 1,
            "service": {"transport": "stdio", "command": str(service)},
            "runnerRpc": {
                "extension": "test@sdk/echo", "version": 2, "methods": ["workspace.echo"],
            },
        }
        (plugin / "plugin.json").write_text(json.dumps(manifest))
        (plugin / "index.js").write_text("export default function activate() {}\n")
        await host.cli("web-plugin", "install", "--trust", str(plugin))
        installed = (await host.api("/web-plugins"))["plugins"][0]
        base = f"/web-plugins/probe/{installed['digest']}"
        draft = tmp_path / "draft"
        draft.mkdir()
        (draft / "marker").write_text("only on runner")
        target = {
            "kind": "draft", "runnerId": runner["id"], "generation": runner["generation"],
            "draftId": "sdk-draft", "cwd": str(draft),
        }
        expected = ["only on runner", "probe", runner["id"], "token", None]
        direct = {"target": target, "method": "workspace.echo", "input": 0}
        assert await host.api(f"{base}/runner-rpc", direct) == {"result": [0, *expected]}
        assert await host.api(f"{base}/runner-rpc", {**direct, "input": "0"}) == 400
        assert await host.api(f"{base}/rpc", {"method": "batch"}) == 403
        result = await host.api(f"{base}/rpc", {"target": target, "method": "batch"})
        assert result == {"result": [[i, *expected] for i in range(1, 41)]}
        print("PASS: direct runner RPC and 40 concurrent service calls on a bound workspace")
