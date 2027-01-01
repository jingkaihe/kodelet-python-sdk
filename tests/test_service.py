from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from kodelet_sdk import BaseModel, Field
from kodelet_sdk.service import (
    ConflictError,
    ForbiddenError,
    RunnerError,
    Service,
    ServiceContext,
    ServiceDatabase,
    ServiceRunner,
)

LIMIT = 1 << 20
CALLER = {"plugin": "notebook", "userId": "issuer|ada", "roles": ["user"], "projectId": "sky"}
BOUND = {**CALLER, "runner": True}


class NameInput(BaseModel):
    name: str = Field(min_length=1)


@pytest.fixture(autouse=True)
def plugin_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KODELET_PLUGIN_NAME", "notebook")
    monkeypatch.setenv("KODELET_PLUGIN_DATA_DIR", str(tmp_path))


def call(method: str, *, context: Any = CALLER, call_id: str = "1", **params: Any) -> bytes:
    request = {
        "jsonrpc": "2.0",
        "id": call_id,
        "method": method,
        "params": {**params, "context": context},
    }
    return json.dumps(request, ensure_ascii=False).encode() + b"\n"


async def exchange(service: Service, data: bytes) -> list[dict[str, Any]]:
    output = io.BytesIO()
    await service.run(io.BytesIO(data), output)
    assert output.getvalue().endswith(b"\n") or not output.getvalue()
    lines = output.getvalue().splitlines()
    assert all(len(line) <= LIMIT for line in lines)
    return [json.loads(line) for line in lines]


def outcome(reply: dict[str, Any]) -> Any:
    return reply["error"]["code"] if "error" in reply else reply["result"]


def runner_result(sequence: int, value: Any) -> bytes:
    reply = {"jsonrpc": "2.0", "id": f"1:{sequence}", "result": value}
    return json.dumps(reply, separators=(",", ":")).encode() + b"\n"


def runner_request(sequence: int, value: Any) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0", "id": f"1:{sequence}", "method": "rpc.runner.call",
        "params": {"method": "files.read", "input": value},
    }


async def read(runner: ServiceRunner, value: Any) -> Any:
    try:
        return await runner.call("files.read", value)
    except RunnerError as exc:
        return exc.code


async def test_runner_requires_literal_grant_and_keeps_uncaught_errors_private() -> None:
    service = Service()

    @service.method("read")
    async def handle(input: Any, ctx: ServiceContext) -> Any:
        if ctx.runner is None:
            return "unbound"
        return await ctx.runner.call("files.read", input)

    error = b'{"jsonrpc":"2.0","id":"1:1","error":{"code":-32000,"message":"forbidden"}}\n'
    replies = await exchange(
        service,
        b"".join(
            call("read", input={"runner": True}, context={**CALLER, "runner": grant})
            for grant in (None, False, 1, "true", {})
        )
        + call("read", context=BOUND, input={"path": "one"}) + error
        + call("read", context=BOUND, input=None) + runner_result(1, None),
    )
    assert [outcome(reply) for reply in replies[:5]] == ["unbound"] * 5
    assert replies[5:] == [
        runner_request(1, {"path": "one"}),
        {"jsonrpc": "2.0", "id": "1", "error": {"code": -32603, "message": "Internal error"}},
        runner_request(1, None),
        {"jsonrpc": "2.0", "id": "1", "result": None},
    ]


@pytest.mark.parametrize("duplicate", [False, True])
async def test_runner_window_refills_out_of_order_without_a_total_call_cap(duplicate: bool) -> None:
    service = Service()

    @service.method("many")
    async def many(inputs: list[int], ctx: ServiceContext) -> list[Any]:
        assert ctx.runner is not None
        return await asyncio.gather(*(read(ctx.runner, i) for i in inputs))

    values = list(range(1, 41))
    error = b'{"jsonrpc":"2.0","id":"1:3","error":{"code":-32000,"message":"busy"}}\n'
    request = call("many", input=values, context={**BOUND, "runnerConcurrency": 2})
    # A preloaded stream can reply to calls that haven't been issued yet.
    # Hold call 1 open and answer each subsequent call as the daemon receives it.
    daemon, child = socket.socketpair()
    reader, writer = await asyncio.open_connection(sock=daemon)
    with child, child.makefile("rb") as source, child.makefile("wb") as output:
        task = asyncio.create_task(service.run(source, output))
        try:
            async with asyncio.timeout(5):
                writer.write(request)
                assert json.loads(await reader.readline()) == runner_request(1, 1)
                for i in values[1:]:
                    assert json.loads(await reader.readline()) == runner_request(i, i)
                    if duplicate and i == 3:
                        writer.write(runner_result(2, False))
                        break
                    writer.write(error if i == 3 else runner_result(i, i))
                else:
                    writer.write(runner_result(1, "last"))
                result = outcome(json.loads(await reader.readline()))
                if duplicate:
                    assert result == ["failed", 2, *(["failed"] * 38)]
                else:
                    assert result == ["last", 2, "busy", *values[3:]]
        finally:
            writer.close()
            await writer.wait_closed()
            await task


@pytest.mark.parametrize("fail", [False, True])
async def test_runner_expires_on_exit_drops_queued_work_and_drains_pending(fail: bool) -> None:
    service = Service()
    saved: list[ServiceRunner] = []
    tasks: list[asyncio.Task[Any]] = []

    @service.method("early")
    async def early(_input: Any, ctx: ServiceContext) -> bool:
        assert ctx.runner is not None
        saved.append(ctx.runner)
        for value in (None, False):
            tasks.append(asyncio.create_task(read(ctx.runner, value)))
        await asyncio.sleep(0)
        if fail:
            raise ForbiddenError
        return True

    @service.method("reuse")
    async def reuse(_input: Any, ctx: ServiceContext) -> list[Any]:
        assert ctx.runner is not None
        return [*await asyncio.gather(*tasks), await read(saved[0], "old"),
                await read(ctx.runner, "new")]

    replies = await exchange(
        service,
        call("early", context=BOUND) + runner_result(1, "drained")
        + call("reuse", context=BOUND) + runner_result(1, False),
    )
    assert replies[0] == runner_request(1, None)
    assert outcome(replies[1]) == (-32003 if fail else True)
    assert replies[2] == runner_request(1, "new")
    assert outcome(replies[3]) == ["drained", "stale_target", "stale_target", False]


async def test_runner_rejects_bad_input_without_skipping_ids_and_counts_utf8_bytes() -> None:
    service = Service()
    room = LIMIT - len(json.dumps(runner_request(1, ""), separators=(",", ":")))
    text = "é" * (room // 2) + "x" * (room % 2)

    @service.method("probe")
    async def probe(_input: Any, ctx: ServiceContext) -> list[Any]:
        assert ctx.runner is not None
        with pytest.raises(RunnerError, match="invalid_input"):
            await ctx.runner.call("rpc.reserved", {})
        return [await read(ctx.runner, value) for value in (object(), text + "!", text)]

    replies = await exchange(service, call("probe", context=BOUND) + runner_result(1, []))
    assert replies[0] == runner_request(1, text)
    assert outcome(replies[1]) == ["invalid_input", "too_large", []]


async def test_invalid_runner_replies_close_the_exchange() -> None:
    service = Service()

    @service.method("probe")
    async def probe(_input: Any, ctx: ServiceContext) -> list[Any]:
        assert ctx.runner is not None
        return [await read(ctx.runner, 1), await read(ctx.runner, 2)]

    bad = [
        runner_result(2, True),
        b'{"jsonrpc":"2.0","id":"1:1"}\n',
        b'{"jsonrpc":"1.0","id":"1:1","result":1}\n',
        b'{"jsonrpc":"2.0","id":"1:1","result":true,"error":null}\n',
        b'{"jsonrpc":"2.0","id":"1:1","error":{"code":-32003,"message":"forbidden"}}\n',
        b'{"jsonrpc":"2.0","id":"1:1","error":{"code":-32000,"message":"private"}}\n',
        b"bad\n", runner_result(1, "x" * LIMIT), runner_result(1, True).rstrip(b"\n"),
    ]
    replies = await exchange(service, b"".join(call("probe", context=BOUND) + r for r in bad))
    assert replies == [
        runner_request(1, 1),
        {"jsonrpc": "2.0", "id": "1", "result": ["failed", "stale_target"]},
    ] * len(bad)


async def test_methods_receive_validated_input_and_the_verified_caller(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    service = Service()
    contexts: list[ServiceContext] = []

    @service.method("name.set", input_schema=NameInput)
    async def set_name(input: NameInput, ctx: ServiceContext) -> NameInput:
        print("saving")
        contexts.append(ctx)
        return input

    @service.method("echo")
    def echo(input: Any, _ctx: ServiceContext) -> Any:
        return input

    without_project = {key: value for key, value in CALLER.items() if key != "projectId"}
    replies = await exchange(
        service,
        call("name.set", input={"name": "Ada", "userId": "forged"}, call_id="a")
        + call("name.set", input={"name": "é"}, context=without_project)
        + call("name.set", input={"name": ""})
        + call("echo")
        + call("echo", input={"nested": [None, False]}),
    )
    assert replies[0] == {"jsonrpc": "2.0", "id": "a", "result": {"name": "Ada"}}
    assert [outcome(reply) for reply in replies[1:]] == [
        {"name": "é"}, -32602, {}, {"nested": [None, False]},
    ]
    assert contexts == [
        ServiceContext("notebook", "issuer|ada", ("user",), "sky", tmp_path),
        ServiceContext("notebook", "issuer|ada", ("user",), None, tmp_path),
    ]
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "saving\nsaving\n")


async def test_only_public_errors_reach_the_caller(capsys: pytest.CaptureFixture[str]) -> None:
    service = Service()
    errors: dict[str, Exception] = {
        "forbidden": ForbiddenError(),
        "conflict": ConflictError("Try\nagain"),
        "long": ConflictError("é" * 300),
        "crash": RuntimeError("private details"),
    }

    @service.method("fail")
    def fail(input: str, _ctx: ServiceContext) -> None:
        raise errors[input]

    @service.method("not-json")
    def not_json(_input: Any, _ctx: ServiceContext) -> object:
        return {"value": float("nan")}

    replies = await exchange(
        service,
        b"".join(call("fail", input=name) for name in errors) + call("not-json") + call("missing"),
    )
    assert [reply["error"] for reply in replies] == [
        {"code": -32003, "message": "Forbidden"},
        {"code": -32009, "message": "Try again"},
        {"code": -32009, "message": "Conflict"},
        {"code": -32603, "message": "Internal error"},
        {"code": -32603, "message": "Internal error"},
        {"code": -32601, "message": "Method not found"},
    ]
    assert "RuntimeError: private details" in capsys.readouterr().err


@pytest.mark.parametrize(
    "changes",
    [
        {"plugin": "other"},
        {"userId": " ada"},
        {"userId": "a\0b"},
        {"roles": None},
        {"roles": [""]},
        {"projectId": ""},
        {"projectId": None},
        {"runnerConcurrency": 0},
        {"runnerConcurrency": True},
        {"runnerConcurrency": 1.5},
    ],
)
async def test_invalid_identities_are_forbidden(changes: dict[str, Any]) -> None:
    service = Service()

    @service.method("echo")
    def echo(input: Any, _ctx: ServiceContext) -> Any:
        return input

    replies = await exchange(service, call("echo", context={**CALLER, **changes}))
    assert outcome(replies[0]) == -32003


async def test_framing_recovers_at_the_next_line_and_ignores_an_unfinished_one() -> None:
    service = Service()

    @service.method("size")
    def size(input: str, _ctx: ServiceContext) -> int:
        return len(input)

    @service.method("generate")
    def generate(input: int, _ctx: ServiceContext) -> str:
        return "x" * input

    room = LIMIT - len(call("size", input="")) + 1
    space = LIMIT - len(b'{"jsonrpc":"2.0","id":"1","result":""}')
    replies = await exchange(
        service,
        b'"\xff"\nnot JSON\n{}\n[]\n'
        + call("size", input="x" * room)
        + call("size", input="x" * (room + 1))
        + call("size", input="x" * (3 * LIMIT))
        + call("generate", input=space)
        + call("generate", input=space + 1)
        + call("size", input="ok")
        + call("size", input="unfinished").rstrip(b"\n"),
    )
    assert [reply["error"]["code"] for reply in replies[:4]] == [-32700, -32700, -32600, -32600]
    assert outcome(replies[4]) == room
    assert [(reply["id"], outcome(reply)) for reply in replies[5:7]] == [(None, -32600)] * 2
    assert len(outcome(replies[7])) == space
    assert [outcome(reply) for reply in replies[8:]] == [-32603, 2]


async def test_slow_calls_are_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kodelet_sdk.service._CALL_TIMEOUT_SEC", 0.01)
    service = Service()

    @service.method("wait")
    async def wait(_input: Any, _ctx: ServiceContext) -> None:
        await asyncio.sleep(60)

    replies = await asyncio.wait_for(exchange(service, call("wait")), timeout=5)
    assert outcome(replies[0]) == -32603


async def test_runner_deadline_does_not_lend_a_blocked_read_to_the_next_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("kodelet_sdk.service._CALL_TIMEOUT_SEC", 0.05)
    service = Service()
    unblock = threading.Event()

    class Blocked(io.BytesIO):
        def readline(self, size: int | None = -1, /) -> bytes:
            if self.tell():
                unblock.wait(2)
            return super().readline(size)

    @service.method("read")
    async def handle(_input: Any, ctx: ServiceContext) -> Any:
        assert ctx.runner is not None
        return await ctx.runner.call("files.read", {})

    source = Blocked(call("read", context=BOUND) + runner_result(1, True) + call("next"))
    output = io.BytesIO()
    try:
        await asyncio.wait_for(service.run(source, output), 1)
        assert json.loads(output.getvalue()) == runner_request(1, {})
    finally:
        unblock.set()


def test_method_names_are_checked() -> None:
    service = Service()

    @service.method("notes.add-1_x")
    def add() -> None: ...

    for name in ("notes.add-1_x", "", "rpc.internal", "a b", "1a", "a" * 129, "a\n"):
        with pytest.raises(ValueError, match="service method"):
            service.method(name)


@pytest.mark.parametrize(
    ("name", "value"),
    [("KODELET_PLUGIN_NAME", ""), ("KODELET_PLUGIN_DATA_DIR", "relative")],
)
async def test_service_must_be_started_by_kodelet(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=name):
        await Service().run(io.BytesIO(), io.BytesIO())
    with pytest.raises(RuntimeError, match=name):
        ServiceDatabase()


def test_database_separates_users_and_projects_and_persists(tmp_path: Path) -> None:
    ada = ServiceContext("notebook", "ada", (), "sky", tmp_path)
    ada_sea = ServiceContext("notebook", "ada", (), "sea", tmp_path)
    bob = ServiceContext("notebook", "bob", (), None, tmp_path)
    with ServiceDatabase() as db:
        db.user(ada).set("name", {"first": "Ada", "last": None})
        db.project(ada).set("name", "in sky")
        db.user(ada).set("empty", None)
        with pytest.raises(ForbiddenError):
            db.project(bob)
        with pytest.raises(ValueError, match="Invalid key"):
            db.user(ada).set(" name", 1)
        with pytest.raises(ValueError):
            db.user(ada).set("name", float("nan"))
    with ServiceDatabase() as db:
        assert db.user(ada_sea).get("name") == {"first": "Ada", "last": None}
        assert db.project(ada).get("name") == "in sky"
        assert db.project(ada_sea).get("name") is None
        assert db.user(bob).get("name", "nobody") == "nobody"
        assert db.user(ada).get("empty", "default") is None
        assert db.user(ada).delete("name") is True
        assert db.user(ada).delete("name") is False


def test_service_process_answers_while_stdin_stays_open(tmp_path: Path) -> None:
    script = tmp_path / "service.py"
    script.write_text(
        """
from kodelet_sdk.service import Service

service = Service()

@service.method("hello")
def hello(_input, ctx):
    print("stray output")
    return f"Hello, {ctx.user_id}"

service.run_sync()
"""
    )
    process = subprocess.Popen(
        [sys.executable, str(script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(os.environ),
    )
    assert process.stdin is not None and process.stdout is not None
    process.stdin.write(call("hello"))
    process.stdin.flush()
    assert json.loads(process.stdout.readline())["result"] == "Hello, issuer|ada"
    stdout, stderr = process.communicate(timeout=10)
    assert (process.returncode, stdout, stderr) == (0, b"", b"stray output\n")
