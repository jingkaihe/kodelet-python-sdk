from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from kodelet_sdk import BaseModel, Field
from kodelet_sdk.service import (
    ConflictError,
    ForbiddenError,
    Service,
    ServiceContext,
    ServiceDatabase,
)

LIMIT = 1 << 20
CALLER = {"plugin": "notebook", "userId": "issuer|ada", "roles": ["user"], "projectId": "sky"}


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
