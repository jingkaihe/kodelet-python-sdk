from __future__ import annotations

from typing import Any, cast

import pytest

from kodelet_sdk import (
    BaseModel,
    ComposerButtonIcon,
    Extension,
    Field,
    PanelCollection,
    PanelSidebar,
    TypeAdapter,
    create_test_harness,
)


class Task(BaseModel):
    title: str = Field(min_length=1)
    due: str | None = None


def tasks(**overrides: Any) -> PanelCollection:
    values = {"name": "tasks", "description": "Tasks.", "schema": Task, **overrides}
    return cast(PanelCollection, values)


def open_tasks(**overrides: Any) -> PanelSidebar:
    values = {"title": "Open tasks", "collection": "tasks", "label": "title", **overrides}
    return cast(PanelSidebar, values)


async def test_registrations_are_declared_only_when_present() -> None:
    harness = await create_test_harness(Extension())
    init = await harness.initialize()
    assert not {"panelTemplates", "toolCards", "composerButtons", "host"} & init.keys()


async def test_panel_template_declares_every_field_and_is_a_snapshot() -> None:
    ext = Extension()
    schema: dict[str, Any] = {"type": "object", "properties": {"note": {"default": None}}}
    where: dict[str, Any] = {"done": False, "owner": None}
    ext.register_panel_template(
        name="board",
        title="Task board",
        html="<h1>Tasks</h1>",
        description="Shows tasks.",
        icon="board",
        sites=("cdn.jsdelivr.net",),
        collections=[tasks(), tasks(name="notes", schema=schema)],
        sidebar=open_tasks(where=where),
    )
    ext.register_panel_template(name="plain", title="Plain", html="<p>Plain</p>")
    schema.clear()
    where.clear()

    harness = await create_test_harness(ext)
    declared = (await harness.initialize())["panelTemplates"]
    assert declared == [
        {
            "name": "board",
            "title": "Task board",
            "description": "Shows tasks.",
            "icon": "board",
            "sites": ["cdn.jsdelivr.net"],
            "html": "<h1>Tasks</h1>",
            "collections": [
                {
                    "name": "tasks",
                    "description": "Tasks.",
                    "schema": Task.model_json_schema(),
                },
                {
                    "name": "notes",
                    "description": "Tasks.",
                    "schema": {"type": "object", "properties": {"note": {"default": None}}},
                },
            ],
            "sidebar": {
                "title": "Open tasks",
                "collection": "tasks",
                "label": "title",
                "where": {"done": False, "owner": None},
            },
        },
        {"name": "plain", "title": "Plain", "html": "<p>Plain</p>"},
    ]
    declared[0]["collections"].clear()
    assert len((await harness.initialize())["panelTemplates"][0]["collections"]) == 2


async def test_panel_collection_accepts_type_adapters() -> None:
    ext = Extension()
    collection = tasks(schema=TypeAdapter(dict[str, int]))
    ext.register_panel_template(name="a", title="A", html="x", collections=[collection])
    init = await (await create_test_harness(ext)).initialize()
    assert init["panelTemplates"][0]["collections"][0]["schema"]["type"] == "object"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"name": "Board"}, "names must have"),
        ({"name": "board\n"}, "names must have"),
        ({"name": "a" * 64}, "names must have"),
        ({"title": " "}, "needs a title and html"),
        ({"html": ""}, "needs a title and html"),
        ({"sites": "cdn.jsdelivr.net"}, "list of hosts"),
        ({"collections": [tasks(name="My tasks")]}, "collections need"),
        ({"collections": [tasks(description=" ")]}, "collections need"),
        ({"collections": [tasks(schema={})]}, "collections need"),
        ({"collections": [tasks(schema={"default": object()})]}, "must be JSON"),
        ({"sidebar": open_tasks(title="x" * 61)}, "title must have 1 to 60"),
        ({"sidebar": open_tasks(collection="No spaces")}, "valid collection"),
        ({"sidebar": open_tasks(label="")}, "label must have 1 to 80"),
        ({"sidebar": open_tasks(filter={"done": False})}, "unknown fields: filter"),
        ({"sidebar": open_tasks(where={"at": float("nan")})}, "must be JSON"),
        ({"sidebar": {"title": "Open"}}, "valid collection"),
    ],
)
def test_panel_template_rejects_invalid_values(overrides: dict[str, Any], message: str) -> None:
    ext = Extension()
    values: dict[str, Any] = {"name": "board", "title": "Board", "html": "x", **overrides}
    with pytest.raises(ValueError, match=message):
        ext.register_panel_template(**values)


def test_panel_template_names_are_unique() -> None:
    ext = Extension()
    ext.register_panel_template(name="board", title="Board", html="x")
    with pytest.raises(ValueError, match="Duplicate panel template: board"):
        ext.register_panel_template(name="board", title="Board", html="x")


async def test_tool_card_belongs_to_a_registered_tool() -> None:
    ext = Extension()
    with pytest.raises(ValueError, match="registered by this extension: report"):
        ext.register_tool_card(tool="report", html="<p></p>")

    @ext.tool("report", description="Report")
    def report() -> str:
        return "done"

    html = "é" * (32 * 1024)
    for invalid in ("", " \n", html + "x"):
        with pytest.raises(ValueError, match="nonempty and at most 64 KiB"):
            ext.register_tool_card(tool="report", html=invalid)
    ext.register_tool_card(tool="report", html=html)
    with pytest.raises(ValueError, match="Duplicate tool card: report"):
        ext.register_tool_card(tool="report", html="x")

    init = await (await create_test_harness(ext)).initialize()
    assert init["toolCards"] == [{"tool": "report", "html": html}]


async def test_composer_button_runs_a_registered_primary_command() -> None:
    ext = Extension()

    @ext.command("/review", description="Review", aliases=["check"])
    def review() -> None: ...

    @ext.command("deploy", description="Deploy")
    def deploy() -> None: ...

    for command, message in (
        ("", "without / or arguments"),
        ("/review", "without / or arguments"),
        ("review now", "without / or arguments"),
        ("reload", "built-in command"),
        ("check", "primary command"),
        ("missing", "primary command"),
    ):
        with pytest.raises(ValueError, match=message):
            ext.register_composer_button(command=command, title="Review")
    for title in (" ", "x" * 41):
        with pytest.raises(ValueError, match="1 to 40 characters"):
            ext.register_composer_button(command="review", title=title)
    with pytest.raises(ValueError, match="Unsupported composer button icon: star"):
        ext.register_composer_button(
            command="review", title="Review", icon=cast(ComposerButtonIcon, "star")
        )

    ext.register_composer_button(command="review", title="é" * 40, icon="check")
    ext.register_composer_button(command="deploy", title="Deploy")
    with pytest.raises(ValueError, match="Duplicate composer button: review"):
        ext.register_composer_button(command="review", title="Review")

    init = await (await create_test_harness(ext)).initialize()
    assert init["composerButtons"] == [
        {"command": "review", "title": "é" * 40, "icon": "check"},
        {"command": "deploy", "title": "Deploy"},
    ]
