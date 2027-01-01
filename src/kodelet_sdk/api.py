from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import (
    Any,
    Literal,
    Never,
    NotRequired,
    Required,
    TypeAlias,
    TypedDict,
    TypeVar,
    cast,
    get_args,
    get_type_hints,
    overload,
)

from pydantic import BaseModel, TypeAdapter, ValidationError

from ._utils import (
    AttrDict,
    json_clone,
    maybe_await,
    merge_timeout_in_sec,
    normalize_command_name,
    optional_timeout,
    to_plain,
)
from .context import (
    CommandContext,
    EventContext,
    ShortcutContext,
    ToolContext,
    create_command_context,
    create_event_context,
    create_shortcut_context,
    create_tool_context,
)
from .execution import ExtensionProfileOptions
from .schemas import JSONSchema, RPCSchema, SchemaAdapter, SchemaLike, infer_schema_from_callable
from .workspace_rpc import RPCHandler, RPCRegistration

_MISSING = object()

CommandAction = Literal["pass", "respond", "runAgent"]
CommandKind = Literal["command", "recipe"]
ExtensionHostKind: TypeAlias = Literal["runner", "daemon"]
"""Where Kodelet runs an extension: beside a workspace, or once in the server."""
ComposerButtonIcon: TypeAlias = Literal[
    "check", "play", "sparkles", "search", "terminal", "wand",
]
EventName: TypeAlias = Literal[
    "session.start",
    "resources.discover",
    "user.message",
    "agent.init",
    "agent.start",
    "turn.start",
    "tool.call",
    "tool.update",
    "tool.result",
    "turn.end",
    "agent.end",
    "agent.finished",
    "session.end",
]
ToolHandler = Callable[[Any, ToolContext], Awaitable[Any] | Any]
CommandHandler = Callable[[Any, CommandContext], Awaitable[Any] | Any]
EventHandler = Callable[[Any, EventContext], Awaitable[Any] | Any]
InitializeHandler = Callable[..., Awaitable[Any] | Any]
Entrypoint = Callable[["Extension"], Awaitable[None] | None]
HandlerT = TypeVar("HandlerT", bound=Callable[..., Any])

_PANEL_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
_MAX_TOOL_CARD_BYTES = 64 * 1024
_BUILT_IN_COMMANDS = frozenset({"rename", "reload"})


class InitializeExtensionInfo(TypedDict, total=False):
    """Extension metadata sent by Kodelet during ``extension.initialize``.

    ``host`` is ``"daemon"`` in the Kodelet server and otherwise omitted.
    """

    id: Required[str]
    runnerId: str
    host: ExtensionHostKind
    config: Mapping[str, Any]
    cwd: str
    dataDir: str


class InitializeParams(TypedDict, total=False):
    """Parameters passed by Kodelet to ``extension.initialize``."""

    protocolVersion: str
    kodelet: Mapping[str, Any]
    extension: InitializeExtensionInfo
    capabilities: Mapping[str, Any]


class PanelCollection(TypedDict):
    """Project items that a panel template needs.

    ``schema`` describes one item, as a Pydantic model, a ``TypeAdapter``, or a
    JSON Schema mapping. A project that already has the collection keeps its own
    definition.
    """

    name: str
    description: str
    schema: type[BaseModel] | TypeAdapter[Any] | JSONSchema


class PanelSidebar(TypedDict):
    """Project items listed in the sidebar below a panel's project.

    ``label`` names the top-level field shown for each item. ``where`` keeps
    items whose top-level fields equal these values; ``None`` matches a missing
    field.
    """

    title: str
    collection: str
    label: str
    where: NotRequired[Mapping[str, Any]]


class ToolPresentation(TypedDict, total=False):
    """Host-facing presentation metadata stored at ``data["presentation"]``.

    ``summary`` is the complete compact label. ``body`` optionally provides
    expanded content, and ``format`` declares whether that content is plain text
    or Markdown. Hosts validate this advisory metadata as untrusted input and
    may truncate the body to their extension output limit.
    """

    summary: Required[str]
    body: str
    format: Literal["text", "markdown"]


class _ImageAttachment(TypedDict, total=False):
    """Common metadata for images ingested and persisted by the Kodelet host."""

    type: Required[Literal["image"]]
    filename: str
    mimeType: str
    alt: str


class _PathImageAttachment(_ImageAttachment):
    path: str
    data: NotRequired[Never]


class _InlineImageAttachment(_ImageAttachment):
    data: str
    path: NotRequired[Never]


ToolAttachment: TypeAlias = _PathImageAttachment | _InlineImageAttachment
"""Image with exactly one source: a runner-local path or strict base64 data (not a data URL)."""


class ToolExecutionResult(TypedDict, total=False):
    """Protocol-shaped result returned by extension tool handlers.

    Optional presentation metadata belongs at ``data["presentation"]``.
    ``structuredContent`` holds the canonical JSON result for programmatic
    callers, separate from presentation data, including explicit JSON nulls.
    Image attachments belong on final results, not progress updates.
    """

    content: Required[str]
    data: Mapping[str, Any]
    structuredContent: Any
    error: str
    attachments: list[ToolAttachment]


class CommandPassResult(TypedDict):
    """Command result that asks Kodelet to try the next matching route."""

    action: Literal["pass"]


class CommandRespondResult(TypedDict):
    """Command result that responds directly to the user."""

    action: Literal["respond"]
    response: str


class CommandRunAgentResult(TypedDict):
    """Command result that starts an agent run with a prompt."""

    action: Literal["runAgent"]
    prompt: str
    recipeName: NotRequired[str]
    display: NotRequired[str]


CommandResult: TypeAlias = CommandPassResult | CommandRespondResult | CommandRunAgentResult


class ShortcutSubmitResult(TypedDict):
    """Shortcut result that submits a conversation message."""

    action: Literal["submit"]
    message: str


ShortcutResult: TypeAlias = ShortcutSubmitResult
ShortcutHandler = Callable[
    [ShortcutContext],
    Awaitable[ShortcutResult | None] | ShortcutResult | None,
]
ShortcutHandlerT = TypeVar("ShortcutHandlerT", bound=ShortcutHandler)


class EventBlock(TypedDict):
    """Event result requesting that Kodelet block a mutable/blocking event."""

    reason: str


class SystemPromptPatch(TypedDict, total=False):
    """Patch for an ``agent.init`` system prompt."""

    append: str
    prepend: str
    replace: str


class ToolListPatch(TypedDict, total=False):
    """Patch for an ``agent.init`` tool allowlist."""

    disable: Sequence[str]
    enable: Sequence[str]


class FollowUp(TypedDict, total=False):
    """Model-visible notification returned by ``turn.end`` or ``agent.end``.

    Visibility defaults to ``visible``; ``hidden`` omits the notification from
    normal transcripts, not model history. Use a stable key per logical stream
    and increasing positive revisions to deduplicate per extension and conversation,
    including saved resumes. The host validates and attributes notifications.
    Repeated unkeyed follow-ups can continue indefinitely with ``max_turns=0``;
    checkpoint save failures stop continuation.
    """

    text: Required[str]
    visibility: Literal["hidden", "visible"]
    key: str
    revision: int


class EventResult(TypedDict, total=False):
    """Protocol-shaped result returned by extension event handlers."""

    input: Any
    output: Any
    block: EventBlock
    message: str
    followUpMessages: Sequence[str]
    followUps: Sequence[FollowUp]
    systemPrompt: SystemPromptPatch
    tools: ToolListPatch
    resources: Any


class ToolCallDetails(AttrDict):
    """Tool call details available on tool lifecycle events."""

    name: str
    callId: str
    input: Any


class ToolResultDetails(ToolCallDetails):
    """Tool result details available on ``tool.update`` and ``tool.result`` events."""

    output: Any


class ExtensionEvent(AttrDict):
    """Base event object passed to event handlers."""

    id: str
    event: str


class EmptyEvent(ExtensionEvent):
    """Base type for lifecycle events with no additional payload fields."""


class SessionStartEvent(EmptyEvent):
    """Event payload passed to ``session.start`` handlers."""

    event: Literal["session.start"]


class ResourcesDiscoverEvent(EmptyEvent):
    """Event payload passed to ``resources.discover`` handlers."""

    event: Literal["resources.discover"]


class AgentStartEvent(EmptyEvent):
    """Event payload passed to ``agent.start`` handlers."""

    event: Literal["agent.start"]


class SessionEndEvent(EmptyEvent):
    """Event payload passed to ``session.end`` handlers."""

    event: Literal["session.end"]


class ToolCallEvent(ExtensionEvent):
    """Event payload passed to ``tool.call`` handlers."""

    event: Literal["tool.call"]
    tool: ToolCallDetails


class ToolUpdateEvent(ExtensionEvent):
    """Event payload passed to ``tool.update`` handlers."""

    event: Literal["tool.update"]
    tool: ToolResultDetails


class ToolResultEvent(ExtensionEvent):
    """Event payload passed to ``tool.result`` handlers."""

    event: Literal["tool.result"]
    tool: ToolResultDetails


class UserMessageEvent(ExtensionEvent):
    """Event payload passed to ``user.message`` handlers."""

    event: Literal["user.message"]
    message: str


class AgentInitEvent(ExtensionEvent):
    """Event payload passed to ``agent.init`` handlers.

    ``allowedTools`` contains the current tool allowlist, including patches from
    earlier host-dispatched init handlers. An empty list means no tools are allowed.
    Older hosts may omit it; use ``event.get("allowedTools")`` for compatibility.
    """

    event: Literal["agent.init"]
    systemPrompt: str | None
    allowedTools: list[str] | None


class TurnStartEvent(ExtensionEvent):
    """Event payload passed to ``turn.start`` handlers."""

    event: Literal["turn.start"]
    turnNumber: int | None


class TurnEndEvent(ExtensionEvent):
    """Completed iteration and its tool results, even without assistant text.

    Handlers may return follow-ups to continue the run.
    """

    event: Literal["turn.end"]
    response: str
    turnNumber: int | None


class AgentEndEvent(ExtensionEvent):
    """Continuation hook, not a termination notification."""

    event: Literal["agent.end"]
    messages: Sequence[Any] | None


class AgentFinishedEvent(ExtensionEvent):
    """Observational terminal event for a started run's handled exit.

    Handler results cannot resume or change the run. ``reason`` and ``error``
    are optional payload fields; use ``event.get(...)`` when reading them.
    """

    event: Literal["agent.finished"]
    status: Literal["succeeded", "failed", "canceled"]
    reason: Literal["completed", "error", "canceled", "deadline_exceeded", "turn_limit"] | None
    error: str | None


@dataclass(frozen=True)
class ToolRegistration:
    name: str
    description: str
    input_schema: SchemaAdapter
    timeout_in_sec: float | None
    handler: ToolHandler
    output_schema: JSONSchema | None = None
    group: str | None = None
    short: str | None = None


@dataclass(frozen=True)
class CommandRegistration:
    name: str
    aliases: tuple[str, ...]
    description: str
    input_schema: SchemaAdapter | None
    kind: CommandKind | None
    timeout_in_sec: float | None
    handler: CommandHandler


@dataclass(frozen=True)
class ShortcutRegistration:
    key: str
    description: str | None
    handler: ShortcutHandler


@dataclass(frozen=True)
class EventHandlerRegistration:
    event: str
    priority: int
    timeout_in_sec: float | None
    order: int
    handler: EventHandler


@dataclass(slots=True)
class _InitState:
    done: bool = False
    error: BaseException | None = None
    task: asyncio.Task[None] | None = None


class Extension:
    """Register and run a Kodelet extension.

    An ``Extension`` owns tool, command, shortcut, and event-handler registrations and
    exposes the JSON-RPC methods that the Kodelet host calls over stdio. Most
    extensions create one instance, decorate async functions with :meth:`tool`,
    :meth:`command`, :meth:`shortcut`, and :meth:`on`, then call :meth:`run` or
    :meth:`run_sync`.

    Args:
        name: Optional display name returned during ``extension.initialize``.
            If omitted, Kodelet's configured extension id is used.
        version: Optional extension version returned during initialization.
        host: Where Kodelet runs the extension. The default, ``"runner"``, is
            beside a workspace. ``"daemon"`` runs an installed extension once in
            the Kodelet server, for every conversation; it can register only
            tools and their cards, and a conversation's files may be on another
            machine. Requires Kodelet 0.10.0 or later.
    """

    def __init__(
        self,
        *,
        name: str | None = None,
        version: str | None = None,
        host: ExtensionHostKind | None = None,
    ) -> None:
        self._metadata: dict[str, str] = {}
        self.set_metadata(name=name, version=version, host=host)
        self._panel_templates: dict[str, dict[str, Any]] = {}
        self._tool_cards: dict[str, dict[str, Any]] = {}
        self._composer_buttons: dict[str, dict[str, Any]] = {}
        self._profiles: dict[str, dict[str, Any]] = {}
        self._rpc_methods: dict[str, RPCRegistration] = {}
        self._tools: dict[str, ToolRegistration] = {}
        self._commands_by_name: dict[str, CommandRegistration] = {}
        self._command_registrations: list[CommandRegistration] = []
        self._shortcuts: dict[str, ShortcutRegistration] = {}
        self._handlers: list[EventHandlerRegistration] = []
        self._order = 0
        self._init_params: Mapping[str, Any] | None = None
        self._initialize_handlers: list[InitializeHandler] = []
        self._init_state = _InitState()

    @overload
    def on_initialize(self, handler: HandlerT, /) -> HandlerT: ...

    @overload
    def on_initialize(self) -> Callable[[HandlerT], HandlerT]: ...

    def on_initialize(
        self,
        handler: HandlerT | object = _MISSING,
        /,
    ) -> HandlerT | Callable[[HandlerT], HandlerT]:
        """Run a handler once on first initialization before declarations are returned.

        Handlers run in registration order and receive the initialize params
        mapping (including ``params["extension"]["config"]``), so they can
        register tools, profiles, commands, shortcuts, or event handlers from
        configuration. Raising an exception fails every initialization.

        Supports direct registration (``ext.on_initialize(fn)``) and
        decorator usage (``@ext.on_initialize`` or ``@ext.on_initialize()``).
        """

        def decorator(func: HandlerT) -> HandlerT:
            if not callable(func):
                raise TypeError("on_initialize requires a callable")
            self._initialize_handlers.append(func)
            return func

        if handler is not _MISSING:
            return decorator(cast(HandlerT, handler))
        return decorator

    def set_metadata(
        self,
        metadata: Mapping[str, str | None] | None = None,
        **kwargs: str | None,
    ) -> None:
        """Set metadata advertised to Kodelet during initialization.

        Call it from an :meth:`on_initialize` handler to choose ``host`` from
        configuration; see :func:`configured_host`.

        Args:
            metadata: Mapping of metadata keys: ``name``, ``version``, and
                ``host`` (``"runner"`` or ``"daemon"``).
            **kwargs: Additional metadata values. Keyword arguments override
                values from ``metadata``. ``None`` values are ignored.

        Raises:
            ValueError: If ``host`` is neither ``"runner"`` nor ``"daemon"``.
        """

        values = {
            key: value
            for key, value in {**dict(metadata or {}), **kwargs}.items()
            if value is not None
        }
        if "host" in values and values["host"] not in get_args(ExtensionHostKind):
            raise ValueError('Extension host must be "runner" or "daemon"')
        self._metadata.update(values)

    def register_profile(
        self,
        name: str,
        *,
        provider: Literal["openai", "anthropic", "google"],
        model: str,
        hidden: bool = False,
        **options: Any,
    ) -> str:
        """Declare a model profile and return its name unchanged.

        Names are 1–128-character ASCII slugs; default is reserved (case-insensitive).
        Requires host acceptance before ACP selection.
        Options are native profile JSON (snake_case), validated by the daemon.
        Profiles use built-in defaults, not the daemon's model/provider settings.
        """
        if not isinstance(name, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name,
        ):
            raise ValueError(
                "Extension profile names must be ASCII slugs "
                "matching [A-Za-z0-9][A-Za-z0-9._-]* (1–128 characters)"
            )
        if name.lower() == "default":
            raise ValueError('Extension profile name "default" is reserved')
        if name in self._profiles:
            raise ValueError(f"Duplicate extension profile registration: {name}")
        if not isinstance(hidden, bool):
            raise ValueError("Extension profile hidden must be a boolean")
        validated = ExtensionProfileOptions.model_validate({
            "provider": provider,
            "model": model,
            **options,
        })
        self._profiles[name] = {
            "name": name,
            "options": validated.to_wire(),
            "hidden": hidden,
        }
        return name

    def register_panel_template(
        self,
        *,
        name: str,
        title: str,
        html: str,
        description: str | None = None,
        icon: str | None = None,
        sites: Sequence[str] | None = None,
        collections: Sequence[PanelCollection] | None = None,
        sidebar: PanelSidebar | None = None,
    ) -> None:
        """Offer a panel, a web page over a project's data, for projects to copy.

        Users add it in the Web UI, or an agent does when asked. The project
        keeps its own copy, so later changes here do not affect it. Requires
        Kodelet 0.10.0 or later.

        Args:
            name: Up to 63 lowercase letters, numbers, and dashes.
            title: Title shown to users.
            html: The complete page, which uses the global ``kodelet`` object to
                read and change items.
            description: What the panel is for, shown to users and agents.
            icon: Web UI icon: ``board``, ``calendar``, ``chart``, ``checklist``,
                ``code``, ``database``, ``diagram``, ``document``, ``flask``,
                ``image``, ``list``, ``map``, ``note``, ``panel``, ``table``, or
                ``timeline``.
            sites: HTTPS hosts the page loads from, such as
                ``cdn.jsdelivr.net``. A user must approve each one.
            collections: Collections to create in projects that lack them.
            sidebar: Items to list in the sidebar below the project.

        Raises:
            ValueError: If the template is invalid or its name is already
                registered.
        """

        if not _PANEL_NAME.fullmatch(name):
            raise ValueError(
                "Panel template names must have up to 63 lowercase letters, numbers and dashes"
            )
        if name in self._panel_templates:
            raise ValueError(f"Duplicate panel template: {name}")
        if not title.strip() or not html.strip():
            raise ValueError(f"Panel template {name} needs a title and html")
        template: dict[str, Any] = {"name": name, "title": title}
        if description is not None:
            template["description"] = description
        if icon is not None:
            template["icon"] = icon
        if sites:
            if isinstance(sites, str):
                raise ValueError(f"Panel template {name} sites must be a list of hosts")
            template["sites"] = list(sites)
        template["html"] = html
        if collections:
            template["collections"] = [
                _panel_collection_to_json(name, collection) for collection in collections
            ]
        if sidebar is not None:
            template["sidebar"] = _panel_sidebar_to_json(name, sidebar)
        self._panel_templates[name] = _json_snapshot(template, f"Panel template {name}")

    def register_rpc(
        self,
        *,
        name: str,
        version: int,
        input_schema: RPCSchema,
        output_schema: RPCSchema,
        execute: RPCHandler,
    ) -> None:
        """Register a web plugin method on an installed runner extension, never a tool.

        Args:
            name: Exact method name in the plugin's ``runnerRpc.methods`` binding.
            version: Positive integer contract version, not the package version.
            input_schema: Pydantic model or TypeAdapter for the incoming JSON value.
            output_schema: Pydantic model or TypeAdapter for the returned value.
            execute: Sync or async callable receiving validated input and an
                :class:`RPCContext`. Return one JSON value, not a tool result.
        """

        if self._init_state.done:
            raise ValueError("Cannot register RPC methods after initialization")
        if name in self._rpc_methods:
            raise ValueError(f"Duplicate RPC registration: {name}")
        self._rpc_methods[name] = RPCRegistration(
            name, version, input_schema, output_schema, execute
        )

    def rpc(
        self,
        name: str,
        *,
        version: int,
        input_schema: RPCSchema | None = None,
        output_schema: RPCSchema | None = None,
    ) -> Callable[[HandlerT], HandlerT]:
        """Decorate a runner method; see :meth:`register_rpc` for arguments.

        Omitted schemas are inferred from the first parameter and return
        annotations. Both directions are validated. Requires Kodelet 0.11+.
        """

        def decorator(func: HandlerT) -> HandlerT:
            inputs, outputs = input_schema, output_schema
            if inputs is None or outputs is None:
                hints = get_type_hints(func, include_extras=True)
                first = next(iter(inspect.signature(func).parameters), None)
                if inputs is None and first is not None and first in hints:
                    inputs = TypeAdapter(hints[first])
                if outputs is None and "return" in hints:
                    outputs = TypeAdapter(hints["return"])
            if inputs is None or outputs is None:
                raise ValueError("RPC methods require both input and output schemas")
            self.register_rpc(
                name=name, version=version, input_schema=inputs, output_schema=outputs, execute=func
            )
            return func

        return decorator

    def register_tool(
        self,
        *,
        name: str,
        description: str,
        input_schema: SchemaLike = None,
        execute: ToolHandler,
        timeout_in_sec: float | None = None,
        output_schema: JSONSchema | None = None,
        group: str | None = None,
        short: str | None = None,
    ) -> None:
        """Register a tool callable explicitly.

        Args:
            name: Tool name exposed to the LLM and Kodelet host.
            description: Human-readable tool description.
            input_schema: Pydantic model/type adapter or JSON Schema mapping
                used for initialization metadata. Pydantic schemas are also
                used to validate inputs before ``execute`` is called.
            execute: Callable invoked as ``execute(input, ctx)``. It may be
                sync or async and may return a string or a tool-result mapping.
            timeout_in_sec: Optional per-tool timeout hint. ``0`` asks the host
                to run without a timeout.
            output_schema: Optional raw JSON Schema describing ``structuredContent``,
                not presentation data. Snapshotted at registration; no local
                output validation is performed.
            group: Catalog group. If omitted, the host uses the owning extension.
            short: One-line summary for compact code-mode listings. If omitted,
                the host uses the first sentence of ``description``.

        Raises:
            ValueError: If another tool with the same name is already
                registered.
        """

        if name in self._tools:
            raise ValueError(f"Duplicate extension tool registration: {name}")
        self._tools[name] = ToolRegistration(
            name=name,
            description=description,
            input_schema=SchemaAdapter(input_schema),
            timeout_in_sec=timeout_in_sec,
            handler=execute,
            output_schema=deepcopy(dict(output_schema)) if output_schema is not None else None,
            group=group,
            short=short,
        )

    def tool(
        self,
        name: str | None = None,
        *,
        description: str | None = None,
        input_schema: SchemaLike = None,
        timeout_in_sec: float | None = None,
        output_schema: JSONSchema | None = None,
        group: str | None = None,
        short: str | None = None,
    ) -> Callable[[HandlerT], HandlerT]:
        """Decorate a function as a Kodelet tool.

        Args:
            name: Optional public tool name. Defaults to the function name.
            description: Optional description. Defaults to the function
                docstring, then the tool name.
            input_schema: Pydantic model/type adapter or JSON Schema mapping.
                If omitted and the first parameter is annotated with a Pydantic
                ``BaseModel`` subclass, that annotation is used automatically.
            timeout_in_sec: Optional per-tool timeout hint. Use ``0`` for no
                timeout.
            output_schema: Optional raw JSON Schema describing ``structuredContent``.
                Snapshotted at registration; not used for local validation.
            group: Catalog group; defaults to the owning extension on the host.
            short: One-line code-mode summary; defaults to the first sentence
                of ``description`` on the host.

        Returns:
            A decorator that returns the original function unchanged.
        """

        def decorator(func: HandlerT) -> HandlerT:
            tool_name = name or _callable_name(func)
            tool_description = description or inspect.getdoc(func) or tool_name
            schema = input_schema if input_schema is not None else infer_schema_from_callable(func)
            self.register_tool(
                name=tool_name,
                description=tool_description,
                input_schema=schema,
                execute=func,
                timeout_in_sec=timeout_in_sec,
                output_schema=output_schema,
                group=group,
                short=short,
            )
            return func

        return decorator

    def register_tool_card(self, *, tool: str, html: str) -> None:
        """Show results of a registered tool as an HTML card in the Web UI.

        Each result is saved with its own copy of the card. In the card's
        sandbox, ``window.kodelet.result`` has ``tool``, ``success``, and
        optional ``output``, ``error``, and ``data``: the ``content``,
        ``error``, and ``data`` that the tool returned. Requires Kodelet 0.10.0
        or later.

        Args:
            tool: Name of a tool already registered by this extension.
            html: Self-contained HTML, at most 64 KiB in UTF-8.

        Raises:
            ValueError: If the card is invalid, the tool is unknown, or it
                already has a card.
        """

        if not html.strip() or len(html.encode("utf-8")) > _MAX_TOOL_CARD_BYTES:
            raise ValueError("Tool card HTML must be nonempty and at most 64 KiB")
        if tool not in self._tools:
            raise ValueError(f"Tool card requires a tool registered by this extension: {tool}")
        if tool in self._tool_cards:
            raise ValueError(f"Duplicate tool card: {tool}")
        self._tool_cards[tool] = {"tool": tool, "html": html}

    def register_command(
        self,
        *,
        name: str,
        description: str,
        execute: CommandHandler,
        input_schema: SchemaLike = None,
        aliases: Sequence[str] | None = None,
        kind: CommandKind | None = None,
        timeout_in_sec: float | None = None,
    ) -> None:
        """Register a slash command or recipe command explicitly.

        Args:
            name: Primary command name. Leading slashes are accepted and
                normalized away for dispatch.
            description: Human-readable command description.
            execute: Callable invoked as ``execute(input, ctx)``. It may be
                sync or async and should return a command-result mapping, or
                ``None`` to pass to the next command route.
            input_schema: Optional Pydantic model/type adapter or JSON Schema
                mapping. Pydantic validation failures return ``{"action":
                "pass"}`` so other command routes can match.
            aliases: Optional alternate command names. Aliases may include a
                leading slash.
            kind: Optional Kodelet command kind, ``"command"`` or
                ``"recipe"``.
            timeout_in_sec: Optional per-command timeout hint. Use ``0`` for no
                timeout.

        Raises:
            ValueError: If the primary name or any alias conflicts with an
                existing registration.
        """

        primary_name = normalize_command_name(name)
        alias_names = tuple(
            candidate
            for alias in aliases or ()
            if (candidate := normalize_command_name(alias)) and candidate != primary_name
        )
        names = (primary_name, *alias_names)
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate extension command registration: {name}")
        for command_name in names:
            if command_name in self._commands_by_name:
                raise ValueError(f"Duplicate extension command registration: {command_name}")
        registration = CommandRegistration(
            name=primary_name,
            aliases=tuple(aliases or ()),
            description=description,
            input_schema=SchemaAdapter(input_schema) if input_schema is not None else None,
            kind=kind,
            timeout_in_sec=timeout_in_sec,
            handler=execute,
        )
        self._command_registrations.append(registration)
        for command_name in names:
            self._commands_by_name[command_name] = registration

    def command(
        self,
        name: str | None = None,
        *,
        description: str | None = None,
        input_schema: SchemaLike = None,
        aliases: Sequence[str] | None = None,
        kind: CommandKind | None = None,
        timeout_in_sec: float | None = None,
    ) -> Callable[[HandlerT], HandlerT]:
        """Decorate a function as a Kodelet command.

        Args:
            name: Optional public command name. Defaults to the function name.
            description: Optional description. Defaults to the function
                docstring, then the command name.
            input_schema: Optional Pydantic model/type adapter or JSON Schema
                mapping. If omitted and the first parameter is a Pydantic model
                annotation, that model is used automatically.
            aliases: Optional alternate command names.
            kind: Optional command kind, ``"command"`` or ``"recipe"``.
            timeout_in_sec: Optional per-command timeout hint. Use ``0`` for no
                timeout.

        Returns:
            A decorator that returns the original function unchanged.
        """

        def decorator(func: HandlerT) -> HandlerT:
            command_name = name or _callable_name(func)
            command_description = description or inspect.getdoc(func) or command_name
            schema = input_schema if input_schema is not None else infer_schema_from_callable(func)
            self.register_command(
                name=command_name,
                description=command_description,
                input_schema=schema,
                aliases=aliases,
                kind=kind,
                timeout_in_sec=timeout_in_sec,
                execute=func,
            )
            return func

        return decorator

    def register_composer_button(
        self,
        *,
        command: str,
        title: str,
        icon: ComposerButtonIcon | None = None,
    ) -> None:
        """Add a button to the Web UI composer that runs a registered command.

        The button sends the command without arguments and keeps the user's
        draft. Requires Kodelet 0.10.0 or later.

        Args:
            command: Primary name of a command already registered by this
                extension, without the leading slash.
            title: Label of 1-40 characters.
            icon: Optional icon shown beside the label.

        Raises:
            ValueError: If the button is invalid, the command is unknown, an
                alias, or built in, or it already has a button.
        """

        if not command or "/" in command or any(char.isspace() for char in command):
            raise ValueError("Composer button needs a command name without / or arguments")
        if command in _BUILT_IN_COMMANDS:
            raise ValueError(f"Composer button cannot target a built-in command: {command}")
        _require_display_text(title, 40, "Composer button title")
        if icon is not None and icon not in get_args(ComposerButtonIcon):
            raise ValueError(f"Unsupported composer button icon: {icon}")
        registration = self._commands_by_name.get(command)
        if registration is None or registration.name != command:
            raise ValueError(
                "Composer button requires a primary command registered by this extension: "
                f"{command}"
            )
        if command in self._composer_buttons:
            raise ValueError(f"Duplicate composer button: {command}")
        self._composer_buttons[command] = {
            "command": command,
            "title": title,
            **({"icon": icon} if icon is not None else {}),
        }

    def register_shortcut(
        self,
        shortcut: str,
        *,
        handler: ShortcutHandler,
        description: str | None = None,
    ) -> None:
        """Register a native TUI keyboard shortcut explicitly.

        Args:
            shortcut: Case-insensitive single key chord supported by Kodelet's
                native TUI, such as ``"ctrl+r"`` or ``"f5"``.
            handler: Callable invoked as ``handler(ctx)``. It may be sync or
                async and may return a shortcut result.
            description: Optional human-readable label shown in shortcut help.

        Raises:
            ValueError: If the shortcut is unsupported or conflicts with an
                existing registration in this extension.
        """

        key = _normalize_shortcut_key(shortcut)
        if key in self._shortcuts:
            raise ValueError(f"Duplicate extension shortcut registration: {key}")
        self._shortcuts[key] = ShortcutRegistration(
            key=key,
            description=description,
            handler=handler,
        )

    def shortcut(
        self,
        shortcut: str,
        *,
        description: str | None = None,
    ) -> Callable[[ShortcutHandlerT], ShortcutHandlerT]:
        """Decorate a function as a native TUI keyboard shortcut handler.

        Args:
            shortcut: Case-insensitive single key chord supported by Kodelet's
                native TUI.
            description: Optional human-readable label shown in shortcut help.

        Returns:
            A decorator that returns the original function unchanged.
        """

        def decorator(func: ShortcutHandlerT) -> ShortcutHandlerT:
            self.register_shortcut(
                shortcut,
                description=description,
                handler=func,
            )
            return func

        return decorator

    @overload
    def on(self, event: str, handler: HandlerT, /) -> HandlerT: ...

    @overload
    def on(
        self,
        event: str,
        /,
        *,
        priority: int = 0,
        timeout_in_sec: float | None = None,
    ) -> Callable[[HandlerT], HandlerT]: ...

    def on(
        self,
        event: str,
        handler: HandlerT | object = _MISSING,
        /,
        *,
        priority: int = 0,
        timeout_in_sec: float | None = None,
    ) -> HandlerT | Callable[[HandlerT], HandlerT]:
        """Register an event handler.

        Can be used either as ``@ext.on("session.start")`` or as
        ``ext.on("session.start", handler)``. Handlers receive ``(event, ctx)``;
        ``event`` is a dict-like object that also supports attribute access.

        Args:
            event: Dot-separated Kodelet event name, for example
                ``"session.start"``, ``"tool.call"``, or ``"tool.update"``.
            handler: Optional handler callable. If omitted, this method returns
                a decorator.
            priority: Higher-priority handlers run before lower-priority
                handlers for the same event. Ties preserve registration order.
            timeout_in_sec: Optional per-event timeout hint. Use ``0`` for no
                timeout.

        Returns:
            The registered handler when ``handler`` is supplied, otherwise a
            decorator.
        """

        def decorator(func: HandlerT) -> HandlerT:
            self._handlers.append(
                EventHandlerRegistration(
                    event=event,
                    priority=priority,
                    timeout_in_sec=timeout_in_sec,
                    order=self._order,
                    handler=func,
                )
            )
            self._order += 1
            return func

        if handler is not _MISSING:
            return decorator(cast(HandlerT, handler))
        return decorator

    async def initialize(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Handle Kodelet's ``extension.initialize`` JSON-RPC request.

        Runs registered :meth:`on_initialize` handlers once on the first
        call before declaring registrations. Later calls reuse the first
        initialization outcome, including its failure.

        Args:
            params: Raw initialization parameters from the Kodelet host.

        Returns:
            JSON-serializable extension metadata, tool registrations, command
            registrations, shortcut registrations, and event subscriptions.
        """

        capabilities = _mapping_or_empty(params.get("capabilities"))
        # Ordinary agent and inline hosts cannot negotiate a runner RPC connection.
        if "workspaceRpc" in capabilities:
            capabilities = dict(capabilities)
            del capabilities["workspaceRpc"]
            params = {**params, "capabilities": capabilities}
        metadata = await self._initialize_metadata(params)
        profiles_capability = _mapping_or_empty(capabilities.get("profiles"))
        if self._profiles and profiles_capability.get("remote") is not True:
            raise RuntimeError(
                "Remote extension profiles are not supported by this host; update the Kodelet "
                "daemon and runner (capabilities.profiles.remote is required)"
            )
        self._init_params = deepcopy(dict(params))
        result: dict[str, Any] = {
            **metadata,
            "tools": [self._tool_to_json(registration) for registration in self._tools.values()],
            "commands": [
                self._command_to_json(registration) for registration in self._command_registrations
            ],
            "shortcuts": [
                self._shortcut_to_json(registration) for registration in self._shortcuts.values()
            ],
            "subscriptions": self._subscriptions(),
        }
        for key, registrations in (
            ("profiles", self._profiles),
            ("panelTemplates", self._panel_templates),
            ("toolCards", self._tool_cards),
            ("composerButtons", self._composer_buttons),
        ):
            if registrations:
                result[key] = deepcopy(list(registrations.values()))
        return result

    async def _initialize_metadata(self, params: Mapping[str, Any]) -> dict[str, Any]:
        await self._ensure_initialize_handlers_ran(params)
        extension = _mapping_or_empty(params.get("extension"))
        result = {"name": self._metadata.get("name") or extension.get("id") or "extension"}
        for key in ("version", "host"):
            if value := self._metadata.get(key):
                result[key] = value
        return result

    async def _ensure_initialize_handlers_ran(self, params: Mapping[str, Any]) -> None:
        state = self._init_state
        if state.done:
            if state.error is not None:
                raise state.error
            return
        if state.task is None:
            snapshot = deepcopy(dict(params))
            state.task = asyncio.create_task(self._run_initialize_handlers(snapshot))
            state.task.add_done_callback(
                lambda task: None if task.cancelled() else task.exception()
            )
        await state.task

    async def _run_initialize_handlers(self, params: dict[str, Any]) -> None:
        state = self._init_state
        try:
            for handler in list(self._initialize_handlers):
                await _call_with_initialize_params(handler, params)
        except BaseException as exc:
            state.error = exc
            state.done = True
            raise
        else:
            state.done = True
        finally:
            state.task = None

    async def execute_tool(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Handle Kodelet's ``extension.tool.execute`` JSON-RPC request.

        Args:
            params: Raw tool execution parameters containing ``name``,
                ``input``, and optional call ``context``.

        Returns:
            A JSON-serializable tool result. String handler results are wrapped
            as ``{"content": result}``.
        """

        name = str(params.get("name", ""))
        tool = self._tools.get(name)
        if tool is None:
            raise ValueError(f"Unknown extension tool: {name}")
        input_value = tool.input_schema.validate(params.get("input"))
        context = _mapping_or_empty(params.get("context"))
        result = await _call_with_input_and_context(
            tool.handler,
            input_value,
            create_tool_context(self._init_params, context),
        )
        if isinstance(result, str):
            return {"content": result}
        if isinstance(result, BaseModel):
            result = result.model_dump(mode="json")
        plain_result = to_plain(result)
        if isinstance(result, Mapping) and "structuredContent" in result:
            # Preserve canonical JSON nulls without changing optional presentation fields.
            plain_result["structuredContent"] = to_plain(
                result["structuredContent"], exclude_none=False,
            )
        return plain_result

    async def execute_command(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Handle Kodelet's ``extension.command.execute`` JSON-RPC request.

        Args:
            params: Raw command parameters containing ``name``, optional
                ``input``, optional call ``context``, and ``invocation`` data.

        Returns:
            A command-result mapping. Missing handler results or validation
            failures return ``{"action": "pass"}``.
        """

        name = normalize_command_name(str(params.get("name", "")))
        command = self._commands_by_name.get(name)
        if command is None:
            raise ValueError(f"Unknown extension command: {name}")
        input_value: Any = params.get("input") or {}
        if command.input_schema is not None:
            try:
                input_value = command.input_schema.validate(input_value)
            except ValidationError:
                return {"action": "pass"}
        context = _mapping_or_empty(params.get("context"))
        invocation = _mapping_or_empty(params.get("invocation"))
        result = await _call_with_input_and_context(
            command.handler,
            input_value,
            create_command_context(self._init_params, context, invocation),
        )
        return {"action": "pass"} if result is None else to_plain(result)

    async def execute_shortcut(self, params: Mapping[str, Any]) -> ShortcutResult | None:
        """Handle Kodelet's ``extension.shortcut.execute`` JSON-RPC request.

        Args:
            params: Raw shortcut parameters containing ``key`` and optional
                call ``context``.

        Returns:
            An optional host action returned by the shortcut handler.

        Raises:
            ValueError: If no shortcut is registered for the normalized key.
            RuntimeError: If the handler returns a submit result unsupported
                by the host.
        """

        key = _normalize_shortcut_key(str(params.get("key", "")))
        shortcut = self._shortcuts.get(key)
        if shortcut is None:
            raise ValueError(f"Unknown extension shortcut: {key}")
        context = _mapping_or_empty(params.get("context"))
        result = await maybe_await(
            shortcut.handler(create_shortcut_context(self._init_params, context))
        )
        if result is None:
            return None
        if not _shortcut_submit_supported(self._init_params):
            raise RuntimeError("Shortcut submit results are not supported by this host")
        return cast(ShortcutResult, to_plain(result))

    async def handle_event(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Handle Kodelet's ``extension.event.handle`` JSON-RPC request.

        Args:
            params: Raw event parameters containing ``id``, ``event``, optional
                ``payload``, and optional call ``context``.

        Returns:
            Aggregated event mutations from all matching handlers. Input/output
            mutations are visible to later handlers for the same event; a
            ``block`` result stops further handler execution.
            Replacing ``tool.result`` or ``tool.update`` output clears its
            top-level machine ``data`` before later handlers, preventing stale
            data from bypassing display redaction. Observers leave it intact.
        """

        event_name = str(params.get("event", ""))
        tool_output_event = event_name in ("tool.result", "tool.update")
        handlers = sorted(
            (handler for handler in self._handlers if handler.event == event_name),
            key=lambda handler: (-handler.priority, handler.order),
        )
        payload = json_clone(params.get("payload") or {}, exclude_none=not tool_output_event)
        if not isinstance(payload, dict):
            payload = {}
        payload["id"] = params.get("id")
        payload["event"] = event_name
        event = _to_attr_dict(payload)
        ctx = create_event_context(self._init_params, _mapping_or_empty(params.get("context")))
        aggregate: dict[str, Any] = {}

        for entry in handlers:
            raw_result = await maybe_await(entry.handler(event, ctx))
            if raw_result is None:
                continue
            result = to_plain(raw_result, exclude_none=not tool_output_event)
            if not isinstance(result, Mapping):
                continue
            if "input" in result and result["input"] is not None:
                aggregate["input"] = result["input"]
                _set_nested_tool_field(event, "input", result["input"])
            if "output" in result and result["output"] is not None:
                output = result["output"]
                if tool_output_event and isinstance(output, Mapping):
                    # A display-only redactor must not leave an unredacted machine copy.
                    output = dict(output)
                    output.pop("data", None)
                aggregate["output"] = output
                _set_nested_tool_field(event, "output", output)
            if "message" in result and result["message"] is not None:
                aggregate["message"] = result["message"]
            if "systemPrompt" in result and result["systemPrompt"] is not None:
                aggregate["systemPrompt"] = result["systemPrompt"]
            if "tools" in result and result["tools"] is not None:
                aggregate["tools"] = _merge_tool_patch(aggregate.get("tools"), result["tools"])
            if "followUpMessages" in result and result["followUpMessages"] is not None:
                aggregate["followUpMessages"] = [
                    *aggregate.get("followUpMessages", []),
                    *list(result["followUpMessages"]),
                ]
            if "followUps" in result and result["followUps"] is not None:
                aggregate["followUps"] = [
                    *aggregate.get("followUps", []),
                    *list(result["followUps"]),
                ]
            if "resources" in result and result["resources"] is not None:
                aggregate["resources"] = result["resources"]
            if result.get("block"):
                aggregate["block"] = result["block"]
                return aggregate

        return aggregate

    async def run(self) -> None:
        """Run this extension as an asyncio JSON-RPC stdio server."""

        from .runtime import run_extension

        await run_extension(self)

    def run_sync(self) -> None:
        """Run this extension from synchronous ``if __name__ == '__main__'`` code."""

        import asyncio

        asyncio.run(self.run())

    def _tool_to_json(self, registration: ToolRegistration) -> dict[str, Any]:
        result: dict[str, Any] = {
            "name": registration.name,
            "description": registration.description,
            "inputSchema": registration.input_schema.json_schema(),
            **optional_timeout(registration.timeout_in_sec),
        }
        if registration.output_schema is not None:
            result["outputSchema"] = deepcopy(registration.output_schema)
        if registration.group is not None:
            result["group"] = registration.group
        if registration.short is not None:
            result["short"] = registration.short
        return result

    def _command_to_json(self, registration: CommandRegistration) -> dict[str, Any]:
        result: dict[str, Any] = {
            "name": registration.name,
            "description": registration.description,
            **optional_timeout(registration.timeout_in_sec),
        }
        if registration.aliases:
            result["aliases"] = list(registration.aliases)
        if registration.input_schema is not None:
            result["inputSchema"] = registration.input_schema.json_schema()
        if registration.kind is not None:
            result["kind"] = registration.kind
        return result

    def _shortcut_to_json(self, registration: ShortcutRegistration) -> dict[str, Any]:
        result = {"key": registration.key}
        if registration.description is not None:
            result["description"] = registration.description
        return result

    def _subscriptions(self) -> list[dict[str, Any]]:
        by_event: dict[str, dict[str, float | int | None]] = {}
        for handler in self._handlers:
            previous = by_event.get(handler.event)
            if previous is None:
                by_event[handler.event] = {
                    "priority": handler.priority,
                    "timeoutInSec": handler.timeout_in_sec,
                }
                continue
            previous_priority = int(previous.get("priority") or 0)
            previous_timeout = previous.get("timeoutInSec")
            by_event[handler.event] = {
                "priority": max(previous_priority, handler.priority),
                "timeoutInSec": merge_timeout_in_sec(
                    previous_timeout if isinstance(previous_timeout, int | float) else None,
                    handler.timeout_in_sec,
                ),
            }
        return [
            {
                "event": event,
                "priority": int(options.get("priority") or 0),
                **optional_timeout(
                    value
                    if isinstance((value := options.get("timeoutInSec")), int | float)
                    else None
                ),
            }
            for event, options in by_event.items()
        ]


def configured_host(
    config: Mapping[str, Any] | None,
    fallback: ExtensionHostKind,
) -> ExtensionHostKind:
    """Read the user's choice of host from an extension's ``host`` setting.

    For extensions that work both beside a workspace and in the server. Declare
    the result from an :meth:`Extension.on_initialize` handler::

        @ext.on_initialize
        def choose_host(params):
            config = params["extension"].get("config")
            ext.set_metadata(host=configured_host(config, "daemon"))

    Args:
        config: The extension's configuration.
        fallback: Host to use when the setting is absent.

    Raises:
        ValueError: If the setting is neither ``"runner"`` nor ``"daemon"``.
    """

    value = (config or {}).get("host")
    if value is None:
        return fallback
    if value not in get_args(ExtensionHostKind):
        raise ValueError("config.host must be daemon or runner")
    return value


def define_extension(entrypoint: Entrypoint) -> Entrypoint:
    """Return an extension entrypoint unchanged.

    This mirrors the TypeScript SDK helper and is useful for readability in
    tests and module-level extension definitions.

    Args:
        entrypoint: Callable that receives an :class:`Extension` and registers
            tools, commands, shortcuts, and event handlers.

    Returns:
        The same callable.
    """

    return entrypoint


async def create_extension_host(entrypoint: Extension | Entrypoint) -> Extension:
    """Create an initialized in-process extension host.

    Args:
        entrypoint: Either an existing :class:`Extension` or a callable that
            registers behavior on a newly created instance.

    Returns:
        The extension host ready to receive initialize/execute/event calls.
    """

    if isinstance(entrypoint, Extension):
        return entrypoint
    extension = Extension()
    await maybe_await(entrypoint(extension))
    return extension


def on(
    extension: Extension,
    event: str,
    handler: HandlerT | None = None,
    /,
    *,
    priority: int = 0,
    timeout_in_sec: float | None = None,
) -> HandlerT | Callable[[HandlerT], HandlerT]:
    """Functional wrapper around :meth:`Extension.on`.

    Args:
        extension: Extension to register the handler on.
        event: Dot-separated event name.
        handler: Optional event handler callable. If omitted, returns a
            decorator.
        priority: Handler priority for ordering.
        timeout_in_sec: Optional timeout hint for the subscription.

    Returns:
        The registered handler or a decorator.
    """

    if handler is not None:
        return extension.on(event, handler)
    return extension.on(event, priority=priority, timeout_in_sec=timeout_in_sec)


async def _call_with_input_and_context(
    handler: Callable[..., Any],
    input_value: Any,
    ctx: Any,
) -> Any:
    try:
        return await maybe_await(handler(input_value, ctx))
    except TypeError as exc:
        # Allow zero/one-argument handlers for small scripts, but avoid hiding TypeErrors
        # raised from inside the handler body when the signature actually accepts two args.
        signature = inspect.signature(handler)
        positional = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and parameter.default is inspect.Parameter.empty
        ]
        if len(positional) >= 2:
            raise
        if len(positional) == 1:
            return await maybe_await(handler(input_value))
        if len(positional) == 0:
            return await maybe_await(handler())
        raise exc


async def _call_with_initialize_params(
    handler: Callable[..., Any],
    params: dict[str, Any],
) -> Any:
    try:
        return await maybe_await(handler(params))
    except TypeError:
        signature = inspect.signature(handler)
        positional = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and parameter.default is inspect.Parameter.empty
        ]
        if len(positional) == 0 and not any(
            parameter.kind is inspect.Parameter.VAR_POSITIONAL
            for parameter in signature.parameters.values()
        ):
            return await maybe_await(handler())
        raise


def _require_display_text(value: str, limit: int, label: str) -> None:
    if not value.strip() or len(value) > limit:
        raise ValueError(f"{label} must have 1 to {limit} characters")


def _json_snapshot(value: Any, label: str) -> Any:
    # Unlike json_clone, keeps nulls: a schema default or a sidebar filter may be null.
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be JSON: {exc}") from exc


def _panel_collection_to_json(template: str, collection: PanelCollection) -> dict[str, Any]:
    name, description = collection.get("name", ""), collection.get("description", "")
    schema = collection.get("schema")
    if not _PANEL_NAME.fullmatch(name) or not description.strip() or not schema:
        raise ValueError(
            f"Panel template {template} collections need a valid name, a description and a schema"
        )
    return {
        "name": name,
        "description": description,
        "schema": SchemaAdapter(schema).json_schema(),
    }


def _panel_sidebar_to_json(template: str, sidebar: PanelSidebar) -> dict[str, Any]:
    label = f"Panel template {template} sidebar"
    if unknown := set(sidebar) - set(PanelSidebar.__annotations__):
        raise ValueError(f"{label} has unknown fields: {', '.join(sorted(unknown))}")
    _require_display_text(sidebar.get("title", ""), 60, f"{label} title")
    if not _PANEL_NAME.fullmatch(sidebar.get("collection", "")):
        raise ValueError(f"{label} needs a valid collection name")
    _require_display_text(sidebar.get("label", ""), 80, f"{label} label")
    return dict(sidebar)


def _mapping_or_empty(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _callable_name(func: Callable[..., Any]) -> str:
    name = getattr(func, "__name__", None)
    if isinstance(name, str):
        return name
    return func.__class__.__name__


def _to_attr_dict(value: Any) -> Any:
    if isinstance(value, Mapping):
        return AttrDict({str(key): _to_attr_dict(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_to_attr_dict(item) for item in value]
    return value


def _set_nested_tool_field(event: AttrDict, field: str, value: Any) -> None:
    tool = event.get("tool")
    if isinstance(tool, Mapping):
        tool[field] = value


def _merge_tool_patch(current: Any, next_patch: Any) -> dict[str, list[Any]]:
    current_mapping = current if isinstance(current, Mapping) else {}
    next_mapping = next_patch if isinstance(next_patch, Mapping) else {}
    return {
        "disable": [
            *list(current_mapping.get("disable") or []),
            *list(next_mapping.get("disable") or []),
        ],
        "enable": [
            *list(current_mapping.get("enable") or []),
            *list(next_mapping.get("enable") or []),
        ],
    }


def _shortcut_submit_supported(init: Mapping[str, Any] | None) -> bool:
    capabilities = init.get("capabilities") if isinstance(init, Mapping) else None
    shortcuts = capabilities.get("shortcuts") if isinstance(capabilities, Mapping) else None
    return isinstance(shortcuts, Mapping) and shortcuts.get("submit") is True


def _normalize_shortcut_key(shortcut: str) -> str:
    value = shortcut.strip()
    if not value:
        raise ValueError("Extension shortcut key is required")
    if not value.isascii():
        raise ValueError(
            f"Unsupported extension shortcut: {shortcut}; "
            "shortcut identifiers must use ASCII characters"
        )
    value = value.lower()
    if any(character.isspace() for character in value):
        raise ValueError(f"Invalid extension shortcut: {shortcut}")

    modifier_aliases = {
        "control": "ctrl",
        "option": "alt",
    }
    parts = value.split("+")
    if any(not part for part in parts):
        raise ValueError(f"Invalid extension shortcut: {shortcut}")

    modifiers: set[str] = set()
    base = ""
    for raw_part in parts:
        part = modifier_aliases.get(raw_part, raw_part)
        if part in {"ctrl", "alt"}:
            if part in modifiers:
                raise ValueError(f"Invalid extension shortcut: {shortcut}")
            modifiers.add(part)
            continue
        if part in {"shift", "cmd", "command", "meta", "super"}:
            raise ValueError(f"Unsupported extension shortcut modifier: {raw_part}")
        if base:
            raise ValueError(f"Invalid extension shortcut: {shortcut}")
        base = part
    if not base:
        raise ValueError(f"Invalid extension shortcut: {shortcut}")

    ctrl = "ctrl" in modifiers
    alt = "alt" in modifiers
    function_key = base in {f"f{index}" for index in range(1, 13)}
    if function_key:
        if ctrl or alt:
            raise ValueError(
                f"Unsupported extension shortcut: {shortcut}; function keys must not use modifiers"
            )
        return base
    if not ctrl and not alt:
        raise ValueError(
            f"Unsupported extension shortcut: {shortcut}; use ctrl+letter, "
            "alt+letter-or-digit, ctrl+alt+letter, or f1 through f12"
        )

    ascii_letter = len(base) == 1 and "a" <= base <= "z"
    ascii_digit = len(base) == 1 and "0" <= base <= "9"
    valid_base = ascii_letter or (alt and not ctrl and ascii_digit)
    if not valid_base:
        raise ValueError(f"Unsupported extension shortcut key: {shortcut}")
    if ctrl and base in {"i", "m"}:
        terminal_key = "tab" if base == "i" else "enter"
        raise ValueError(
            f"Unsupported extension shortcut: {shortcut}; "
            f"terminals report ctrl+{base} as {terminal_key}"
        )

    ordered_modifiers = [modifier for modifier in ("ctrl", "alt") if modifier in modifiers]
    return "+".join((*ordered_modifiers, base))
