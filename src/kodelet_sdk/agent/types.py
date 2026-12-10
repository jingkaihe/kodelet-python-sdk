from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal, NotRequired, Protocol, TypeAlias, TypedDict, cast

from .._utils import AttrDict
from ..api import Entrypoint, Extension
from ..context import (
    ToolContext,
    UIConfirmRequest,
    UIInputRequest,
    UINotifyRequest,
    UISelectRequest,
)
from ..execution import ExecutionOptions

ProfileInput: TypeAlias = Mapping[str, Any]
BridgeTransport: TypeAlias = Literal["unix", "tcp"]


class Profile:
    """Named or inline Kodelet profile used when launching agent sessions."""

    def __init__(self, config: str | ProfileInput) -> None:
        if isinstance(config, str):
            self.name: str | None = config
            self.config: dict[str, Any] = {"name": config}
            return

        normalized = dict(config)
        if normalized.get("provider") is None and isinstance(normalized.get("profiler"), str):
            normalized["provider"] = normalized["profiler"]
        normalized.pop("profiler", None)
        self.name = normalized.get("name") if isinstance(normalized.get("name"), str) else None
        self.config = normalized

    @classmethod
    def named(cls, name: str) -> Profile:
        """Create a profile reference that launches Kodelet with ``--profile``."""

        return cls(name)

    def is_named_only(self) -> bool:
        return all(key == "name" for key in self.config)

    def isNamedOnly(self) -> bool:
        """CamelCase alias for :meth:`is_named_only`."""

        return self.is_named_only()

    def to_launch_config(self) -> dict[str, Any]:
        """Return command-line args and optional inline config for this profile."""

        if self.name and self.is_named_only():
            return {"args": ["--profile", self.name]}
        return {"args": [], "config": dict(self.config)}

    def toLaunchConfig(self) -> dict[str, Any]:
        """CamelCase alias for :meth:`to_launch_config`."""

        return self.to_launch_config()


class AgentUIHandlers(TypedDict, total=False):
    """SDK-provided handlers for extension UI requests in agent sessions."""

    input: Callable[[UIInputRequest], Awaitable[str | None] | str | None]
    confirm: Callable[[UIConfirmRequest], Awaitable[bool] | bool]
    select: Callable[[UISelectRequest], Awaitable[str | None] | str | None]
    notify: Callable[[UINotifyRequest], Awaitable[None] | None]


class CreateSessionOptions(TypedDict, total=False):
    """Options accepted by :meth:`Client.create_session`.

    ``extensions`` attach local callbacks through the ACP session extension
    protocol; supply them again on resume in the same order. ``ui`` services
    input, confirm, select and notify requests locally when handlers are supplied.
    ``extension_transport`` accepts legacy unix/tcp values but is now a no-op.
    ``inherit_context`` remains unsupported; call ``ctx.fork_conversation()``
    explicitly and pass its returned conversation ID as ``resume`` instead.
    ``parent_conversation_id`` links a fresh child without inheriting context;
    it cannot be combined with ``resume``.
    """

    profile: str | Profile | ProfileInput
    options: ExecutionOptions | Mapping[str, Any]
    environment_profile: str
    extensions: Sequence[Entrypoint | Extension]
    streaming: bool
    cwd: str
    resume: str
    parent_conversation_id: str
    inherit_context: ToolContext
    max_turns: int
    extension_transport: BridgeTransport
    ui: AgentUIHandlers


class RunOptions(TypedDict, total=False):
    """Options accepted by :meth:`Session.run_and_wait`."""

    message: str
    images: Sequence[str]
    max_turns: int


SessionSteeringOutcome: TypeAlias = Literal[
    "injected",
    "startedNewTurn",
    "promptRequired",
    "failed",
]


class SessionSteerResult(TypedDict):
    """Result returned after steering an active agent session."""

    outcome: SessionSteeringOutcome
    reason: NotRequired[str]


class AssistantMessageDeltaData(TypedDict):
    deltaContent: str


class AssistantMessageData(TypedDict):
    content: str


class AssistantThinkingDeltaData(TypedDict):
    deltaContent: str


class ToolCallData(TypedDict, total=False):
    toolName: str
    input: Any
    rawInput: str
    toolCallId: str


class ToolResultData(TypedDict, total=False):
    toolName: str
    result: str
    toolCallId: str
    status: str


ToolUpdateData: TypeAlias = ToolResultData


class CompactionMarker(TypedDict):
    """Context compaction marker with a nonempty ID, method, and creation timestamp.

    ``summary`` is included only when the ACP metadata supplies a string.
    """

    id: str
    method: Literal["api", "summary"]
    summary: NotRequired[str]
    createdAt: str


class ContextCompactedData(TypedDict):
    """Payload of a ``context.compacted`` session event.

    ``beforeCurrentUser`` places the marker before the current submitted user
    message during pre-turn compaction; it defaults to false unless literally true.
    """

    compaction: CompactionMarker
    beforeCurrentUser: bool


ConversationSearchMatchKind: TypeAlias = Literal["title", "text", "tool-use", "compaction"]


class ConversationSearchMatch(TypedDict):
    """Highlighted excerpt of a search match; matched terms are wrapped in ``**``.

    ``entryIndex`` is the entry's position in the transcript; the title uses -1.
    """

    entryIndex: int
    role: NotRequired[str]
    kind: ConversationSearchMatchKind
    snippet: str


class ConversationSearchResult(TypedDict):
    """One conversation returned by :meth:`Client.search_conversations`."""

    id: str
    title: str
    cwd: NotRequired[str]
    runnerId: NotRequired[str]
    createdAt: str
    updatedAt: str
    messageCount: int
    matchCount: int
    matches: list[ConversationSearchMatch]


class ConversationSearchResults(TypedDict):
    """One page of matching conversations, most relevant first.

    ``total`` counts every matching conversation, not only this page.
    ``searchPending`` counts conversations not yet indexed; results may be
    incomplete while it is nonzero.
    """

    conversations: list[ConversationSearchResult]
    total: int
    searchPending: int


ConversationFormat: TypeAlias = Literal["markdown", "messages"]


class ConversationMessage(TypedDict):
    """One display message of a saved conversation."""

    role: str
    content: str


class Conversation(TypedDict):
    """A saved conversation returned by :meth:`Client.get_conversation`.

    ``markdown`` is set for the ``markdown`` format and ``messages`` for the
    ``messages`` format.
    """

    id: str
    title: str
    cwd: NotRequired[str]
    runnerId: NotRequired[str]
    createdAt: str
    updatedAt: str
    markdown: NotRequired[str]
    messages: NotRequired[list[ConversationMessage]]


class ConversationQueryResult(TypedDict):
    """Columns and rows of one :meth:`Client.query_conversations` statement.

    Values are strings, numbers, or ``None``; integers beyond ±(2^53-1) arrive
    as decimal strings, and text cut at ``max_cell_chars`` ends with
    ``"… [+N chars]"``. ``truncated`` reports that the query produced more rows
    than were returned and ``truncatedCells`` counts text values cut at
    ``max_cell_chars``. ``indexPending`` counts conversations not yet in the
    event log; results may be incomplete while it is nonzero.
    """

    columns: list[str]
    rows: list[list[str | int | float | None]]
    truncated: bool
    truncatedCells: int
    indexPending: int
    elapsedMs: int


class ConversationNotFoundError(RuntimeError):
    """Raised when the daemon has no conversation with the requested ID."""

    def __init__(self, conversation_id: str) -> None:
        super().__init__(f"Conversation not found: {conversation_id}")
        self.conversation_id = conversation_id


ConversationTurnStatus: TypeAlias = Literal[
    "accepted",
    "running",
    "succeeded",
    "failed",
    "cancelled",
    "interrupted",
]


class ConversationTurn(TypedDict):
    """The daemon's record of one submitted turn."""

    id: str
    status: ConversationTurnStatus
    result: NotRequired[str]
    error: NotRequired[str]
    createdAt: str
    updatedAt: str


class ConversationUsage(TypedDict):
    """A conversation's token usage and estimated cost."""

    inputTokens: int
    outputTokens: int
    cacheReadTokens: int
    cacheWriteTokens: int
    inputCost: float
    outputCost: float
    cacheReadCost: float
    cacheWriteCost: float
    totalCost: float
    currentContextWindow: int
    maxContextWindow: int


class ConversationStatus(TypedDict):
    """A conversation's state without its messages, cheap enough to poll.

    A conversation whose first turn was accepted but not yet saved has only
    ``id``, ``running``, and ``latestTurn``.
    """

    id: str
    cwd: NotRequired[str]
    profile: NotRequired[str]
    model: NotRequired[str]
    runnerId: NotRequired[str]
    summary: NotRequired[str]
    running: bool
    messageCount: int
    createdAt: NotRequired[str]
    updatedAt: NotRequired[str]
    usage: ConversationUsage
    latestTurn: NotRequired[ConversationTurn]


class SpawnOptions(TypedDict, total=False):
    cwd: str
    env: Mapping[str, str]
    stdio: Sequence[str]


class BinaryLineReader(Protocol):
    async def readline(self) -> bytes: ...


class BinaryWriter(Protocol):
    def write(self, data: bytes, /) -> object: ...

    def close(self) -> object: ...


class DrainableBinaryWriter(BinaryWriter, Protocol):
    async def drain(self) -> None: ...


class SpawnedProcess(Protocol):
    """Minimal subprocess protocol used by the ACP client."""

    stdin: BinaryWriter | None
    stdout: BinaryLineReader | None
    stderr: BinaryLineReader | None

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    async def wait(self) -> int: ...


SpawnFunction: TypeAlias = Callable[
    [str, Sequence[str], SpawnOptions], Awaitable[SpawnedProcess] | SpawnedProcess
]


class ClientOptions(TypedDict, total=False):
    """Options accepted by :class:`Client`."""

    server: str
    runner: str

    command: str
    cwd: str | os.PathLike[str]
    env: Mapping[str, str | None]
    spawn: SpawnFunction


class AgentStreamEvent(AttrDict):
    """Event emitted by :class:`Session` while an agent run is in progress."""

    @property
    def conversation_id(self) -> str | None:
        return cast(str | None, self.get("conversationId"))


class AgentResponse(AttrDict):
    """Final response returned by :meth:`Session.run_and_wait`.

    Transient ``tool.update`` snapshots in ``events`` are coalesced by tool
    call id, retaining only the latest snapshot for each tool call.
    """

    @property
    def conversation_id(self) -> str | None:
        return cast(str | None, self.get("conversationId"))

    @property
    def exit_code(self) -> int:
        return int(self.get("exitCode") or 0)

    @property
    def stop_reason(self) -> str | None:
        return cast(str | None, self.get("stopReason"))


class AgentRunError(RuntimeError):
    """Raised when the launched ``kodelet acp`` process exits unexpectedly."""

    def __init__(
        self,
        message: str,
        *,
        code: int | None,
        signal: str | None,
        stderr: str,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.signal = signal
        self.stderr = stderr


__all__ = [
    "AgentResponse",
    "AgentRunError",
    "AgentStreamEvent",
    "AgentUIHandlers",
    "AssistantMessageData",
    "AssistantMessageDeltaData",
    "AssistantThinkingDeltaData",
    "BinaryLineReader",
    "BinaryWriter",
    "BridgeTransport",
    "ClientOptions",
    "CompactionMarker",
    "ContextCompactedData",
    "Conversation",
    "ConversationFormat",
    "ConversationMessage",
    "ConversationNotFoundError",
    "ConversationQueryResult",
    "ConversationSearchMatch",
    "ConversationSearchMatchKind",
    "ConversationSearchResult",
    "ConversationSearchResults",
    "ConversationStatus",
    "ConversationTurn",
    "ConversationTurnStatus",
    "ConversationUsage",
    "CreateSessionOptions",
    "DrainableBinaryWriter",
    "Profile",
    "ProfileInput",
    "RunOptions",
    "SessionSteerResult",
    "SessionSteeringOutcome",
    "SpawnFunction",
    "SpawnOptions",
    "SpawnedProcess",
    "ToolCallData",
    "ToolResultData",
    "ToolUpdateData",
]
