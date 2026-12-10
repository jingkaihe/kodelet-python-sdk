from __future__ import annotations

import asyncio
import inspect
import os
from collections.abc import Mapping, Sequence
from typing import Any, Unpack, cast

from ..api import Entrypoint, Extension
from ..execution import ExecutionOptions, execution_args
from .rpc import ACPRPCClient
from .session import Session
from .transport import spawn_acp
from .types import (
    AgentUIHandlers,
    ClientOptions,
    Conversation,
    ConversationFormat,
    ConversationQueryResult,
    ConversationSearchResults,
    ConversationStatus,
    CreateSessionOptions,
    Profile,
    SpawnedProcess,
    SpawnFunction,
    SpawnOptions,
)


class Client:
    """Launch and manage Kodelet agent sessions over ACP JSON-RPC."""

    def __init__(
        self,
        options: ClientOptions | None = None,
        *,
        command: str | None = None,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str | None] | None = None,
        spawn: SpawnFunction | None = None,
        server: str | None = None,
        runner: str | None = None,
    ) -> None:
        resolved_options: dict[str, Any] = dict(options or {})
        if server is not None:
            resolved_options["server"] = server
        if runner is not None:
            resolved_options["runner"] = runner
        self._endpoint_args: list[str] = []
        for flag in ("server", "runner"):
            if value := resolved_options.get(flag):
                self._endpoint_args.extend([f"--{flag}", str(value)])
        # Conversation requests never select a runner.
        server_option = resolved_options.get("server")
        self._server_args = ["--server", str(server_option)] if server_option else []
        if command is not None:
            resolved_options["command"] = command
        if cwd is not None:
            resolved_options["cwd"] = cwd
        if env is not None:
            resolved_options["env"] = env
        if spawn is not None:
            resolved_options["spawn"] = spawn

        self._command = str(resolved_options.get("command") or "kodelet")
        self._cwd = str(resolved_options.get("cwd") or os.getcwd())
        self._env = dict(cast(Mapping[str, str | None], resolved_options.get("env") or {}))
        self._spawn = (
            cast(SpawnFunction | None, resolved_options.get("spawn")) or self._default_spawn
        )
        self._sessions: set[Session] = set()
        self._rpcs: set[ACPRPCClient] = set()

    async def create_session(
        self,
        session_options: CreateSessionOptions | None = None,
        **kwargs: Unpack[CreateSessionOptions],
    ) -> Session:
        """Create a new Kodelet ACP session.

        Keyword arguments mirror :class:`CreateSessionOptions`; passing a mapping
        as the first argument is also accepted for parity with the TypeScript SDK.
        Inline ``extensions`` keep callbacks in this Python process and relay
        host RPC through the selected runner. ``extension_transport`` is a
        compatibility no-op; ACP owns transport. ``ui`` handles local UI requests.
        """

        merged_options: dict[str, Any] = {**dict(session_options or {}), **kwargs}
        parent_conversation_id = merged_options.get("parent_conversation_id")
        if "parent_conversation_id" in merged_options:
            if not isinstance(parent_conversation_id, str) or not parent_conversation_id.strip():
                raise ValueError("parent_conversation_id must be a non-empty conversation ID")
            if merged_options.get("resume"):
                raise ValueError(
                    "parent_conversation_id cannot be combined with resume; "
                    "existing conversations retain their parent"
                )
            parent_conversation_id = parent_conversation_id.strip()
        if merged_options.get("inherit_context") is not None:
            raise ValueError(
                "inherit_context is unsupported; call ctx.fork_conversation() "
                "and pass the returned conversation ID as resume"
            )
        extensions = tuple(
            cast(Sequence[Entrypoint | Extension], merged_options.get("extensions") or ())
        )
        if any(not isinstance(ext, Extension) and not callable(ext) for ext in extensions):
            raise TypeError("extensions must contain Extension objects or extension entrypoints")
        resume = merged_options.get("resume")
        cwd = str(merged_options.get("cwd") or self._cwd)
        profile = _normalize_profile(merged_options.get("profile"))
        inline = {key: value for key, value in (profile.config if profile else {}).items()
                  if key != "name"}
        execution = ExecutionOptions.model_validate(inline).to_wire()
        if "options" in merged_options:
            execution.update(ExecutionOptions.model_validate(merged_options["options"]).to_wire())
        if "max_turns" in merged_options:
            execution["maxTurns"] = merged_options["max_turns"]
        execution = ExecutionOptions.model_validate(execution).to_wire()
        args = ["acp", *self._endpoint_args,
                *execution_args(ExecutionOptions.model_validate(execution))]
        if profile and profile.name and profile.is_named_only():
            args.append(f"--profile={profile.name}")
        if merged_options.get("environment_profile"):
            args.append(f"--runner-profile={merged_options['environment_profile']}")
        rpc: ACPRPCClient | None = None
        try:
            env = _clean_env(self._base_env())
            process = await self._spawn_process(
                args,
                {"cwd": os.getcwd(), "env": env, "stdio": ["pipe"] * 3},
            )
            rpc = ACPRPCClient(
                process,
                extensions=extensions,
                ui=cast(AgentUIHandlers | None, merged_options.get("ui")),
            )
            self._rpcs.add(rpc)
            await rpc.initialize()
            session_id = (
                await rpc.load_session(str(resume), cwd)
                if isinstance(resume, str) and resume
                else await rpc.create_session(cwd, parent_conversation_id=parent_conversation_id)
            )
            session = Session(
                self,
                cwd=cwd,
                session_id=session_id,
                rpc=rpc,
                max_turns=cast(int | None, merged_options.get("max_turns")),
            )
            self._sessions.add(session)
            return session
        except BaseException:
            if rpc is not None:
                await rpc.close()
                self._rpcs.discard(rpc)
            raise

    async def createSession(self, *args: Any, **kwargs: Any) -> Session:
        """CamelCase alias for :meth:`create_session`."""

        return await self.create_session(*args, **kwargs)

    async def get_conversation_status(self, conversation_id: str) -> ConversationStatus:
        """Read a conversation's status without loading its messages.

        Each call runs a short-lived ``kodelet acp`` that never selects a runner.

        :param conversation_id: Conversation to inspect.
        :raises ConversationNotFoundError: The daemon has neither the
            conversation nor any turn submitted to it.
        """

        conversation_id = _require_conversation_id(conversation_id)
        result = await self._conversation_request(
            "_conversation/status", {"conversationId": conversation_id}
        )
        if (
            not isinstance(result, Mapping)
            or result.get("id") != conversation_id
            or not isinstance(result.get("running"), bool)
        ):
            raise RuntimeError("Invalid _conversation/status response from kodelet acp")
        return cast(ConversationStatus, dict(result))

    async def getConversationStatus(self, *args: Any, **kwargs: Any) -> ConversationStatus:
        """CamelCase alias for :meth:`get_conversation_status`."""

        return await self.get_conversation_status(*args, **kwargs)

    async def stop_conversation(
        self,
        conversation_id: str,
        *,
        turn_id: str | None = None,
    ) -> None:
        """Ask the daemon to stop a conversation's running turn.

        Returns once the daemon accepts the stop; poll
        :meth:`get_conversation_status` for the turn's final status. Each call
        runs a short-lived ``kodelet acp`` that never selects a runner.

        :param conversation_id: Conversation to stop.
        :param turn_id: Stop only this turn, including one the daemon accepted
            but has not started.
        :raises kodelet_sdk.agent.RPCError: The daemon rejected the stop request,
            for example when the conversation has no active turn.
        """

        conversation_id = _require_conversation_id(conversation_id)
        params: dict[str, Any] = {"conversationId": conversation_id}
        if isinstance(turn_id, str) and turn_id.strip():
            params["turnId"] = turn_id.strip()
        await self._conversation_request("_conversation/stop", params)

    async def stopConversation(self, *args: Any, **kwargs: Any) -> None:
        """CamelCase alias for :meth:`stop_conversation`."""

        return await self.stop_conversation(*args, **kwargs)

    async def search_conversations(
        self,
        query: str,
        *,
        cwd: str | None = None,
        runner_id: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
        matches: int | None = None,
    ) -> ConversationSearchResults:
        """Search saved conversations by full text, most relevant first.

        Bare words match as prefixes and ``"quoted text"`` as an exact phrase;
        all terms must appear in the same message. Each call runs a short-lived
        ``kodelet acp`` that never selects a runner.

        :param query: Search terms.
        :param cwd: Keep only conversations saved with this exact absolute directory.
        :param runner_id: Keep only conversations on this runner.
        :param limit: Maximum number of conversations, 1-100; defaults to 10.
        :param offset: Skip this many of the most relevant conversations.
        :param matches: Highlighted excerpts per conversation, 1-10; defaults to 3.
        """

        query = query.strip() if isinstance(query, str) else ""
        if not query:
            raise ValueError("query must be a non-empty search query")
        params: dict[str, Any] = {"query": query}
        for key, text in (("cwd", cwd), ("runnerId", runner_id)):
            if text and text.strip():
                params[key] = text.strip()
        for key, number in (("limit", limit), ("offset", offset), ("matches", matches)):
            if number is not None:
                params[key] = number
        result = await self._conversation_request("_conversation/search", params)
        if (
            not isinstance(result, Mapping)
            or not isinstance(result.get("conversations"), list)
            or type(result.get("total")) is not int
        ):
            raise RuntimeError("Invalid _conversation/search response from kodelet acp")
        return cast(ConversationSearchResults, dict(result))

    async def searchConversations(self, *args: Any, **kwargs: Any) -> ConversationSearchResults:
        """CamelCase alias for :meth:`search_conversations`."""

        return await self.search_conversations(*args, **kwargs)

    async def query_conversations(
        self,
        sql: str,
        *,
        max_rows: int | None = None,
        max_cell_chars: int | None = None,
    ) -> ConversationQueryResult:
        """Run one read-only SQL statement against the conversation event log.

        The statement is a single SQLite ``SELECT``, ``WITH``, or ``VALUES``
        over the daemon's event log, which has the tables ``conversations``,
        ``events``, and ``events_fts`` (FTS5 over ``events.content``); see
        ``kodelet conversation query --help``. Each call runs a short-lived
        ``kodelet acp`` that never selects a runner.

        :param sql: One read-only SQL statement.
        :param max_rows: Maximum number of rows, 1-1000; defaults to 100.
        :param max_cell_chars: Maximum characters per text value, 1-100000;
            defaults to 4000. Cut text ends with ``"… [+N chars]"``.
        :raises kodelet_sdk.agent.RPCError: The daemon rejected the query, such
            as for a syntax error; the message explains why.
        :raises RuntimeError: ``kodelet acp`` does not advertise
            ``_meta.conversations.query``.
        """

        sql = sql.strip() if isinstance(sql, str) else ""
        if not sql:
            raise ValueError("sql must be a non-empty query")
        params: dict[str, Any] = {"sql": sql}
        for key, number in (("maxRows", max_rows), ("maxCellChars", max_cell_chars)):
            if number is not None:
                params[key] = number
        result = await self._conversation_request("_conversation/query", params)
        if (
            not isinstance(result, Mapping)
            or not isinstance(result.get("columns"), list)
            or not isinstance(result.get("rows"), list)
        ):
            raise RuntimeError("Invalid _conversation/query response from kodelet acp")
        return cast(ConversationQueryResult, dict(result))

    async def queryConversations(self, *args: Any, **kwargs: Any) -> ConversationQueryResult:
        """CamelCase alias for :meth:`query_conversations`."""

        return await self.query_conversations(*args, **kwargs)

    async def get_conversation(
        self,
        conversation_id: str,
        *,
        format: ConversationFormat = "markdown",
        truncate_tool_results: bool = False,
    ) -> Conversation:
        """Read a saved conversation's metadata and transcript.

        Each call runs a short-lived ``kodelet acp`` that never selects a runner.

        :param conversation_id: Conversation to read.
        :param format: ``markdown`` renders the transcript, including tool calls
            and results, after a metadata header, like
            ``kodelet conversation show --format markdown``; ``messages`` lists
            display messages as role and content.
        :param truncate_tool_results: Shorten verbose tool results in Markdown.
        :raises ConversationNotFoundError: The daemon has no such conversation.
        """

        conversation_id = _require_conversation_id(conversation_id)
        if format not in ("markdown", "messages"):
            raise ValueError("format must be markdown or messages")
        params: dict[str, Any] = {"conversationId": conversation_id, "format": format}
        if truncate_tool_results:
            params["truncateToolResults"] = True
        result = await self._conversation_request("_conversation/get", params)
        transcript = result.get(format) if isinstance(result, Mapping) else None
        has_transcript = (
            isinstance(transcript, str) and transcript != ""
            if format == "markdown"
            else isinstance(transcript, list)
        )
        if (
            not isinstance(result, Mapping)
            or result.get("id") != conversation_id
            or not has_transcript
        ):
            raise RuntimeError("Invalid _conversation/get response from kodelet acp")
        return cast(Conversation, dict(result))

    async def getConversation(self, *args: Any, **kwargs: Any) -> Conversation:
        """CamelCase alias for :meth:`get_conversation`."""

        return await self.get_conversation(*args, **kwargs)

    async def _conversation_request(self, method: str, params: Mapping[str, Any]) -> Any:
        # Like create_session, cleanup interrupted by cancellation stays owned
        # by this client until close() confirms it.
        rpc: ACPRPCClient | None = None
        try:
            process = await self._spawn_process(
                ["acp", *self._server_args],
                {"cwd": os.getcwd(), "env": _clean_env(self._base_env()), "stdio": ["pipe"] * 3},
            )
            rpc = ACPRPCClient(process)
            self._rpcs.add(rpc)
            await rpc.initialize()
            return await rpc.conversation_request(method, params)
        finally:
            if rpc is not None:
                await rpc.close()
                self._rpcs.discard(rpc)

    async def close(self) -> None:
        """Close all sessions owned by this client."""

        # Include initializing sessions whose caller was cancelled during
        # cleanup. Their shielded RPC cleanup remains owned until confirmed.
        await asyncio.gather(
            *(session.close() for session in list(self._sessions)),
            *(rpc.close() for rpc in list(self._rpcs)),
        )
        self._sessions.clear()
        self._rpcs.clear()

    def _base_env(self) -> dict[str, str | None]:
        env: dict[str, str | None] = dict(os.environ)
        env.update(self._env)
        return env

    async def _spawn_process(self, args: Sequence[str], options: SpawnOptions) -> SpawnedProcess:
        result = self._spawn(self._command, args, options)
        if inspect.isawaitable(result):
            return cast(SpawnedProcess, await result)
        return result

    async def _default_spawn(
        self,
        command: str,
        args: Sequence[str],
        options: SpawnOptions,
    ) -> SpawnedProcess:
        return await spawn_acp(command, args, options)

    def _delete_session(self, session: Session) -> None:
        self._sessions.discard(session)
        self._rpcs.discard(session._rpc)


def _normalize_profile(profile: Any) -> Profile | None:
    if profile is None:
        return None
    if isinstance(profile, Profile):
        return profile
    if isinstance(profile, str) or isinstance(profile, Mapping):
        return Profile(profile)
    raise TypeError("profile must be a profile name, Profile, or mapping")


def _clean_env(env: Mapping[str, str | None]) -> dict[str, str]:
    return {key: str(value) for key, value in env.items() if value is not None}


def _require_conversation_id(conversation_id: str) -> str:
    normalized = conversation_id.strip() if isinstance(conversation_id, str) else ""
    if not normalized:
        raise ValueError("conversation_id must be a non-empty conversation ID")
    return normalized


__all__ = ["Client"]
