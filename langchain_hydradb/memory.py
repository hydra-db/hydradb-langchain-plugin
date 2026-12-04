"""LangChain chat message history backed by HydraDB memory.

Each message is stored as one HydraDB memory, tagged with the session id in
``additional_metadata``. Reads filter on that tag, so a history only ever
returns the messages of its own session.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Sequence

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
)

from .client import HydraDBClient, HydraDBError

_ROLE_TO_CLASS = {"human": HumanMessage, "ai": AIMessage, "system": SystemMessage}


class HydraDBChatMessageHistory(BaseChatMessageHistory):
    """Chat history scoped to ``session_id``, stored as HydraDB memories.

    * Every message is stored as one memory with
      ``additional_metadata = {"session_id", "role", "seq"}``.
    * ``messages`` recalls up to ``max_results`` messages of this session
      (HydraDB ranks recent messages first), filtered on ``session_id`` by the
      API and checked again here, and returns them in the order they were added.
    * Only text content is stored. Non-text content blocks are dropped.
    * ``clear()`` deletes every memory of this session.

    ``session_id`` is a scope, not a security boundary: anyone with the API key
    and the session id can read the session. Use one ``collection`` (or
    database) per end user if users must never meet in one query.

    ``infer=False`` (the default) stores each message verbatim. With
    ``infer=True`` HydraDB rewrites each message into the facts it extracts.
    """

    def __init__(
        self,
        client: HydraDBClient,
        session_id: str,
        max_results: int = 20,
        infer: bool = False,
        query: str = "conversation history",
    ) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        self.client = client
        self.session_id = session_id
        self.max_results = max_results
        self.infer = infer
        self.query = query
        self._last_seq = 0

    @property
    def _session_filter(self) -> dict[str, Any]:
        return {"additional_metadata": {"session_id": self.session_id}}

    @property
    def messages(self) -> list[BaseMessage]:  # type: ignore[override]
        chunks = self.client.query(
            self.query,
            kind="memory",
            max_results=self.max_results,
            recency_bias=1.0,
            graph_context=False,
            metadata_filters=self._session_filter,
        )
        rows = []
        for chunk in chunks:
            meta = chunk.additional_metadata
            # The API filters on session_id. Check again so that a row from
            # another session is never shown, even if a filter is not applied.
            if meta.get("session_id") != self.session_id or not chunk.text:
                continue
            rows.append((_as_int(meta.get("seq")), meta.get("role") or "human", chunk.text))
        rows.sort(key=lambda r: r[0])
        return [_to_message(role, text) for _, role, text in rows]

    def add_message(self, message: BaseMessage) -> None:
        self.add_messages([message])

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        items = []
        for message in messages:
            text = _content_str(message)
            if not text:
                continue
            items.append(
                {
                    "id": f"lc-{uuid.uuid4().hex}",
                    "title": f"{message.type} message",
                    "text": text,
                    "infer": self.infer,
                    "additional_metadata": {
                        "session_id": self.session_id,
                        "role": _role(message),
                        # A string: JSON numbers this big can lose precision.
                        "seq": str(self._next_seq()),
                    },
                }
            )
        if items:
            self.client.add_memories(items)

    def clear(self) -> None:
        """Delete every stored message of this session.

        Only messages that HydraDB has already accepted for search are found.
        A message written in the last few seconds can still be queued, so it
        is not deleted. Raises :class:`HydraDBError` if the API reports a
        message as not deleted.
        """
        rows = self.client.list_context(kind="memory", filters=self._session_filter)
        # Delete only rows that carry this session id, even if the API returns
        # more rows than the filter allows. Never delete another session.
        ids = [
            row["id"]
            for row in rows
            if (row.get("additional_metadata") or {}).get("session_id") == self.session_id
        ]
        out = self.client.delete(ids, kind="memory")
        failed = [r.get("id") for r in out.get("results") or [] if r.get("deleted") is False]
        if failed:
            raise HydraDBError(f"could not delete {len(failed)} message(s): {failed[:10]}")

    def _next_seq(self) -> int:
        # Nanoseconds since the epoch, strictly increasing within this object.
        self._last_seq = max(time.time_ns(), self._last_seq + 1)
        return self._last_seq


def _role(message: BaseMessage) -> str:
    if isinstance(message, ChatMessage):
        return message.role
    return message.type


def _to_message(role: str, text: str) -> BaseMessage:
    cls = _ROLE_TO_CLASS.get(role)
    if cls is not None:
        return cls(content=text)
    return ChatMessage(role=role, content=text)


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _content_str(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    text = "\n".join(p for p in parts if p)
    # A message with no text block (for example only an image) is kept as its
    # string form, as in 0.1.x, so that the turn is not lost.
    return text or (str(content) if content else "")
