"""Minimal HydraDB HTTP client - public API v2 only.

Wraps the public endpoints these integrations need:

* ``POST /query``          - hybrid recall over knowledge, memory or both (JSON body)
* ``POST /context/ingest`` - write knowledge (``documents``) or memories (``memories``)
* ``POST /context/list``   - list stored context, with exact-match metadata filters
* ``DELETE /context``      - remove context by id (JSON body)

Auth is ``Authorization: Bearer <api_key>`` plus ``API-Version: 2``. Responses
are the standard ``{"success", "data", "error", "meta"}`` envelope; recall
results live in ``data.chunks``. Chunks are normalised so callers do not depend
on the wire shape.
"""

from __future__ import annotations

import json
import re
import uuid
import warnings
from dataclasses import dataclass, field
from typing import Any, Iterable

import requests

DEFAULT_BASE_URL = "https://api.hydradb.com"

# Page size for POST /context/list and batch size for DELETE /context.
_PAGE_SIZE = 100


class HydraDBError(RuntimeError):
    """Raised when a request fails, or the API returns an error envelope."""


class HydraDBIngestError(HydraDBError):
    """An ingest was accepted, but HydraDB rejected one or more items.

    The other items are queued. Do not resend the whole batch: that stores the
    queued items again. ``ack`` is the full ingest response; ``ack["results"]``
    has one entry per item, in request order. ``failed_ids`` lists the
    rejected item ids.
    """

    def __init__(self, message: str, ack: dict[str, Any], failed_ids: list[str]) -> None:
        super().__init__(message)
        self.ack = ack
        self.failed_ids = failed_ids


@dataclass
class HydraChunk:
    """A single recalled chunk, normalised across memory/knowledge results."""

    text: str
    score: float | None = None
    source_title: str = ""
    id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    additional_metadata: dict[str, Any] = field(default_factory=dict)
    source_type: str = ""


class HydraDBClient:
    """Thin, dependency-light client for HydraDB recall and ingestion.

    ``database`` (formerly ``tenant_id``) is the hard isolation boundary.
    ``collection`` (formerly ``sub_tenant_id``) is an optional group inside it;
    leave it empty to use the database's default collection. The old names are
    still accepted.
    """

    def __init__(
        self,
        api_key: str,
        tenant_id: str = "",
        sub_tenant_id: str = "",
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 15.0,
        session: requests.Session | None = None,
        *,
        database: str = "",
        collection: str = "",
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required")
        if database and tenant_id and database != tenant_id:
            raise ValueError("pass database or tenant_id, not two different values")
        if collection and sub_tenant_id and collection != sub_tenant_id:
            raise ValueError("pass collection or sub_tenant_id, not two different values")
        database = database or tenant_id
        if not database:
            raise ValueError("database (tenant_id) is required")
        self.api_key = api_key
        self.database = database
        self.collection = collection or sub_tenant_id
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = session or requests.Session()

    # Old attribute names, kept for callers of 0.1.x.
    @property
    def tenant_id(self) -> str:
        return self.database

    @property
    def sub_tenant_id(self) -> str:
        return self.collection

    @property
    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "API-Version": "2"}

    def _scope(self) -> dict[str, str]:
        scope = {"database": self.database}
        if self.collection:
            scope["collection"] = self.collection
        return scope

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            resp = self._session.request(
                method,
                f"{self.base_url}{path}",
                headers=self._auth_headers,
                timeout=self.timeout,
                **kwargs,
            )
        except requests.RequestException as exc:
            raise HydraDBError(f"{method} {path} failed: {exc}") from exc
        return self._unwrap(resp)

    def _unwrap(self, resp: requests.Response) -> dict[str, Any]:
        try:
            body = resp.json()
        except ValueError:
            raise HydraDBError(f"HTTP {resp.status_code}: {resp.text[:200]}") from None
        if not isinstance(body, dict) or not body.get("success", False):
            err = (body.get("error") if isinstance(body, dict) else None) or {}
            raise HydraDBError(
                f"HTTP {resp.status_code} {err.get('code', 'ERROR')}: "
                f"{err.get('message', resp.text[:200])}"
            )
        return body.get("data") or {}

    def _ingest(self, files: Any) -> dict[str, Any]:
        """POST /context/ingest; raise :class:`HydraDBIngestError` if the ack
        reports a failed item.

        An accepted request can still reject single items (``failed_count``,
        ``results[].error``). Items that were queued stay queued; nothing is
        retried.
        """
        data = self._request("POST", "/context/ingest", files=files)
        failed = [
            r for r in data.get("results") or [] if r.get("error") or r.get("error_code")
        ]
        if failed or int(data.get("failed_count") or 0) > 0:
            detail = [f"{r.get('id')}: {r.get('error') or r.get('error_code')}" for r in failed]
            raise HydraDBIngestError(
                f"ingest rejected {max(len(failed), int(data.get('failed_count') or 0))} "
                f"item(s), {int(data.get('success_count') or 0)} queued: {detail[:10]}",
                ack=data,
                failed_ids=[str(r.get("id")) for r in failed],
            )
        return data

    # --- recall ---------------------------------------------------------------

    def query(
        self,
        query: str,
        kind: str = "knowledge",
        mode: str = "fast",
        max_results: int = 6,
        alpha: float = 0.8,
        recency_bias: float = 0.0,
        graph_context: bool = True,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[HydraChunk]:
        """Hybrid recall. ``kind`` is ``"knowledge"``, ``"memory"`` or ``"all"``
        (``"both"`` is the 0.1.x name for ``"all"``).

        ``metadata_filters`` is sent as-is, for example
        ``{"additional_metadata": {"session_id": "abc"}}``.
        """
        payload: dict[str, Any] = {
            **self._scope(),
            "query": query,
            "type": "all" if kind == "both" else kind,
            "mode": mode,
            "max_results": max_results,
            "alpha": alpha,
            "recency_bias": recency_bias,
            "graph_context": graph_context,
        }
        if metadata_filters:
            payload["metadata_filters"] = metadata_filters
        data = self._request("POST", "/query", json=payload)
        return [_to_chunk(c) for c in (data.get("chunks") or [])]

    # --- writes ---------------------------------------------------------------

    def add_knowledge(self, items: Iterable[dict[str, Any]]) -> dict[str, Any]:
        """Ingest app-source items (``app_knowledge``) via ``/context/ingest``.

        Each item is ``{"id", "title", "content": {"text": ...}, "metadata",
        "additional_metadata", "infer"}``. The API still accepts this field, but
        it is no longer in the v2 OpenAPI spec; for plain text prefer
        :meth:`add_text`. Ingestion is asynchronous: a success here means the
        sources were queued, not yet indexed.
        """
        fields = {k: (None, v) for k, v in self._scope().items()}
        fields["type"] = (None, "knowledge")
        fields["app_knowledge"] = (None, json.dumps(list(items)))
        return self._ingest(fields)

    def add_text(
        self,
        text: str,
        infer: bool | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        source_id: str | None = None,
        additional_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store text as a knowledge document. Returns the ingest ack.

        The text is uploaded as a ``.txt`` file in ``documents``. ``infer`` is
        not used for documents and is kept only so 0.1.x calls still work.
        """
        if infer is not None:
            warnings.warn(
                "add_text(infer=...) has no effect: knowledge documents are always "
                "processed by HydraDB. Use add_memory(..., infer=...) for memories.",
                DeprecationWarning,
                stacklevel=2,
            )
        source_id = source_id or f"note-{uuid.uuid4().hex}"
        item: dict[str, Any] = {"id": source_id}
        if metadata:
            item["metadata"] = metadata
        if additional_metadata:
            item["additional_metadata"] = additional_metadata
        filename = f"{_safe_filename(title or 'note')}.txt"
        files: list[tuple[str, Any]] = [(k, (None, v)) for k, v in self._scope().items()]
        files += [
            ("type", (None, "knowledge")),
            ("documents", (filename, text.encode("utf-8"), "text/plain")),
            ("document_metadata", (None, json.dumps([item]))),
        ]
        return self._ingest(files)

    def add_memories(self, items: Iterable[dict[str, Any]]) -> dict[str, Any]:
        """Ingest memory items (``memories``, ``type=memory``) in one request.

        Each item takes ``id``, ``title``, ``text`` or ``user_assistant_pairs``,
        ``infer``, ``user_name``, ``metadata`` and ``additional_metadata``.
        """
        fields = {k: (None, v) for k, v in self._scope().items()}
        fields["type"] = (None, "memory")
        fields["memories"] = (None, json.dumps(list(items)))
        return self._ingest(fields)

    def add_memory(
        self,
        text: str | None = None,
        *,
        user_assistant_pairs: list[dict[str, str]] | None = None,
        infer: bool = True,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        additional_metadata: dict[str, Any] | None = None,
        source_id: str | None = None,
        user_name: str | None = None,
    ) -> dict[str, Any]:
        """Store one memory. ``infer=True`` lets HydraDB extract the durable fact;
        ``infer=False`` stores the text verbatim."""
        if not text and not user_assistant_pairs:
            raise ValueError("text or user_assistant_pairs is required")
        item: dict[str, Any] = {
            "id": source_id or f"memory-{uuid.uuid4().hex}",
            "title": title or "memory",
            "infer": infer,
        }
        if text:
            item["text"] = text
        if user_assistant_pairs:
            item["user_assistant_pairs"] = user_assistant_pairs
        if user_name:
            item["user_name"] = user_name
        if metadata:
            item["metadata"] = metadata
        if additional_metadata:
            item["additional_metadata"] = additional_metadata
        return self.add_memories([item])

    def add_conversation(
        self, user: str, assistant: str, infer: bool = True
    ) -> dict[str, Any]:
        """Store a user/assistant turn as a memory (``user_assistant_pairs``)."""
        return self.add_memory(
            user_assistant_pairs=[{"user": user, "assistant": assistant}],
            infer=infer,
            title="conversation",
        )

    # --- list and delete --------------------------------------------------------

    def list_context(
        self, kind: str = "knowledge", filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Return all stored context rows that match ``filters`` exactly.

        ``filters`` is the ``/context/list`` filter object, for example
        ``{"additional_metadata": {"session_id": "abc"}}``. Reads every page.
        Each row has ``id`` and ``additional_metadata``.
        """
        rows: list[dict[str, Any]] = []
        page = 1
        while True:
            body: dict[str, Any] = {
                **self._scope(),
                "type": kind,
                "page": page,
                "page_size": _PAGE_SIZE,
                "include_fields": ["additional_metadata"],
            }
            if filters:
                body["filters"] = filters
            data = self._request("POST", "/context/list", json=body)
            # Knowledge rows come back in "sources", memory rows in "user_memories".
            keys = [k for k in ("sources", "user_memories", "memories") if k in data]
            if not keys:
                raise HydraDBError(f"unexpected /context/list response, keys: {sorted(data)}")
            page_rows = [row for key in keys for row in data.get(key) or []]
            for row in page_rows:
                row_id = row.get("id") or row.get("memory_id")
                if row_id:
                    rows.append({**row, "id": row_id})
            # Stop on the last page, and on an empty page so that a server that
            # ignores "page" cannot keep this loop running.
            if not page_rows or not (data.get("pagination") or {}).get("has_next"):
                return rows
            page += 1

    def list_ids(
        self, kind: str = "knowledge", filters: dict[str, Any] | None = None
    ) -> list[str]:
        """Return the ids of all stored context that match ``filters`` exactly."""
        return [row["id"] for row in self.list_context(kind=kind, filters=filters)]

    def delete(self, ids: list[str], kind: str = "knowledge") -> dict[str, Any]:
        """Delete context by id. Sends batches of at most 100 ids."""
        ids = [i for i in (ids or []) if i]
        if not ids:
            return {"deleted_count": 0, "results": []}
        out: dict[str, Any] = {"deleted_count": 0, "results": []}
        for start in range(0, len(ids), _PAGE_SIZE):
            data = self._request(
                "DELETE",
                "/context",
                json={**self._scope(), "ids": ids[start : start + _PAGE_SIZE], "type": kind},
            )
            out["deleted_count"] += int(data.get("deleted_count") or 0)
            out["results"] += data.get("results") or []
        return out


def _safe_filename(title: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", title).strip("-.")
    return name[:100] or "note"


def _first_present(raw: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if raw.get(key) is not None:
            return raw[key]
    return None


def _to_chunk(raw: dict[str, Any]) -> HydraChunk:
    """Normalise a wire chunk into :class:`HydraChunk`.

    ``chunk_content`` can be the stored source envelope (with internal fields
    such as ``acl_admission_id``) followed by graph enrichment. Recall must
    yield the prose, never the envelope. Memory chunks come back as the text
    that was stored, so they are returned as-is: a message that is JSON stays
    JSON.
    """
    raw_text = raw.get("chunk_content")
    if raw_text is None:
        raw_text = raw.get("text") or raw.get("content") or ""
    if raw.get("source_type") == "memory" and isinstance(raw_text, str):
        text = raw_text
    else:
        text = _extract_text(raw_text)
    return HydraChunk(
        text=text,
        score=_first_present(raw, "relevancy_score", "score", "relevance_score"),
        source_title=raw.get("source_title") or raw.get("title") or "",
        id=raw.get("chunk_uuid") or raw.get("id") or "",
        metadata=raw.get("metadata") or {},
        additional_metadata=raw.get("additional_metadata") or {},
        source_type=raw.get("source_type") or "",
    )


def _extract_text(value: Any) -> str:
    """Unwrap a HydraDB content envelope to its prose, else return as-is.

    Recall can return the stored envelope JSON followed by trailing graph
    enrichment (``"\\n\\nExtra context: ..."``). The envelope is decoded from
    the front with ``raw_decode``, so trailing text does not stop the unwrap.
    The prose is returned with the enrichment appended. An envelope that
    carries internal ``acl_*`` fields is never returned, even with no prose.
    """
    if isinstance(value, dict):
        prose = _prose_from_envelope(value)
        if prose is not None:
            return prose
        return "" if _is_internal_envelope(value) else json.dumps(value)
    if not isinstance(value, str):
        return str(value)
    stripped = value.strip()
    if not stripped.startswith("{"):
        return value
    try:
        obj, end = json.JSONDecoder().raw_decode(stripped)
    except ValueError:
        return value
    trailing = stripped[end:].strip()
    prose = _prose_from_envelope(obj)
    if prose is not None:
        return f"{prose}\n\n{trailing}" if trailing else prose
    if _is_internal_envelope(obj):
        return trailing
    return value


def _is_internal_envelope(obj: Any) -> bool:
    """A stored source record: ``content`` or ``fields`` plus ``acl_*`` keys.

    Literal JSON such as ``{"acl_enabled": false}`` is not a source record.
    """
    return (
        isinstance(obj, dict)
        and ("content" in obj or "fields" in obj)
        and any(str(k).startswith("acl_") for k in obj)
    )


def _prose_from_envelope(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return None
    content = obj.get("content")
    if isinstance(content, dict):
        for key in ("text", "markdown"):
            val = content.get(key)
            if isinstance(val, str) and val.strip():
                return val
    if isinstance(content, str) and content.strip():
        return content
    fields = obj.get("fields")
    if isinstance(fields, dict):
        for key in ("body", "text", "content"):
            val = fields.get(key)
            if isinstance(val, str) and val.strip():
                return val
    top = obj.get("text")
    if isinstance(top, str) and top.strip():
        return top
    return None
