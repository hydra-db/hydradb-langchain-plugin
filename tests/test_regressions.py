"""Regression tests for OSS-75 (envelope leak), OSS-78 (session leak) and issue 1.

The fake server below keeps what the client writes and answers ``/query`` the way
the production API does: it applies ``metadata_filters.additional_metadata`` and
returns every stored row when the request carries no filter.
"""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from langchain_hydradb import (
    HydraDBChatMessageHistory,
    HydraDBClient,
    HydraDBError,
    HydraDBIngestError,
    HydraDBRetriever,
)
from langchain_hydradb.client import _extract_text, _to_chunk
from werkzeug import Response

# A real production chunk shape: the stored envelope, then graph enrichment.
ENVELOPE = json.dumps(
    {
        "acl_revision_captured": True,
        "acl_source_deployment_id": "free",
        "acl_admission_id": "afaf58b404b28e663e398f8b1aa6143a",
        "acl_snapshot_signature": "27e8fdf44012a844",
        "id": "note-1",
        "title": "deploy-note",
        "content": {"text": "We deploy on Fridays only.", "html_base64": "", "markdown": ""},
        "tenant_metadata": {},
        "infer": True,
        "acl": [],
    },
    separators=(",", ":"),
)
ENRICHED = ENVELOPE + "\n\nExtra context: Deployments happen only on Fridays."


@pytest.fixture
def client(httpserver):
    return HydraDBClient(api_key="test-key", tenant_id="test_db", base_url=httpserver.url_for(""))


def _ok(data):
    return Response(
        json.dumps({"success": True, "data": data, "error": None}), content_type="application/json"
    )


def _reply(httpserver, path, method, data):
    httpserver.expect_request(path, method=method).respond_with_json(
        {"success": True, "data": data, "error": None}
    )


def _sent(httpserver, path):
    return [json.loads(r.get_data()) for r, _ in httpserver.log if r.path == path]


# --- OSS-75: recall must return the text, never the stored envelope ----------


def test_envelope_with_graph_enrichment_returns_text():
    text = _extract_text(ENRICHED)
    assert text == "We deploy on Fridays only.\n\nExtra context: Deployments happen only on Fridays."
    assert "acl_" not in text


def test_plain_envelope_returns_text():
    assert _extract_text(ENVELOPE) == "We deploy on Fridays only."


def test_envelope_without_prose_never_leaks_acl_fields():
    empty = json.dumps({"acl_admission_id": "x", "content": {"text": ""}}) + "\n\nExtra context: e"
    assert _extract_text(empty) == "Extra context: e"
    assert _extract_text(json.dumps({"acl_admission_id": "x", "content": {}})) == ""


def test_app_source_fields_body_is_unwrapped():
    raw = json.dumps({"acl_admission_id": "x", "kind": "message", "fields": {"body": "hello"}})
    assert _extract_text(raw) == "hello"


def test_plain_text_and_json_lookalikes_pass_through():
    assert _extract_text("We deploy on Fridays") == "We deploy on Fridays"
    assert _extract_text('{"content": not json') == '{"content": not json'
    assert _extract_text('{"a": 1}') == '{"a": 1}'


def test_query_returns_clean_text_for_enriched_chunk(httpserver, client):
    _reply(httpserver, "/query", "POST", {"chunks": [{"chunk_uuid": "c", "chunk_content": ENRICHED}]})
    docs = HydraDBRetriever(client=client).invoke("when do we deploy?")
    assert docs[0].page_content.startswith("We deploy on Fridays only.")
    assert "acl_" not in docs[0].page_content


# --- issue 1: a score of 0.0 is a real score ----------------------------------


def test_zero_score_is_kept():
    assert _to_chunk({"chunk_content": "x", "relevancy_score": 0.0}).score == 0.0
    assert _to_chunk({"chunk_content": "x", "relevancy_score": 0.0, "score": 0.5}).score == 0.0


# --- OSS-78: chat history is scoped to session_id ------------------------------


class FakeServer:
    """In-memory stand-in for /context/ingest, /query, /context/list, DELETE /context."""

    def __init__(self):
        self.rows = []  # dicts: id, type, text, additional_metadata
        self.queries = []

    def install(self, httpserver):
        httpserver.expect_request("/context/ingest", method="POST").respond_with_handler(self._ingest)
        httpserver.expect_request("/query", method="POST").respond_with_handler(self._query)
        httpserver.expect_request("/context/list", method="POST").respond_with_handler(self._list)
        httpserver.expect_request("/context", method="DELETE").respond_with_handler(self._delete)

    def _ingest(self, request):
        fields = request.form
        kind = fields.get("type", "knowledge")
        items = []
        if "memories" in fields:
            items = json.loads(fields["memories"])
        if "app_knowledge" in fields:
            items = json.loads(fields["app_knowledge"])
        for i, item in enumerate(items):
            if "user_assistant_pairs" in item:
                text = "\n".join(
                    f"User: {p['user']}\nAssistant: {p['assistant']}" for p in item["user_assistant_pairs"]
                )
            else:
                text = item.get("text") or (item.get("content") or {}).get("text", "")
            self.rows.append(
                {
                    "id": item.get("id") or f"auto-{len(self.rows)}-{i}",
                    "type": kind,
                    "text": text,
                    "additional_metadata": item.get("additional_metadata") or {},
                }
            )
        return _ok({"success_count": len(items), "failed_count": 0})

    def _matches(self, row, filt):
        want = (filt or {}).get("additional_metadata") or {}
        return all(row["additional_metadata"].get(k) == v for k, v in want.items())

    def _query(self, request):
        body = json.loads(request.get_data())
        self.queries.append(body)
        kind = body.get("type", "knowledge")
        hits = [
            r
            for r in self.rows
            if (kind == "all" or r["type"] == kind) and self._matches(r, body.get("metadata_filters"))
        ]
        chunks = [
            {
                "chunk_uuid": f"{r['id']}_chunk_0000",
                "id": r["id"],
                "chunk_content": r["text"],
                "source_type": "memory" if r["type"] == "memory" else "document",
                "additional_metadata": r["additional_metadata"],
                "relevancy_score": 0.5,
            }
            for r in reversed(hits)  # newest first, like a recency-ranked result
        ]
        return _ok({"chunks": chunks[: body.get("max_results", 10)]})

    def _list(self, request):
        body = json.loads(request.get_data())
        kind = body.get("type", "knowledge")
        id_key = "memory_id" if kind == "memory" else "id"
        hits = [
            {id_key: r["id"], "additional_metadata": r["additional_metadata"]}
            for r in self.rows
            if r["type"] == kind and self._matches(r, body.get("filters"))
        ]
        size = body.get("page_size", 50)
        page = body.get("page", 1)
        part = hits[(page - 1) * size : page * size]
        # Production shape: memory rows are in "user_memories" with "memory_id".
        rows_key = "user_memories" if kind == "memory" else "sources"
        return _ok({rows_key: part, "pagination": {"has_next": page * size < len(hits)}})

    def _delete(self, request):
        body = json.loads(request.get_data())
        ids = set(body["ids"])
        results = [{"id": i, "deleted": any(r["id"] == i for r in self.rows)} for i in body["ids"]]
        self.rows = [r for r in self.rows if r["id"] not in ids]
        return _ok({"deleted_count": sum(x["deleted"] for x in results), "results": results})


@pytest.fixture
def server(httpserver):
    fake = FakeServer()
    fake.install(httpserver)
    return fake


def test_two_sessions_do_not_see_each_other(server, client):
    alice = HydraDBChatMessageHistory(client, session_id="alice")
    bob = HydraDBChatMessageHistory(client, session_id="bob")
    alice.add_messages([HumanMessage("My favourite colour is teal"), AIMessage("Noted.")])
    bob.add_messages([HumanMessage("I like green tea"), AIMessage("Sure.")])

    alice_text = " ".join(m.content for m in alice.messages)
    bob_text = " ".join(m.content for m in bob.messages)
    assert "teal" in alice_text and "green tea" not in alice_text
    assert "green tea" in bob_text and "teal" not in bob_text
    assert HydraDBChatMessageHistory(client, session_id="carol").messages == []


def test_history_reads_send_the_session_filter(server, client):
    HydraDBChatMessageHistory(client, session_id="s1").messages
    [sent] = server.queries
    assert sent["type"] == "memory"
    assert sent["metadata_filters"] == {"additional_metadata": {"session_id": "s1"}}


def test_history_keeps_order_roles_and_consecutive_messages(server, client):
    history = HydraDBChatMessageHistory(client, session_id="s1")
    history.add_messages(
        [
            SystemMessage("be brief"),
            HumanMessage("first"),
            HumanMessage("second"),
            AIMessage("reply"),
        ]
    )
    msgs = history.messages
    assert [type(m) for m in msgs] == [SystemMessage, HumanMessage, HumanMessage, AIMessage]
    assert [m.content for m in msgs] == ["be brief", "first", "second", "reply"]


def test_history_drops_rows_from_other_sessions_even_if_server_returns_them(httpserver, client):
    """Defense in depth: never show a row whose session_id is not ours."""
    _reply(
        httpserver,
        "/query",
        "POST",
        {
            "chunks": [
                {"chunk_content": "mine", "additional_metadata": {"session_id": "a", "role": "human", "seq": 1}},
                {"chunk_content": "theirs", "additional_metadata": {"session_id": "b", "role": "human", "seq": 2}},
                {"chunk_content": "untagged", "additional_metadata": {}},
            ]
        },
    )
    msgs = HydraDBChatMessageHistory(client, session_id="a").messages
    assert [m.content for m in msgs] == ["mine"]


def test_history_writes_v2_memory_shape_with_session(server, client):
    HydraDBChatMessageHistory(client, session_id="s9").add_message(HumanMessage("hi"))
    row = server.rows[0]
    assert row["type"] == "memory"
    assert row["additional_metadata"]["session_id"] == "s9"
    assert row["additional_metadata"]["role"] == "human"


def test_clear_deletes_only_this_session(server, client):
    a = HydraDBChatMessageHistory(client, session_id="a")
    b = HydraDBChatMessageHistory(client, session_id="b")
    for i in range(3):
        a.add_message(HumanMessage(f"a{i}"))
    b.add_message(HumanMessage("b0"))
    a.clear()
    assert a.messages == []
    assert [m.content for m in b.messages] == ["b0"]


def test_empty_session_id_is_rejected(client):
    with pytest.raises(ValueError):
        HydraDBChatMessageHistory(client, session_id="")


# --- request errors are HydraDBError ------------------------------------------


def test_network_errors_are_wrapped():
    # Port 9 (discard) on loopback: nothing listens, so the connection fails.
    unreachable = HydraDBClient(api_key="test-key", tenant_id="test_db", base_url="http://127.0.0.1:9", timeout=5)
    with pytest.raises(HydraDBError):
        unreachable.query("x")


def test_list_ids_fails_loudly_on_unknown_shape(httpserver, client):
    _reply(httpserver, "/context/list", "POST", {"rows": []})
    with pytest.raises(HydraDBError):
        client.list_ids(kind="memory")


def test_list_sends_the_filter_and_paging(httpserver, client):
    _reply(httpserver, "/context/list", "POST", {"user_memories": [], "pagination": {"has_next": False}})
    client.list_ids(kind="memory", filters={"additional_metadata": {"session_id": "a"}})
    [sent] = _sent(httpserver, "/context/list")
    assert sent["filters"] == {"additional_metadata": {"session_id": "a"}}
    assert (sent["type"], sent["page"], sent["page_size"]) == ("memory", 1, 100)
    assert sent["database"] == "test_db"


def test_clear_raises_when_a_delete_fails(httpserver, client):
    _reply(
        httpserver,
        "/context/list",
        "POST",
        {"user_memories": [{"memory_id": "m1", "additional_metadata": {"session_id": "a"}}]},
    )
    _reply(httpserver, "/context", "DELETE", {"deleted_count": 0, "results": [{"id": "m1", "deleted": False}]})
    with pytest.raises(HydraDBError):
        HydraDBChatMessageHistory(client, session_id="a").clear()


def test_clear_never_deletes_rows_of_another_session(httpserver, client):
    """If the list filter is ignored, clear() must still delete only its own rows."""
    _reply(
        httpserver,
        "/context/list",
        "POST",
        {
            "user_memories": [
                {"memory_id": "mine", "additional_metadata": {"session_id": "a"}},
                {"memory_id": "theirs", "additional_metadata": {"session_id": "b"}},
                {"memory_id": "untagged", "additional_metadata": {}},
            ],
            "pagination": {"has_next": False},
        },
    )
    _reply(httpserver, "/context", "DELETE", {"deleted_count": 1, "results": [{"id": "mine", "deleted": True}]})
    HydraDBChatMessageHistory(client, session_id="a").clear()
    [sent] = _sent(httpserver, "/context")
    assert sent["ids"] == ["mine"]
    assert sent["type"] == "memory"


def test_list_stops_on_empty_page_even_if_has_next(httpserver, client):
    _reply(httpserver, "/context/list", "POST", {"user_memories": [], "pagination": {"has_next": True}})
    assert client.list_ids(kind="memory") == []
    assert len(httpserver.log) == 1


def test_list_content_without_text_is_kept():
    from langchain_hydradb.memory import _content_str

    assert _content_str(HumanMessage(content=[{"type": "text", "text": "hi"}, {"type": "image_url"}])) == "hi"
    assert "image_url" in _content_str(HumanMessage(content=[{"type": "image_url", "image_url": {"url": "x"}}]))


# --- bot review round 1: rejected writes, literal JSON, kind="both" ------------


def test_history_raises_when_ingest_rejects_a_message(httpserver, client):
    """An accepted request can still report failed items; never drop them silently."""
    _reply(
        httpserver,
        "/context/ingest",
        "POST",
        {
            "success_count": 1,
            "failed_count": 1,
            "results": [
                {"id": "lc-1", "status": "queued", "error": None},
                {"id": "lc-2", "status": "failed", "error": "too large", "error_code": "INVALID_INPUT"},
            ],
        },
    )
    with pytest.raises(HydraDBIngestError, match="lc-2") as err:
        HydraDBChatMessageHistory(client, session_id="a").add_messages([HumanMessage("one"), HumanMessage("two")])
    # Callers can tell what was queued, so they need not resend the whole batch.
    assert isinstance(err.value, HydraDBError)
    assert err.value.failed_ids == ["lc-2"]
    assert [r["status"] for r in err.value.ack["results"]] == ["queued", "failed"]


def test_add_text_raises_when_ingest_reports_a_failure(httpserver, client):
    _reply(httpserver, "/context/ingest", "POST", {"success_count": 0, "failed_count": 1, "results": []})
    with pytest.raises(HydraDBIngestError):
        client.add_text("hello")


def test_history_keeps_literal_json_messages(server, client):
    """Memories come back verbatim; a message that is JSON must not be unwrapped or dropped."""
    history = HydraDBChatMessageHistory(client, session_id="s1")
    literal = ['{"acl_enabled":false,"reason":"draft"}', '{"text":"inner","note":"outer"}']
    history.add_messages([HumanMessage(literal[0]), AIMessage(literal[1])])
    assert [m.content for m in history.messages] == literal


def test_literal_json_with_acl_key_is_not_an_envelope():
    """Only a source record (content or fields) with acl_* keys is internal."""
    assert _extract_text('{"acl_enabled":false,"reason":"draft"}') == '{"acl_enabled":false,"reason":"draft"}'
    assert _to_chunk({"chunk_content": '{"text":"x","n":1}', "source_type": "memory"}).text == '{"text":"x","n":1}'


def test_client_query_maps_both_to_all(httpserver, client):
    _reply(httpserver, "/query", "POST", {"chunks": []})
    client.query("q", kind="both")
    assert _sent(httpserver, "/query")[0]["type"] == "all"
