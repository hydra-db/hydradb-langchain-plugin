"""Offline tests: verify wire format and mapping through the SDK against a loopback server."""

import json

import pytest

from langchain_hydradb import HydraDBClient, HydraDBError, HydraDBRetriever


def _client(httpserver):
    return HydraDBClient(api_key="test-key", tenant_id="test_beam", sub_tenant_id="team", base_url=httpserver.url_for(""))


def test_query_builds_body_and_normalises_chunks(httpserver):
    httpserver.expect_request(
        "/query", method="POST", headers={"Authorization": "Bearer test-key", "API-Version": "2"}
    ).respond_with_json(
        {
            "success": True,
            "data": {
                "chunks": [
                    {
                        "chunk_uuid": "c1",
                        "chunk_content": "we deploy on Fridays",
                        "source_title": "CLAUDE.md",
                        "score": 0.91,
                    }
                ]
            },
            "error": None,
        },
        status=200,
    )
    chunks = _client(httpserver).query("deploy?", kind="memory", max_results=3)
    assert len(chunks) == 1
    assert chunks[0].text == "we deploy on Fridays"
    assert chunks[0].id == "c1"
    assert chunks[0].source_title == "CLAUDE.md"

    sent = json.loads(httpserver.log[0][0].get_data())
    assert sent["tenant_id"] == "test_beam"
    assert sent["sub_tenant_id"] == "team"
    assert sent["type"] == "memory"
    assert sent["max_results"] == 3


def test_query_unwraps_content_envelope(httpserver):
    envelope = json.dumps(
        {"id": "s1", "title": "int-check", "content": {"text": "the prose", "html_base64": ""}}
    )
    httpserver.expect_request("/query", method="POST").respond_with_json(
        {
            "success": True,
            "data": {"chunks": [{"chunk_uuid": "s1_c0", "chunk_content": envelope, "relevancy_score": 0.7}]},
            "error": None,
        },
        status=200,
    )
    chunks = _client(httpserver).query("q", kind="knowledge")
    assert chunks[0].text == "the prose"
    assert "html_base64" not in chunks[0].text
    assert chunks[0].score == 0.7


def test_query_passes_through_non_json_content(httpserver):
    httpserver.expect_request("/query", method="POST").respond_with_json(
        {
            "success": True,
            "data": {"chunks": [{"chunk_uuid": "x", "chunk_content": '{"content": not json'}]},
            "error": None,
        },
        status=200,
    )
    assert _client(httpserver).query("q")[0].text == '{"content": not json'


def test_retriever_returns_documents_for_both_kinds(httpserver):
    for kind in ("memory", "knowledge"):
        httpserver.expect_ordered_request(
            "/query",
            method="POST",
            json={
                "tenant_id": "test_beam",
                "sub_tenant_id": "team",
                "query": "q",
                "type": kind,
                "mode": "fast",
                "max_results": 2,
                "alpha": 0.8,
                "recency_bias": 0.0,
                "graph_context": True,
            },
        ).respond_with_json(
            {
                "success": True,
                "data": {"chunks": [{"chunk_content": "x", "chunk_uuid": "i"}]},
                "error": None,
            },
            status=200,
        )
    retriever = HydraDBRetriever(client=_client(httpserver), kind="both", max_results=2)
    docs = retriever.invoke("q")
    assert len(docs) == 2
    assert {d.metadata["source"] for d in docs} == {"memory", "knowledge"}


def test_add_text_posts_app_knowledge_to_context_ingest(httpserver):
    httpserver.expect_request("/context/ingest", method="POST").respond_with_json(
        {"success": True, "data": {"success_count": 1}, "error": None},
        status=200,
    )
    out = _client(httpserver).add_text("remember pnpm", infer=False, title="pref")
    assert out == {"success_count": 1}
    body = httpserver.log[0][0].get_data()
    assert b"app_knowledge" in body
    assert b"memories" not in body
    assert b'name="database"' in body and b"test_beam" in body
    assert b'name="collection"' in body and b"team" in body


def test_delete_uses_delete_context_with_body(httpserver):
    httpserver.expect_request("/context", method="DELETE").respond_with_json(
        {"success": True, "data": {"deleted_count": 1}, "error": None},
        status=200,
    )
    out = _client(httpserver).delete(["src-1"], kind="knowledge")
    assert out == {"deleted_count": 1}
    sent = json.loads(httpserver.log[0][0].get_data())
    assert sent["ids"] == ["src-1"]
    assert sent["tenant_id"] == "test_beam"
    assert sent["sub_tenant_id"] == "team"
    assert sent["type"] == "knowledge"


@pytest.mark.parametrize("status", [200, 400, 503])
def test_sdk_errors_keep_the_plugin_error_type_and_redact_the_key(httpserver, status):
    httpserver.expect_oneshot_request("/query", method="POST").respond_with_json(
        {"success": False, "error": {"code": "ERROR", "message": "rejected test-key"}},
        status=status,
    )
    with pytest.raises(HydraDBError, match=r"ERROR: rejected \[redacted\]"):
        _client(httpserver).query("q")
    assert len(httpserver.log) == 1


def test_incompatible_sdk_version_reports_install_command(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    sdk = tmp_path / ".hydradb" / "python-plugins" / "node_modules" / "@hydradb" / "sdk"
    sdk.mkdir(parents=True)
    (sdk / "package.json").write_text('{"version":"2.1.9"}', encoding="utf-8")
    with pytest.raises(HydraDBError, match=r"npm install .* @hydradb/sdk@2\.1\.8"):
        HydraDBClient(api_key="test-key", tenant_id="test_beam")
