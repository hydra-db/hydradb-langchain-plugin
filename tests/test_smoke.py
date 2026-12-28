"""Offline tests: verify wire format and mapping through the SDK against a loopback server."""

import json

import pytest

from langchain_hydradb import HydraDBClient, HydraDBError, HydraDBRetriever


def _client(httpserver):
    return HydraDBClient(
        api_key="test-key", tenant_id="test_beam", sub_tenant_id="team", base_url=httpserver.url_for("")
    )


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
    assert sent["database"] == "test_beam"
    assert sent["collection"] == "team"
    assert "tenant_id" not in sent and "sub_tenant_id" not in sent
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


def test_retriever_both_sends_one_query_over_all_stores(httpserver):
    httpserver.expect_request("/query", method="POST").respond_with_json(
        {
            "success": True,
            "data": {
                "chunks": [
                    {"chunk_content": "m", "chunk_uuid": "i", "source_type": "memory"},
                    {"chunk_content": "k", "chunk_uuid": "j", "source_type": "document"},
                ]
            },
            "error": None,
        },
        status=200,
    )
    retriever = HydraDBRetriever(client=_client(httpserver), kind="both", max_results=2)
    docs = retriever.invoke("q")
    assert len(httpserver.log) == 1
    assert json.loads(httpserver.log[0][0].get_data())["type"] == "all"
    assert [d.metadata["source"] for d in docs] == ["memory", "knowledge"]


def test_add_text_uploads_a_text_document(httpserver):
    httpserver.expect_request("/context/ingest", method="POST").respond_with_json(
        {"success": True, "data": {"success_count": 1}, "error": None},
        status=200,
    )
    out = _client(httpserver).add_text("remember pnpm", title="pref", source_id="src-1")
    assert out == {"success_count": 1}
    request = httpserver.log[0][0]
    assert request.form["database"] == "test_beam"
    assert request.form["collection"] == "team"
    assert request.form["type"] == "knowledge"
    assert json.loads(request.form["document_metadata"]) == [{"id": "src-1"}]
    assert "app_knowledge" not in request.form
    upload = request.files["documents"]
    assert upload.filename == "pref.txt"
    assert upload.read() == b"remember pnpm"


def test_add_conversation_writes_a_memory_pair(httpserver):
    httpserver.expect_request("/context/ingest", method="POST").respond_with_json(
        {"success": True, "data": {"success_count": 1}, "error": None}
    )
    _client(httpserver).add_conversation("hi", "hello", infer=False)
    form = httpserver.log[0][0].form
    assert form["type"] == "memory"
    [item] = json.loads(form["memories"])
    assert item["user_assistant_pairs"] == [{"user": "hi", "assistant": "hello"}]
    assert item["infer"] is False


def test_delete_uses_delete_context_with_body(httpserver):
    httpserver.expect_request("/context", method="DELETE").respond_with_json(
        {"success": True, "data": {"deleted_count": 1}, "error": None},
        status=200,
    )
    out = _client(httpserver).delete(["src-1"], kind="knowledge")
    assert out["deleted_count"] == 1
    sent = json.loads(httpserver.log[0][0].get_data())
    assert sent["ids"] == ["src-1"]
    assert sent["database"] == "test_beam"
    assert sent["collection"] == "team"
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
    with pytest.raises(HydraDBError, match=r"npm install .* @hydradb/sdk@2\.1\.11"):
        HydraDBClient(api_key="test-key", tenant_id="test_beam")


def test_database_and_collection_names():
    c = HydraDBClient(api_key="k", database="db1", collection="team")
    assert (c.database, c.collection, c.tenant_id, c.sub_tenant_id) == ("db1", "team", "db1", "team")
    assert c._scope() == {"database": "db1", "collection": "team"}
    with pytest.raises(ValueError):
        HydraDBClient(api_key="k", tenant_id="a", database="b")
    with pytest.raises(ValueError):
        HydraDBClient(api_key="k")


def test_version_comes_from_package_metadata():
    from importlib.metadata import version

    import langchain_hydradb

    assert langchain_hydradb.__version__ == version("langchain-hydradb")


def test_every_request_names_the_plugin_and_its_version(httpserver):
    from importlib.metadata import version

    httpserver.expect_request("/query", method="POST").respond_with_json(
        {"success": True, "data": {"chunks": []}, "error": None}
    )
    httpserver.expect_request("/context/ingest", method="POST").respond_with_json(
        {"success": True, "data": {"success_count": 1}, "error": None}
    )
    client = _client(httpserver)
    client.query("q")
    client.add_text("remember pnpm", title="pref")
    expected = f"hydradb-langchain-plugin/{version('langchain-hydradb')}"
    assert [request.headers.get("X-HydraDB-Client") for request, _ in httpserver.log] == [expected, expected]


@pytest.mark.parametrize(
    ("sdk_version", "supported"),
    [("2.1.8", True), ("2.1.11", True), ("2.2.0", True), ("2.10.0", True)]
    + [(v, False) for v in ("2.1.7", "2.1.9", "2.1.10", "3.0.0", "2.2.0-beta.1", None)],
)
def test_supported_sdk_versions(sdk_version, supported):
    from langchain_hydradb.client import _sdk_supported

    assert _sdk_supported(sdk_version) is supported
