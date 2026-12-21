# langchain-hydradb

HydraDB integration for [LangChain](https://langchain.com): give your chains and
agents persistent memory and retrieval powered by [HydraDB](https://hydradb.com).

## Install

> **Release status.** This README is for version 0.2.0. Version 0.2.0 is not
> on PyPI yet. `pip install langchain-hydradb` installs 0.1.0, which takes
> `tenant_id` and `sub_tenant_id` and does not accept `database`. With 0.1.0,
> the quick start below fails with `TypeError: HydraDBClient.__init__() got an
> unexpected keyword argument 'database'`. Until 0.2.0 is on PyPI, install from
> GitHub:

```bash
pip install "langchain-hydradb @ git+https://github.com/hydra-db/hydradb-langchain-plugin.git@main"
```

When 0.2.0 is on PyPI, `pip install "langchain-hydradb>=0.2.0"` replaces the
GitHub install.

Install Node.js 22 or later, then install the pinned TypeScript SDK once per user.
The three Python integrations can share this SDK install:

```bash
npm install --prefix "$HOME/.hydradb/python-plugins" --save-exact @hydradb/sdk@2.1.8
```

Version 2.1.8 keeps support for the split-layout `app_knowledge` ingest field.
The Python client uses Node to run the SDK; it does not download dependencies at runtime.

## Prerequisites

- Python >= 3.9
- A HydraDB API key and a database ID ([hydradb.com](https://hydradb.com))
- `langchain-core >= 0.3`

## Quick start

```python
from langchain_hydradb import HydraDBClient, HydraDBRetriever

client = HydraDBClient(api_key="sk_live_...", database="your-database")

# Store a note as knowledge. Ingestion is asynchronous: the note is searchable
# after HydraDB indexes it, usually within seconds.
client.add_text("We deploy on Fridays only.", title="deploy-policy")

# Use HydraDB as a retriever in any chain
retriever = HydraDBRetriever(client=client, kind="knowledge", max_results=6)
docs = retriever.invoke("when do we deploy?")
print(docs[0].page_content)  # "We deploy on Fridays only."
```

`database` was called `tenant_id` before 0.2.0, and `collection` was called
`sub_tenant_id`. The old names still work.

## Chat history

`HydraDBChatMessageHistory` stores each message as one HydraDB memory, tagged
with its `session_id`. A history only reads the messages of its own session.

```python
from langchain_core.messages import AIMessage, HumanMessage
from langchain_hydradb import HydraDBChatMessageHistory

history = HydraDBChatMessageHistory(client, session_id="user-42:chat-7")
history.add_messages([HumanMessage("My favourite colour is teal"), AIMessage("Noted.")])

# Later (after indexing), in any process:
history.messages   # [HumanMessage("My favourite colour is teal"), AIMessage("Noted.")]
history.clear()    # deletes the stored messages of this session
```

How it works:

- Each message is stored with `additional_metadata = {"session_id", "role", "seq"}`.
- `messages` sends `/query` with
  `metadata_filters = {"additional_metadata": {"session_id": ...}}`, so the API
  returns only this session. The client checks the `session_id` of each row again
  and drops any row from another session.
- `messages` returns up to `max_results` (default 20) messages of the
  session, oldest first. HydraDB ranks recent messages first. It is not a full
  transcript.
- Only text content is stored.
- `infer=False` (the default) stores each message as written. With `infer=True`
  HydraDB stores the facts it extracts from each message.
- `clear()` deletes every message that HydraDB has indexed for the session. It
  checks the `session_id` of each row before it deletes it. A message written in
  the last few seconds can still be queued, and is then not deleted.
- `session_id` is a scope, not a security boundary. Anyone with the API key can
  read any session. A `HydraDBRetriever` with `kind="memory"` or `"both"` on
  the same database and collection returns chat messages of every session. If
  end users must never share a query, give each user their own `collection`
  (or database).

### With LangChain 1.x

LangChain 1.x deprecates `RunnableWithMessageHistory`. You can call the history
directly around your model or agent:

```python
history = HydraDBChatMessageHistory(client, session_id=session_id)
reply = model.invoke([*history.messages, HumanMessage(user_input)])
history.add_messages([HumanMessage(user_input), reply])
```

`RunnableWithMessageHistory` still works with this class on LangChain 0.3 and
1.x, but 1.x prints a `LangChainDeprecationWarning`:

```python
from langchain_core.runnables.history import RunnableWithMessageHistory

chain_with_memory = RunnableWithMessageHistory(
    chain,
    lambda session_id: HydraDBChatMessageHistory(client, session_id),
    input_messages_key="input",
    history_messages_key="history",
)
```

## What's included

| Class | Role |
|---|---|
| `HydraDBClient` | Python adapter for query, ingest, list, and delete via the HydraDB TypeScript SDK |
| `HydraDBRetriever` | `BaseRetriever` over knowledge, memory, or both |
| `HydraDBChatMessageHistory` | `BaseChatMessageHistory` scoped to `session_id`, stored as memories |

### Client methods

| Method | What it does |
|---|---|
| `query(query, kind="knowledge", ..., metadata_filters=None)` | Recall. `kind` is `"knowledge"`, `"memory"` or `"all"`. Returns `HydraChunk` objects with plain `text`. |
| `add_text(text, title=None, metadata=None, source_id=None, additional_metadata=None)` | Stores text as a knowledge document (a `.txt` file in `documents`). |
| `add_memory(text=None, *, user_assistant_pairs=None, infer=True, ...)` | Stores one memory. |
| `add_memories(items)` | Stores many memory items in one request. |
| `add_conversation(user, assistant, infer=True)` | Stores one user/assistant turn as a memory. |
| `add_knowledge(items)` | Stores app-source items (`app_knowledge`). The API accepts this field, but it is not in the v2 OpenAPI spec. Use `add_text` for plain text. |
| `list_context(kind="knowledge", filters=None)`, `list_ids(...)` | Return the stored rows (or their ids) that match `filters` exactly. |
| `delete(ids, kind="knowledge")` | Deletes context by id. |

### Retriever

- `kind="knowledge"` (default), `"memory"`, or `"both"` (one query over both
  stores, API `type="all"`).
- Each document's `metadata["source"]` is `"knowledge"` or `"memory"`, and
  `metadata["score"]` is the relevance score when the API returns one.
- `metadata_filters` is passed to the query as is.

## Notes

- Recall returns the stored text only. When HydraDB adds graph context to a
  chunk, the text ends with `Extra context: ...`.
- All request failures raise `HydraDBError`: SDK and network errors, HTTP errors and
  API error envelopes. The client does not retry. Retry on `HydraDBError` in your
  code if you need it.
- An ingest that HydraDB accepts but where it rejects one or more items raises
  `HydraDBIngestError` (a `HydraDBError`). The other items are queued, so do not
  resend the whole batch (for example a chat history `add_messages` call): that
  stores the queued messages twice. `err.ack["results"]` has one entry per item,
  in request order, and `err.failed_ids` lists the rejected ids.
- The client runs the HydraDB TypeScript SDK with Node.js (see Install). It no
  longer takes a `requests.Session`; `base_url` and `timeout` still work.

## Changes in 0.2.0 (not on PyPI yet)

- Chat history is scoped to `session_id` (it was not; see
  [issue 2](https://github.com/hydra-db/hydradb-langchain-plugin/issues/2)).
  History written by 0.1.x has no session tag, so 0.2.0 does not read it.
- Recall returns the text, not the stored JSON envelope.
- `add_text` uploads a text document; `add_conversation` stores a memory.
- `query()` defaults to `kind="knowledge"`. `kind="both"` sends one query.
- A relevance score of `0.0` is kept
  ([issue 1](https://github.com/hydra-db/hydradb-langchain-plugin/issues/1)).
- Requests use `database`/`collection`; network errors raise `HydraDBError`.
- Calls go through the HydraDB TypeScript SDK. Install Node.js 22 or later and
  `@hydradb/sdk@2.1.8` first (see Install).

## Test

Install the SDK as described above before running the loopback tests.

```bash
pip install -e ".[test]"
pytest
```

## Release

Push a tag `v<version>` that matches `version` in `pyproject.toml`. The
`Publish to PyPI` workflow runs the tests, builds the package, runs
`twine check`, and uploads it with the `PYPI_TOKEN` secret. It stops if the
secret is missing or the version is already on PyPI.

## License

Apache-2.0 - Copyright (c) 2026 HydraDB
