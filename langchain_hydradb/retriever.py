"""LangChain retriever backed by HydraDB recall."""

from __future__ import annotations

from typing import Any, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, field_validator

from .client import HydraDBClient

# Public kind -> API "type". "both" is the 0.1.x name for "all".
_KINDS = {"knowledge": "knowledge", "memory": "memory", "both": "all", "all": "all"}


class HydraDBRetriever(BaseRetriever):
    """Retrieve documents from HydraDB knowledge, memory, or both.

    Example::

        retriever = HydraDBRetriever(
            client=HydraDBClient(api_key=..., database=...),
            kind="both",
            max_results=6,
        )
        docs = retriever.invoke("what did we decide about auth?")

    ``kind="both"`` sends one query over both stores (API ``type="all"``).
    Each document's ``metadata["source"]`` is ``"knowledge"`` or ``"memory"``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: HydraDBClient
    kind: str = "knowledge"
    max_results: int = 6
    mode: str = "fast"
    graph_context: bool = True
    metadata_filters: Optional[dict[str, Any]] = None

    @field_validator("kind")
    @classmethod
    def _check_kind(cls, value: str) -> str:
        if value not in _KINDS:
            raise ValueError(f"kind must be one of {sorted(_KINDS)}, not {value!r}")
        return value

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        api_type = _KINDS[self.kind]
        chunks = self.client.query(
            query,
            kind=api_type,
            mode=self.mode,
            max_results=self.max_results,
            graph_context=self.graph_context,
            metadata_filters=self.metadata_filters,
        )
        docs: list[Document] = []
        for chunk in chunks:
            if api_type == "all":
                source = "memory" if chunk.source_type == "memory" else "knowledge"
            else:
                source = api_type
            metadata: dict[str, Any] = {
                **chunk.additional_metadata,
                **chunk.metadata,
                "source": source,
                "source_title": chunk.source_title,
                "id": chunk.id,
            }
            if chunk.score is not None:
                metadata["score"] = chunk.score
            docs.append(Document(page_content=chunk.text, metadata=metadata))
        return docs
