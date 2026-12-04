"""LangChain integration for HydraDB - persistent memory and retrieval."""

from importlib.metadata import PackageNotFoundError, version

from .client import HydraChunk, HydraDBClient, HydraDBError, HydraDBIngestError
from .memory import HydraDBChatMessageHistory
from .retriever import HydraDBRetriever

__all__ = [
    "HydraDBClient",
    "HydraChunk",
    "HydraDBError",
    "HydraDBIngestError",
    "HydraDBRetriever",
    "HydraDBChatMessageHistory",
]

try:
    __version__ = version("langchain-hydradb")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0"
