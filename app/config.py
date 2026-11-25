"""
Shared configuration and connection factories. Owner: Platform.

Everyone gets connections from HERE instead of reading environment variables
directly, so the whole team uses the same settings:

    from app.config import get_chat_model, get_embeddings, get_neo4j_driver, get_pg_connection
    from app.config import get_chroma_client, get_checkpointer, EXTERNAL_INFO_URL

Values come from .env (see .env.example). LangSmith tracing turns on automatically
when LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:  # types only: the real imports stay inside the functions (fast start)
    import psycopg
    from chromadb.api import ClientAPI
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models import BaseChatModel
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from neo4j import Driver

load_dotenv()


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Missing environment variable {name}. "
            "Copy .env.example to .env and fill it in (values on Discord)."
        )
    return value


# --- Databases --------------------------------------------------------------

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://supplyguard:supplyguard@localhost:5432/supplyguard"
)
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "supplyguard123")
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8001"))
EXTERNAL_INFO_URL = os.getenv("EXTERNAL_INFO_URL", "http://localhost:8099")
MCP_EXTERNAL_INFO_URL = os.getenv("MCP_EXTERNAL_INFO_URL", "http://localhost:8100/mcp")
MCP_PROCUREMENT_URL = os.getenv("MCP_PROCUREMENT_URL", "http://localhost:8101/mcp")


def sqlalchemy_url() -> str:
    """DATABASE_URL in the form langchain-postgres (PGVector) expects."""
    return DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)


def get_pg_connection() -> psycopg.Connection:
    """New psycopg connection (autocommit). Use it with `with get_pg_connection() as conn:`."""
    import psycopg

    return psycopg.connect(DATABASE_URL, autocommit=True)


@lru_cache
def get_neo4j_driver() -> Driver:
    """Shared Neo4j driver (one per process)."""
    from neo4j import GraphDatabase

    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


@lru_cache
def get_chroma_client() -> ClientAPI:
    """Shared ChromaDB HTTP client (one per process): the second vector index (retrieval
    experiments and the hybrid path). Same server version as the chromadb client in uv.lock."""
    import chromadb

    return chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)


# --- Language model (Azure OpenAI) --------------------------------------------


@lru_cache
def get_chat_model(temperature: float = 0.0, max_retries: int | None = None) -> BaseChatModel:
    """The ONE chat model of the project (Azure OpenAI; the deployment comes from .env, so the
    model is configurable without code changes: AZURE_OPENAI_CHAT_DEPLOYMENT).

    max_retries: retries inside the openai client. None keeps the SDK default (2). Pass 0 when
    the caller already retries with .with_retry(...), so retries happen in ONE layer only.
    """
    from langchain_openai import AzureChatOpenAI

    return AzureChatOpenAI(
        azure_endpoint=_require("AZURE_OPENAI_ENDPOINT"),
        api_key=_require("AZURE_OPENAI_API_KEY"),
        api_version=_require("AZURE_OPENAI_API_VERSION"),
        azure_deployment=_require("AZURE_OPENAI_CHAT_DEPLOYMENT"),
        temperature=temperature,
        max_retries=max_retries,
    )


@lru_cache
def get_embeddings() -> Embeddings:
    """Embedding model for pgvector and ChromaDB (the same one, so benchmarks compare stores).

    Uses AZURE_EMBEDDING_ENDPOINT / AZURE_EMBEDDING_API_KEY if set
    (separate embedding resource), otherwise falls back to the chat ones.
    """
    from langchain_openai import AzureOpenAIEmbeddings

    # mypy does not see these pydantic aliases (azure_deployment -> deployment, ...),
    # which are valid at runtime: hence the ignore on the next line.
    return AzureOpenAIEmbeddings(  # type: ignore[call-arg]
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT") or _require("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY") or _require("AZURE_OPENAI_API_KEY"),
        api_version=_require("AZURE_OPENAI_API_VERSION"),
        azure_deployment=_require("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
    )


# --- LangGraph checkpoints (PostgreSQL) -----------------------------------------
#
# The graph pauses (interrupt) for clarification and approval. The checkpointer stores
# that pause in Postgres, so the conversation survives a restart of the app (the demo).


def checkpoint_serializer() -> JsonPlusSerializer:
    """Allow our own types (app.contracts) inside checkpoints.

    Without this LangGraph logs "Deserializing unregistered type app.contracts... will be
    blocked in a future version": a later LangGraph would refuse to resume our graph.
    """
    import inspect
    from enum import Enum

    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from pydantic import BaseModel

    from app import contracts

    ours = [
        ("app.contracts", name)
        for name, obj in vars(contracts).items()
        if inspect.isclass(obj)
        and obj.__module__ == "app.contracts"
        and issubclass(obj, (BaseModel, Enum))
    ]
    return JsonPlusSerializer(allowed_msgpack_modules=ours)


def make_checkpointer() -> PostgresSaver:
    """A NEW PostgresSaver with its own connection pool; creates its tables once (setup).

    Use get_checkpointer() in the app. Tests call this twice to simulate a restart.
    Close it with `saver.conn.close()` when you do not need it any more.
    """
    from typing import cast

    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg import Connection
    from psycopg.rows import DictRow, dict_row
    from psycopg_pool import ConnectionPool

    # cast: row_factory=dict_row (in kwargs) makes the rows dicts; mypy cannot see that.
    pool = cast(
        "ConnectionPool[Connection[DictRow]]",
        ConnectionPool(
            DATABASE_URL,
            min_size=1,
            max_size=4,
            open=True,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        ),
    )
    saver = PostgresSaver(pool, serde=checkpoint_serializer())
    saver.setup()
    return saver


@lru_cache
def get_checkpointer() -> PostgresSaver:
    """The ONE checkpointer of the process (Postgres): pass it to build_graph().

    from app.config import get_checkpointer
    graph = build_graph(checkpointer=get_checkpointer(), ...)
    """
    return make_checkpointer()


# --- LangSmith: no finance values in traces (Quality, PRO-10) -------------------

# every name langsmith reads: a superset is safe, a missed one would trace with the plain client
_TRACING_ENV = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_TRACING",
)


def _trace_through_redaction() -> None:
    """With tracing on, every LangSmith run of the process goes through Quality's redacting client.

    Runs once, when the process first imports this module (the UI, scripts, evals): a LangChain
    call outside the bridge (check_services, update_state on a skip, the eval judge) is covered
    too. Tracing off (the default, and the tests): nothing is imported, so the start stays fast.
    """
    if not any(os.getenv(name, "").lower() == "true" for name in _TRACING_ENV):
        return
    from app.guardrails.tracing import install_redacting_client

    install_redacting_client()


_trace_through_redaction()
