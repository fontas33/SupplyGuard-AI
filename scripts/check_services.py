"""
Smoke test: is my environment ready?  Owner: Platform.

    docker compose up -d postgres neo4j chroma external-info
    uv run python scripts/check_services.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name, fn):
    try:
        results.append((name, True, fn() or "ok"))
    except Exception as exc:  # noqa: BLE001
        results.append((name, False, f"{type(exc).__name__}: {exc}"))


def postgres():
    with config.get_pg_connection() as conn:
        ext = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
    if not ext:
        raise RuntimeError("pgvector extension missing (try: docker compose down -v && up)")
    return f"pgvector {ext[0]}"


def neo4j(wait_seconds: int = 60):
    """Neo4j accepts connections a few seconds before it can answer: wait for it."""
    driver = config.get_neo4j_driver()
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            driver.verify_connectivity()
            break
        except Exception:  # noqa: BLE001
            if time.monotonic() > deadline:
                raise
            print("      waiting for Neo4j to finish starting...", flush=True)
            time.sleep(5)
    count = driver.execute_query("MATCH (n) RETURN count(n) AS c").records[0]["c"]
    return f"connected, {count} nodes"


def chroma():
    client = config.get_chroma_client()
    client.heartbeat()
    return f"connected, {len(client.list_collections())} collections"


def external_info():
    with urllib.request.urlopen(f"{config.EXTERNAL_INFO_URL}/alerts", timeout=5) as response:
        alerts = json.load(response)
    return f"{len(alerts)} risk alerts"


def azure_chat():
    reply = config.get_chat_model().invoke("Reply with the single word: pong")
    return f"replied: {reply.content!r}"


def azure_embeddings():
    return f"vector size {len(config.get_embeddings().embed_query('ping'))}"


check("PostgreSQL + pgvector", postgres)
check("Neo4j", neo4j)
check("ChromaDB", chroma)
check("External info service", external_info)
if os.getenv("AZURE_OPENAI_API_KEY"):
    check("Azure OpenAI chat", azure_chat)
    if os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"):
        check("Azure OpenAI embeddings", azure_embeddings)
else:
    results.append(("Azure OpenAI", True, "skipped (no AZURE_OPENAI_API_KEY in .env yet)"))
langsmith_on = os.getenv("LANGSMITH_TRACING") == "true" and os.getenv("LANGSMITH_API_KEY")
tracing = "on" if langsmith_on else "off (no LANGSMITH_API_KEY yet)"
results.append(("LangSmith tracing", True, tracing))

for name, ok, msg in results:
    print(f"{'OK  ' if ok else 'FAIL'}  {name:<26} {msg}")
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
