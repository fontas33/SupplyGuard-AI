"""
Shared contracts between the roles. Owner: everyone (a change here = its own PR, reviewed by
every role it affects; see CONTRIBUTING.md, section 5).

Today it holds only what the platform needs. The team adds, in agreed PRs:
the incident case and extracted facts, the LangGraph state, the tool Protocols (procurement
MCP, retrieval, graph), the approval request/decision bound to its payload, the audit event,
and the evaluation result. Until a part is ready, each role works against mocks of these.
"""

from __future__ import annotations

# Every environment variable the code reads, with an example value. tests/test_platform.py
# checks that .env.example lists all of them. Add yours here AND in .env.example.
ENV_VARS = {
    "AZURE_OPENAI_ENDPOINT": "https://<resource>.openai.azure.com",
    "AZURE_OPENAI_API_KEY": "secret",
    "AZURE_OPENAI_API_VERSION": "2024-10-21",
    "AZURE_OPENAI_CHAT_DEPLOYMENT": "gpt-4.1-mini",
    "AZURE_EMBEDDING_ENDPOINT": "https://<resource>.services.ai.azure.com",
    "AZURE_EMBEDDING_API_KEY": "secret",
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "text-embedding-3-small",
    "DATABASE_URL": "postgresql://supplyguard:supplyguard@localhost:5432/supplyguard",
    "NEO4J_URI": "bolt://localhost:7687",
    "NEO4J_USER": "neo4j",
    "NEO4J_PASSWORD": "supplyguard123",
    "CHROMA_HOST": "localhost",
    "CHROMA_PORT": "8001",
    "EXTERNAL_INFO_URL": "http://localhost:8099",
    "MCP_EXTERNAL_INFO_PORT": "8100",
    "MCP_EXTERNAL_INFO_URL": "http://localhost:8100/mcp",
    "LANGSMITH_TRACING": "true",
    "LANGSMITH_ENDPOINT": "https://eu.api.smith.langchain.com",
    "LANGSMITH_API_KEY": "secret",
    "LANGSMITH_PROJECT": "supplyguard-ai",
}
