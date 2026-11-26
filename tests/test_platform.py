"""Platform checks: the shared setup the whole team relies on (Owner: Platform)."""

import hashlib
import tomllib
from pathlib import Path

import pytest
import yaml

from app import config, contracts

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]


def env_example_names() -> set[str]:
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    return {
        line.split("=", 1)[0].strip()
        for line in lines
        if "=" in line and not line.lstrip().startswith("#")
    }


def test_env_example_has_every_variable_of_the_contract() -> None:
    missing = set(contracts.ENV_VARS) - env_example_names()
    assert not missing, f".env.example is missing {sorted(missing)}"


def test_env_example_contains_no_secrets() -> None:
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.strip().endswith(("_API_KEY", "_TOKEN", "_SECRET")):
            assert not value.strip(), f"{name.strip()} must stay empty in .env.example"


def test_compose_has_every_service_and_the_app_waits_for_them() -> None:
    assert {
        "postgres",
        "neo4j",
        "chroma",
        "external-info",
        "mcp-external-info",
        "mcp-procurement",
        "app",
    } <= set(SERVICES)
    for service in ("postgres", "neo4j", "external-info", "mcp-external-info", "mcp-procurement"):
        assert "healthcheck" in SERVICES[service], f"{service} needs a healthcheck"
        assert SERVICES["app"]["depends_on"][service]["condition"] == "service_healthy"
    assert "chroma" in SERVICES["app"]["depends_on"]


def test_mcp_external_info_wraps_the_provided_service() -> None:
    """Own container, same image as the app, waits for the service it wraps."""
    mcp = SERVICES["mcp-external-info"]
    assert mcp["image"] == SERVICES["app"]["image"]
    assert mcp["command"] == ["python", "-m", "app.mcp_servers.external_info"]
    assert mcp["environment"]["EXTERNAL_INFO_URL"] == "http://external-info:8099"
    assert mcp["environment"]["MCP_HOST"] == "0.0.0.0"  # the code default is 127.0.0.1
    assert mcp["depends_on"]["external-info"]["condition"] == "service_healthy"
    assert "/health" in " ".join(mcp["healthcheck"]["test"])
    # Inside Docker the app reaches the MCP server by its service name, never localhost.
    assert SERVICES["app"]["environment"]["MCP_EXTERNAL_INFO_URL"] == (
        "http://mcp-external-info:8100/mcp"
    )


def test_mcp_procurement_runs_on_the_app_database() -> None:
    """Own container, same image and DATABASE_URL as the app, waits for PostgreSQL."""
    mcp = SERVICES["mcp-procurement"]
    assert mcp["image"] == SERVICES["app"]["image"]
    assert mcp["command"] == ["python", "-m", "app.mcp_servers.procurement"]
    assert mcp["environment"]["DATABASE_URL"] == SERVICES["app"]["environment"]["DATABASE_URL"]
    assert mcp["environment"]["MCP_HOST"] == "0.0.0.0"
    assert mcp["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert "/health" in " ".join(mcp["healthcheck"]["test"])
    assert SERVICES["app"]["environment"]["MCP_PROCUREMENT_URL"] == (
        "http://mcp-procurement:8101/mcp"
    )


def test_compose_keeps_data_in_volumes() -> None:
    """The demo restarts the app while an approval is pending: data must survive."""
    assert {"postgres_data", "neo4j_data", "chroma_data"} <= set(COMPOSE["volumes"])


def test_neo4j_reads_the_provided_graph_csvs() -> None:
    """support-data/graph/load.cypher uses LOAD CSV 'file:///...': the CSVs must be in /import."""
    neo4j = SERVICES["neo4j"]
    assert "./support-data/graph:/import:ro" in neo4j["volumes"]
    assert neo4j["environment"]["NEO4J_server_directories_import"] == "/import"


def test_chroma_server_matches_the_locked_client() -> None:
    """A chromadb client talks to a server of the SAME version: bump both together."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    client = next(p["version"] for p in lock["package"] if p["name"] == "chromadb")
    assert SERVICES["chroma"]["image"] == f"chromadb/chroma:{client}"


def test_support_data_is_unchanged() -> None:
    """The data package is used as delivered (assignment, section 06): no file added, removed or
    edited. Checksums of the delivered files are in tests/support_data.sha256."""
    data = ROOT / "support-data"
    expected = {}
    for line in (ROOT / "tests" / "support_data.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name] = digest
    actual = {
        path.relative_to(data).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in data.rglob("*")
        if path.is_file()
    }
    assert set(actual) == set(expected), "files added to or removed from support-data/"
    changed = sorted(name for name, digest in actual.items() if expected[name] != digest)
    assert not changed, f"support-data/ was edited: {changed[:5]}"


def test_sqlalchemy_url_uses_psycopg3() -> None:
    assert config.sqlalchemy_url().startswith("postgresql+psycopg://")


@pytest.mark.db
def test_postgres_has_pgvector() -> None:
    with config.get_pg_connection() as conn:
        assert conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone()


@pytest.mark.neo4j
def test_neo4j_answers() -> None:
    config.get_neo4j_driver().verify_connectivity()


@pytest.mark.chroma
def test_chroma_answers() -> None:
    config.get_chroma_client().heartbeat()


def test_seed_job_runs_on_demand_with_the_app_settings() -> None:
    """`docker compose run --rm --build seed`: one command for the data, never started by `up`."""
    seed = SERVICES["seed"]
    assert seed["command"] == ["python", "scripts/seed.py"]
    assert seed["profiles"] == ["tools"], "seed must not start with `docker compose up`"
    assert seed["environment"] == SERVICES["app"]["environment"]
    assert seed["depends_on"] == SERVICES["app"]["depends_on"]
