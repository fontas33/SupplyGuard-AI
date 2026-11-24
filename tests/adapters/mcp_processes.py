"""Start the provided external-info service and the Platform MCP servers as processes.

procurement_server() inherits PGOPTIONS: started inside own_schema (tests/pg_schema.py), the
server reads and writes the test's OWN schema, never the app's tables.

Copied from tests/test_mcp_external_info.py (Platform), so these tests talk to the REAL
server without Docker. Not imported from there: `tests` is shadowed by a package that
Chainlit installs, and a test module is not a library.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVICE_DIR = ROOT / "support-data" / "external_service"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def _wait_until_up(url: str, process: subprocess.Popen[bytes], seconds: float = 15) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"process for {url} exited with code {process.returncode}")
        try:
            urllib.request.urlopen(url, timeout=1).close()
            return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"{url} did not answer within {seconds}s")


@contextmanager
def _running(
    args: list[str], url: str, cwd: Path, env: dict[str, str] | None = None
) -> Iterator[None]:
    process = subprocess.Popen(
        args, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        _wait_until_up(url, process)
        yield
    finally:
        process.terminate()
        process.wait(timeout=10)


@contextmanager
def external_service() -> Iterator[str]:
    """The provided service, run as delivered. Yields its base URL."""
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    args = [sys.executable, "external_info_service.py", str(port)]
    with _running(args, f"{base}/alerts", cwd=SERVICE_DIR):
        yield base


@contextmanager
def mcp_server(service_url: str) -> Iterator[str]:
    """python -m app.mcp_servers.external_info, pointed at service_url. Yields the MCP URL."""
    port = free_port()
    env = {**os.environ, "EXTERNAL_INFO_URL": service_url, "MCP_EXTERNAL_INFO_PORT": str(port)}
    args = [sys.executable, "-m", "app.mcp_servers.external_info"]
    with _running(args, f"http://127.0.0.1:{port}/health", cwd=ROOT, env=env):
        yield f"http://127.0.0.1:{port}/mcp"


@contextmanager
def procurement_server(**extra_env: str) -> Iterator[str]:
    """python -m app.mcp_servers.procurement on a free port. Yields the MCP URL.
    extra_env overrides the server's environment (e.g. DATABASE_URL of a dead Postgres)."""
    port = free_port()
    env = {**os.environ, "MCP_PROCUREMENT_PORT": str(port), "MCP_HOST": "127.0.0.1", **extra_env}
    args = [sys.executable, "-m", "app.mcp_servers.procurement"]
    with _running(args, f"http://127.0.0.1:{port}/health", cwd=ROOT, env=env):
        yield f"http://127.0.0.1:{port}/mcp"
