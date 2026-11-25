# SupplyGuard AI app image. Owner: Platform.
FROM python:3.13-slim

# uv (same major version the team uses locally)
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

# 1) dependencies first (cached unless pyproject.toml / uv.lock change)
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) then the code
COPY . .
ENV PATH="/app/.venv/bin:$PATH"
RUN python scripts/prepare_chainlit_frontend.py

EXPOSE 8000
CMD ["python", "-m", "chainlit", "run", "app/ui/main.py", "--host", "0.0.0.0", "--port", "8000", "--headless"]
