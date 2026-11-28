FROM ghcr.io/astral-sh/uv:0.12.16 AS uv

FROM python:3.12-slim-bookworm AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-default-groups --group web

FROM python:3.12-slim-bookworm AS runtime
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --no-create-home app
COPY --from=builder /app/.venv /app/.venv
COPY pyproject.toml ./
COPY src/__init__.py ./src/__init__.py
COPY src/web ./src/web
COPY src/telemetry ./src/telemetry
COPY src/ml ./src/ml
COPY src/pipeline ./src/pipeline
COPY src/recommend ./src/recommend
COPY src/agents ./src/agents
COPY src/data/__init__.py src/data/descriptor_vocab.py ./src/data/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["uvicorn", "src.web.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
