FROM python:3.11-slim-bookworm AS python-base

FROM python-base AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.23 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --group tasks --no-install-project

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --group tasks --no-editable

FROM python-base AS runtime
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
COPY --from=build /app/.venv ./.venv
USER 10001:10001

FROM runtime AS api
COPY pyproject.toml alembic.ini ./
COPY alembic ./alembic
EXPOSE 8000
CMD ["uvicorn", "rag_service.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime AS worker
STOPSIGNAL SIGINT
CMD ["python", "-m", "rag_service.worker"]
