# syntax=docker/dockerfile:1
FROM python:3.15.2-slim

COPY --from=astral/uv:0.14.0 /uv /bin/

# implicit has no prebuilt wheel, so it is compiled
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
COPY scripts ./scripts
COPY results ./results
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# Opens a shell: download the data and run the evaluation from there
CMD ["bash"]
