# The Desk's image (ADR-0005). It serves a packaged Scenario over MCP on 8000.
#
#   docker build -t ops-desk .
#   docker run --rm -p 127.0.0.1:8000:8000 -e DESK_AUTH=off ops-desk --scenario failing-disk
#
# Base images are pinned by digest. To bump one, change the tag and the digest
# together.

# Same minor version as uv_build in pyproject.toml. uv then builds the package
# with its own copy of that backend instead of downloading an unlocked one.
FROM ghcr.io/astral-sh/uv:0.11.25@sha256:1e3808aa9023d0980e7c15b1fa7c1ac16ff35925780cf5c459858b2d693f01a9 AS uv

FROM python:3.14.11-slim-trixie@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0 AS build
COPY --from=uv /uv /usr/local/bin/uv
# Bytecode is compiled here because the machine scales to zero: every cold
# start would otherwise compile it again. NEVER: use this image's Python.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_NO_DEV=1 \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first, so a source change doesn't reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project
COPY README.md LICENSE ./
COPY src ./src
# --no-editable puts the package inside .venv, the only thing copied below.
RUN uv sync --locked --no-editable

FROM python:3.14.11-slim-trixie@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0
RUN useradd --system --no-create-home --uid 10001 desk
# Owned by root, so the Desk can't change its own code.
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
USER 10001
EXPOSE 8000
# 0.0.0.0 is the only way into a container, and it means the Desk won't start
# until it is told who may use it, or DESK_AUTH=off.
# Exec form: the Desk itself receives SIGTERM, with no shell in between.
ENTRYPOINT ["desk", "--host", "0.0.0.0", "--port", "8000"]
