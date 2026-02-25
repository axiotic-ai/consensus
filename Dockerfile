# syntax=docker/dockerfile:1
# ─────────────────────────────────────────────────────────────────────────────
# consensus — Dockerfile
# Builds a lean image for running the synthesis pipeline.
#
# Usage (see docker-compose.yml or docs/INSTALLATION.md for easier workflows):
#   docker build -t consensus .
#   docker run --rm \
#     -e OPENROUTER_API_KEY=sk-or-v1-... \
#     -e CONSENSUS_MODEL=anthropic/claude-sonnet-4 \
#     -v $(pwd)/my_data:/data \
#     -v $(pwd)/my_artefacts:/artefacts \
#     consensus \
#     --responses /data/all_responses.yaml \
#     --question  /data/question.yaml \
#     --output    /artefacts/run_001
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: builder — full dev/test environment ──────────────────────────────
# This stage is used directly by the `test` service in docker-compose.yml
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools (needed for some wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy everything the tests need
COPY pyproject.toml requirements.txt ./
COPY src/     ./src/
COPY tests/   ./tests/
COPY prompts/ ./prompts/
COPY scripts/ ./scripts/

# Install the package with all test extras (pytest lives here)
RUN pip install --no-cache-dir -e ".[test]"

ENV PYTHONPATH=/build/src


# ── Stage 2: final runtime image — slim, no test deps ─────────────────────────
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="consensus"
LABEL org.opencontainers.image.description="Delphi-style expert consultation synthesis pipeline"
LABEL org.opencontainers.image.licenses="CC-BY-4.0"

# Install only production runtime deps (no build tools, no pytest)
COPY pyproject.toml requirements.txt /tmp/
RUN pip install --no-cache-dir \
    "pyyaml>=6.0" \
    "chevron>=0.14" \
    "numpy>=1.24" \
    && rm -f /tmp/pyproject.toml /tmp/requirements.txt

# Non-root user for safety
RUN useradd --create-home --shell /bin/bash consensus

# Create mount-point dirs as root, then hand ownership to the app user
RUN mkdir -p /data /artefacts && chown consensus:consensus /data /artefacts
VOLUME ["/data", "/artefacts"]

USER consensus
WORKDIR /app

# Copy application source + prompts + fixtures
COPY --chown=consensus:consensus src/             ./src/
COPY --chown=consensus:consensus prompts/         ./prompts/
COPY --chown=consensus:consensus scripts/         ./scripts/
COPY --chown=consensus:consensus tests/fixtures/  ./tests/fixtures/

# Install the package itself (without deps, they're already above)
COPY --chown=consensus:consensus pyproject.toml   ./
RUN pip install --no-cache-dir --no-deps -e .

# Put src on the path so imports work without PYTHONPATH gymnastics
ENV PYTHONPATH=/app/src

# ── Runtime configuration (set via -e or .env) ────────────────────────────────
# OPENROUTER_API_KEY    — required
# CONSENSUS_MODEL       — required (e.g. anthropic/claude-sonnet-4)
# CONSENSUS_TIMEOUT     — optional (default: 60)
# CONSENSUS_MAX_RETRIES — optional (default: 3)
# CONSENSUS_MAX_TOKENS  — optional (default: 4096)

ENTRYPOINT ["python", "scripts/test_pipeline.py"]
CMD ["--help"]
