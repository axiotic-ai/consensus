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

# ── Stage 1: build / install deps ────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools (needed for some wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy only what's needed to resolve dependencies first (layer-cache friendly)
COPY pyproject.toml requirements.txt ./
COPY src/ ./src/

# Install the package + runtime deps into a prefix we can copy cleanly
RUN pip install --no-cache-dir --prefix=/install \
    "pyyaml>=6.0" \
    "chevron>=0.14" \
    "numpy>=1.24" \
    && pip install --no-cache-dir --prefix=/install --no-deps -e .


# ── Stage 2: final runtime image ─────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="consensus"
LABEL org.opencontainers.image.description="Delphi-style expert consultation synthesis pipeline"
LABEL org.opencontainers.image.licenses="CC-BY-4.0"

# Non-root user for safety
RUN useradd --create-home --shell /bin/bash consensus
USER consensus
WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source + prompts
COPY --chown=consensus:consensus src/       ./src/
COPY --chown=consensus:consensus prompts/   ./prompts/
COPY --chown=consensus:consensus scripts/   ./scripts/
COPY --chown=consensus:consensus tests/fixtures/ ./tests/fixtures/

# Writable directories for user-supplied data and outputs
RUN mkdir -p /data /artefacts
VOLUME ["/data", "/artefacts"]

# Put src on the path so imports work without PYTHONPATH gymnastics
ENV PYTHONPATH=/app/src

# ── Runtime configuration (set via -e or .env) ────────────────────────────────
# OPENROUTER_API_KEY  — required
# CONSENSUS_MODEL     — required (e.g. anthropic/claude-sonnet-4)
# CONSENSUS_TIMEOUT   — optional (default: 60)
# CONSENSUS_MAX_RETRIES — optional (default: 3)
# CONSENSUS_MAX_TOKENS  — optional (default: 4096)

ENTRYPOINT ["python", "scripts/test_pipeline.py"]
CMD ["--help"]
