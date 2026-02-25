# Installation Guide

This guide covers every supported way to install and run the **consensus** synthesis pipeline — from Docker (recommended for the install team) to local Python setups for development.

---

## Prerequisites

Regardless of install method, you will need:

| Requirement | Notes |
|---|---|
| **OpenRouter API key** | Obtain at [openrouter.ai/keys](https://openrouter.ai/keys) |
| **Input data** | A `question.yaml` + `all_responses.yaml` (see [Input Format](#input-format)) |

---

## Option 1 — Docker (recommended for install teams)

This is the fastest path to a working setup with no Python environment management required.

### 1.1 Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (macOS / Windows) or Docker Engine + Compose plugin (Linux)
- Docker Compose v2+ (`docker compose version` — note: no hyphen)

### 1.2 Clone the repo

```bash
git clone <repo-url> consensus
cd consensus
```

### 1.3 Configure environment

```bash
cp .env.example .env
```

Open `.env` and fill in at minimum:

```dotenv
OPENROUTER_API_KEY=sk-or-v1-your-key-here
CONSENSUS_MODEL=anthropic/claude-sonnet-4
```

> ⚠️ Never commit `.env` — it is gitignored by default.

### 1.4 Build the image

```bash
docker compose build
```

This produces the `consensus:latest` image (~400 MB). Only required once (or after code changes).

### 1.5 Run the pipeline

**Using the bundled test data** (runs out of the box, no extra files needed):

```bash
docker compose run --rm pipeline \
  --responses /data/all_responses.yaml \
  --question  /data/question.yaml \
  --output    /artefacts/test_run \
  --method    diffusion
```

The default `DATA_DIR` in `.env` points to `./tests/fixtures/experts/ai_education_q1`, so you'll get a working run immediately.

**Using your own data:**

```bash
# Set DATA_DIR in .env, or override inline:
DATA_DIR=/path/to/your/data \
ARTEFACTS_DIR=/path/to/outputs \
docker compose run --rm pipeline \
  --responses /data/all_responses.yaml \
  --question  /data/question.yaml \
  --output    /artefacts/my_run \
  --method    diffusion
```

Outputs will appear in `ARTEFACTS_DIR` on the host.

### 1.6 Faster: single prompt strategy

```bash
docker compose run --rm pipeline \
  --responses /data/all_responses.yaml \
  --question  /data/question.yaml \
  --output    /artefacts/fast_run \
  --method    single_prompt
```

### 1.7 All pipeline options

```bash
docker compose run --rm pipeline --help
```

---

## Option 2 — Local Python (no Docker)

Use this path if Docker is not available, or if you're developing / contributing to the codebase.

### Requirements

| Requirement | Version |
|---|---|
| **Python** | **3.14** (required) |
| **pip** | ≥ 24 |
| **git** | any recent version |

> **Installing Python 3.14:**
> - **macOS** — `brew install python@3.14` (Homebrew) or download from [python.org](https://www.python.org/downloads/)
> - **Ubuntu / Debian** — `sudo apt install python3.14 python3.14-venv python3.14-dev` (may need the [deadsnakes PPA](https://launchpad.net/~deadsnakes/+archive/ubuntu/ppa))
> - **Windows** — download the installer from [python.org](https://www.python.org/downloads/); tick "Add Python to PATH"
> - **conda** — `conda install python=3.14` (or see Option 3 below)

### 2.1 Clone the repo

```bash
git clone <repo-url> consensus
cd consensus
```

### 2.2 Create a virtual environment

**venv (recommended, built-in):**

```bash
python3.14 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# or: .venv\Scripts\activate     # Windows (Command Prompt)
# or: .venv\Scripts\Activate.ps1 # Windows (PowerShell)
```

You should see `(.venv)` in your prompt confirming the environment is active.

**conda:**

```bash
conda create -n consensus python=3.14 -y
conda activate consensus
```

### 2.3 Install the package

```bash
# Full install — includes test suite and dev tools (recommended):
pip install -e ".[dev,test]"

# Runtime-only install (for production / deploy use):
pip install -e .
```

This installs the `consensus` package in editable mode, so local source changes take effect immediately.

### 2.4 Configure environment variables

```bash
export OPENROUTER_API_KEY="sk-or-v1-your-key-here"
export CONSENSUS_MODEL="anthropic/claude-sonnet-4"

# Optional tuning:
export CONSENSUS_TIMEOUT=60
export CONSENSUS_MAX_RETRIES=3
export CONSENSUS_MAX_TOKENS=4096
```

**Persist across sessions** — add the above to `~/.zshrc`, `~/.bashrc`, or `~/.profile` (macOS/Linux), or set via System Properties → Environment Variables (Windows).

Alternatively, create a `.env` file from the template and source it:

```bash
cp .env.example .env
# Edit .env with your key and model
source .env    # or use: set -a; source .env; set +a
```

### 2.5 Verify the install

```bash
pytest -v
```

Expected output: all 369 tests passing (LLM-dependent tests skip gracefully when no API key is set).

### 2.6 Run the pipeline locally

**Using bundled sample data** (works out of the box):

```bash
PYTHONPATH=src python scripts/test_pipeline.py \
  --responses tests/fixtures/experts/ai_education_q1/all_responses.yaml \
  --question  tests/fixtures/experts/ai_education_q1/question.yaml \
  --output    artefacts/test_run \
  --method    diffusion
```

**Using your own data:**

```bash
PYTHONPATH=src python scripts/test_pipeline.py \
  --responses /path/to/all_responses.yaml \
  --question  /path/to/question.yaml \
  --output    artefacts/my_run \
  --method    diffusion
```

Outputs land in `artefacts/my_run/` — see [Output Artefacts](#output-artefacts).

### 2.7 All pipeline options

```bash
PYTHONPATH=src python scripts/test_pipeline.py --help
```

---

## Option 3 — Conda automated setup (macOS / Linux)

The `setup_env.sh` script handles conda installation and environment creation in one step:

```bash
./setup_env.sh
conda activate consensus
```

Then follow steps 2.4–2.7 above.

---

## Input Format

The pipeline expects two YAML files.

### `question.yaml`

```yaml
question: "What interventions most effectively reduce childhood obesity rates?"
context: "Policy brief for the Department of Health, 2026 review."
```

### `all_responses.yaml`

A list of expert responses:

```yaml
- expert_id: expert_001
  response: |
    Based on the evidence, targeted school nutrition programmes show
    the strongest and most consistent effect...

- expert_id: expert_002
  response: |
    The literature supports a multi-component approach. Physical
    activity interventions alone show modest effects...
```

Sample input files are in `tests/fixtures/experts/ai_education_q1/`.

---

## Configuration Reference

All configuration is via environment variables. No secrets should be committed to source control.

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENROUTER_API_KEY` | ✅ | — | Your OpenRouter API key |
| `CONSENSUS_MODEL` | ✅ | — | Model identifier (e.g. `anthropic/claude-sonnet-4`) |
| `CONSENSUS_TIMEOUT` | No | `60` | LLM request timeout (seconds) |
| `CONSENSUS_MAX_RETRIES` | No | `3` | Retry attempts on transient errors |
| `CONSENSUS_MAX_TOKENS` | No | `4096` | Maximum tokens in LLM responses |

See `.env.example` for a template.

---

## Output Artefacts

Synthesis outputs are written to the directory specified by `--output`:

```
artefacts/
└── my_run/
    ├── graph.yaml          # Argumentation graph (nodes + edges)
    ├── synthesis.yaml      # Structured synthesis (claims, agreements, etc.)
    └── narrative.yaml      # Human-readable narrative summary
```

Each file includes provenance metadata: `schema_version`, `generated_at`, `model`, `prompt_version`, `code_version`.

---

## Running Tests

**Docker:**

```bash
docker compose run --rm --profile test test
```

**Local:**

```bash
pytest -v
# With coverage:
pytest -v --cov=src/consensus --cov-report=term-missing
```

---

## Troubleshooting

### `OPENROUTER_API_KEY` not set

```
KeyError: 'OPENROUTER_API_KEY'
```

Ensure the variable is exported in your shell or set in `.env` (Docker).

### Docker: `permission denied` on artefacts directory

```bash
# The container runs as a non-root user; ensure the host dir is writable:
chmod 777 ./artefacts
```

### Import errors (`ModuleNotFoundError: consensus`)

Ensure you have either:
- Installed the package (`pip install -e .`), **or**
- Set `PYTHONPATH=src` before running scripts

### LLM rate limit / timeout errors

Increase `CONSENSUS_TIMEOUT` and `CONSENSUS_MAX_RETRIES` in `.env`, or switch to a model with higher rate limits on OpenRouter.

---

## Support

Raise issues in the project repository or contact the Axiotic team.
