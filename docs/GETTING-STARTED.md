# Getting started

This guide takes you from a fresh clone to a working synthesis pipeline run. It covers the minimum path only. For more setup options and daily workflows, see `SETUP.md`. For the full environment-variable reference, see `docs/CONFIGURATION.md`. For an overview of the library, see `README.md`.

## Prerequisites

Install these before you start:

- Python 3.11 or 3.12. The project needs `python>=3.11` (`pyproject.toml`). Python 3.13 is not in the classifier set.
- `pip` (ships with Python 3.11+).
- `git` to clone the repository.
- A POSIX shell (zsh or bash). The `setup_env.sh` helper assumes macOS or Linux.
- Network access to `openrouter.ai` and `api.jina.ai` for live runs. Tests do not need network.

You also need API keys for any live run:

- `OPENROUTER_API_KEY` — needed for every LLM call.
- `JINA_API_KEY` — needed when the diffusion strategy uses embeddings.

You can run the test suite without either key.

## Install

The fastest path uses a Python `venv`. If you prefer conda, see `SETUP.md` Option 1 or 2.

1. Clone the repository.

   ```bash
   git clone <!-- VERIFY: git remote URL --> consensus
   cd consensus
   ```

2. Create and activate a virtual environment.

   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   ```

3. Install the library in editable mode with the dev and test extras.

   ```bash
   pip install -e ".[dev,test]"
   ```

   The extras are `dev` (mypy, ruff, types-PyYAML) and `test` (pytest, pytest-cov, pytest-asyncio). Combine them with commas: `".[dev,test]"`.

4. Export your API keys for the current shell session.

   ```bash
   export OPENROUTER_API_KEY="sk-or-v1-your-key-here"
   export JINA_API_KEY="your-jina-key-here"
   ```

   To keep keys across sessions, add the exports to `~/.zshrc` or `~/.bashrc`. The project does not load `.env` files — there is no `python-dotenv` on the code path.

## First run

Two checks confirm the install works. Run the tests first — they do not need API keys.

### Run the test suite

```bash
PYTHONPATH=src pytest tests/unit
```

You'll see a long list of passing tests. The `PYTHONPATH=src` prefix is needed when you run outside an editable install context. With `pip install -e .` it is also accepted as redundant.

### Run a small synthesis end-to-end

This calls OpenRouter and writes a YAML artefact to disk. You need `OPENROUTER_API_KEY` set.

```bash
PYTHONPATH=src python scripts/test_pipeline.py \
    --responses tests/fixtures/experts/ai_education_q1/all_responses.yaml \
    --question tests/fixtures/experts/ai_education_q1/question.yaml \
    --output tests/fixtures/outputs/ai_education_test \
    --method single_prompt
```

The `single_prompt` method is the cheapest baseline — one LLM call per run. To try the diffusion strategy (which needs `JINA_API_KEY`), change `--method` to `diffusion` and add `--n-drafts 2 --n-steps 2` to keep the run small:

```bash
PYTHONPATH=src python scripts/test_pipeline.py \
    --responses tests/fixtures/experts/ai_education_q1/all_responses.yaml \
    --question tests/fixtures/experts/ai_education_q1/question.yaml \
    --output tests/fixtures/outputs/ai_education_test \
    --method diffusion \
    --n-drafts 2 --n-steps 2
```

Fixture questions live under `tests/fixtures/experts/`. Each holds `all_responses.yaml` (expert responses) and `question.yaml` (the question to synthesise).

## Common setup issues

**`ModuleNotFoundError: No module named 'consensus'`**
- Cause: the package is not on the Python path. You skipped `pip install -e .`, or you ran a script without `PYTHONPATH=src`.
- Fix: re-run `pip install -e ".[dev,test]"` from the repository root, or prefix the command with `PYTHONPATH=src`.

**`OpenRouterError: 401 Unauthorized` or similar auth failures**
- Cause: `OPENROUTER_API_KEY` is not set in the current shell, or the value is wrong.
- Fix: run `echo $OPENROUTER_API_KEY` to check. Re-export the key, or add it to your shell rc file. The key starts with `sk-or-v1-`.

**`KeyError: 'JINA_API_KEY'` when running diffusion**
- Cause: the diffusion strategy uses Jina embeddings. The key is not optional for that path.
- Fix: export `JINA_API_KEY`, or run with `--method single_prompt` or `--method committee` for a non-embedding path.

**Python version mismatch**
- Cause: the active interpreter is below 3.11. `pip install -e .` fails with a `requires-python` error.
- Fix: install Python 3.11 or 3.12. With `pyenv`: `pyenv install 3.11 && pyenv local 3.11`. With conda: `conda create -n consensus python=3.11 -y && conda activate consensus`.

**Tests hang or take a long time**
- Cause: a stray test hits the network instead of using a mock. The suite must never make outbound HTTP calls.
- Fix: cancel with Ctrl-C. Unset `OPENROUTER_API_KEY` so any stray live call fails fast: `unset OPENROUTER_API_KEY && PYTHONPATH=src pytest tests/unit`.

## Next steps

- `README.md` — overview of the library and its strategies.
- `docs/ARCHITECTURE.md` — how the parts fit together.
- `docs/CONFIGURATION.md` — full reference for every environment variable, default, and config dataclass.
- `SETUP.md` — other setup paths (miniconda automated, manual conda, conda without script).
- `tests/golden/README.md` — how to update golden snapshots when output shape changes.
- `prompts/PROMPT_FLOW_REFERENCE.md` — the prompt graph each strategy uses.
