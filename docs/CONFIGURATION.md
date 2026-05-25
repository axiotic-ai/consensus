<!-- generated-by: gsd-doc-writer -->
# Configuration

Environment variables hold all runtime config. Never commit secrets to the repository. The canonical config module is `src/consensus/config.py`. It defines five frozen dataclasses: `LLMConfig`, `EmbeddingConfig`, `OutputConfig`, `SamplingConfig`, and `LoggingConfig`. Three of these (`LLMConfig`, `EmbeddingConfig`, `LoggingConfig`) expose a `from_env` classmethod that reads the variables below.

The import path has no `python-dotenv` loader. Export variables in the shell, source them from a file, or set them in your process manager before you invoke the library. `SETUP.md` shows how to add the exports to `~/.zshrc` or `~/.bashrc`.

## Environment variables

### LLM (OpenRouter)

Read by `LLMConfig.from_env` (`src/consensus/config.py:34`).

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `OPENROUTER_API_KEY` | Yes (for any LLM call) | none | Bearer token sent on the `Authorization` header to `https://openrouter.ai/api/v1/chat/completions`. If absent, `OpenRouterClient` requests fail at call time. |
| `CONSENSUS_MODEL` | No | `google/gemini-2.5-flash` | OpenRouter model identifier (e.g. `openai/gpt-4`, `anthropic/claude-sonnet-4`). Provider-agnostic via OpenRouter. |
| `CONSENSUS_TIMEOUT` | No | `60` | Per-request timeout in seconds. Parsed as `int`. |
| `CONSENSUS_MAX_RETRIES` | No | `3` | Maximum retry attempts on transient errors. Parsed as `int`. |
| `CONSENSUS_MAX_TOKENS` | No | `128000` | Maximum tokens in the response. Parsed as `int`. Note: the `LLMConfig.max_tokens` dataclass default is `126000`, but `from_env` applies `128000` when the variable is unset — the env path wins for any code that calls `from_env`. |

### Embeddings (Jina)

Read by `EmbeddingConfig.from_env` (`src/consensus/config.py:87`).

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `JINA_API_KEY` | Yes (when embeddings are used) | none | Bearer token for `https://api.jina.ai/v1/embeddings`. Required by the diffusion strategy and any semantic-deduplication code path. |
| `JINA_EMBEDDING_MODEL` | No | `jina-embeddings-v3` | Embedding model identifier. |
| `JINA_EMBEDDING_TIMEOUT` | No | `30` | Per-request timeout in seconds. Parsed as `int`. |
| `JINA_EMBEDDING_BATCH_SIZE` | No | `128` | Maximum texts per API request. Parsed as `int`. |
| `JINA_SIMILARITY_THRESHOLD` | No | `0.85` | Cosine-similarity threshold for deduplication (0.0-1.0). Parsed as `float`. |

`EmbeddingConfig.max_retries` defaults to `3` in the dataclass but has no env-var override in `from_env`. To change it, construct `EmbeddingConfig` directly instead of calling `from_env`.

### Logging

Read by `LoggingConfig.from_env` (`src/consensus/config.py:178`) and by `consensus.logging_utils` (`src/consensus/logging_utils.py:141`).

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `LOG_LEVEL` | No | `INFO` | Standard library logging level. Accepts `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`. The value is upper-cased before use. |

### Script-only variables

Scripts under `scripts/` read these variables. The installed library does not.

| Variable | Required | Default | Description | Where read |
| --- | --- | --- | --- | --- |
| `ANTHROPIC_API_KEY` | Yes (for the named script only) | none | Direct Anthropic API key for offline fixture generation. | `scripts/generate_shapley_fixtures.py:252` |
| `MOBIUS_EXCLUDE_EXPERT_RESPONSES` | No | `0` | When set to `"1"`, excludes expert responses from the Mobius evaluation runs. Any other value is treated as off. | `scripts/mobius_counterfactual.py:200`, `scripts/mobius_quality_eval.py:195` |

Several scripts also read `OPENROUTER_API_KEY` and `JINA_API_KEY` directly (e.g. `scripts/generate_n50_fixture.py`, `scripts/mobius_committee.py`, `scripts/elo_eval.py`). The semantics match the library entries above.

## Config file format

The library loads no JSON, YAML, or TOML config files at runtime. The repository holds no `config.json`, no `app.yaml`, and no `.env.example`. Config enters the process only through environment variables and the dataclass constructors.

YAML files in the repository (`tests/fixtures/`, `schemas/yaml/`, `artefacts/`) are pipeline inputs and outputs, not runtime config.

`pyproject.toml` holds tool config for mypy, ruff, and pytest. The runtime library does not read it.

## Required vs optional settings

**Required at the call that uses them, not at import:**
- `OPENROUTER_API_KEY` — `OpenRouterClient` fails the request if the key is missing. The library does not check the key at import or at `LLMConfig.from_env` time; `from_env` just stores `None`.
- `JINA_API_KEY` — same pattern. Stored as `None` if unset; the embedding client fails on use.

The library runs no startup-time check that raises on missing keys. For fail-fast behaviour, check `LLMConfig.from_env().openrouter_api_key` and `EmbeddingConfig.from_env().jina_api_key` before you build clients.

**Validated at construction time:**
- `SamplingConfig.__post_init__` (`src/consensus/config.py:126`) enforces:
  - `temperature` in `[0.0, 2.0]`
  - `top_p` in `[0.0, 1.0]`
  - `top_k >= 0`
  Out-of-range values raise `ValueError` at once.

**Optional with defaults:** every other variable in the tables above.

## Defaults

Defaults that `from_env` applies when the variable is unset:

| Setting | Default | Source |
| --- | --- | --- |
| `CONSENSUS_MODEL` | `google/gemini-2.5-flash` | `config.py:44` |
| `CONSENSUS_TIMEOUT` | `60` | `config.py:48` |
| `CONSENSUS_MAX_RETRIES` | `3` | `config.py:49` |
| `CONSENSUS_MAX_TOKENS` | `128000` (env path) / `126000` (dataclass default) | `config.py:30`, `config.py:50` |
| `JINA_EMBEDDING_MODEL` | `jina-embeddings-v3` | `config.py:98` |
| `JINA_EMBEDDING_TIMEOUT` | `30` | `config.py:99` |
| `JINA_EMBEDDING_BATCH_SIZE` | `128` | `config.py:100` |
| `JINA_SIMILARITY_THRESHOLD` | `0.85` | `config.py:101-103` |
| `LOG_LEVEL` | `INFO` | `config.py:185` |
| `OutputConfig.artefacts_dir` | `artefacts` | `config.py:63` (no env override) |
| `SamplingConfig.temperature` | `1.0` | `config.py:122` |
| `SamplingConfig.top_p` | `1.0` | `config.py:123` |
| `SamplingConfig.top_k` | `0` (disabled) | `config.py:124` |

`SamplingConfig.random(...)` (`config.py:135`) builds randomised sampling parameters for evolutionary diversity in the TTD-DR diffusion strategy. `SamplingConfig.deterministic()` (`config.py:162`) returns `temperature=0.0, top_p=1.0, top_k=0` for greedy decoding.

## Per-environment overrides

The library holds no built-in concept of `development`, `staging`, or `production` environments. The repository holds no `.env.development`, `.env.production`, or `.env.test` files, and the config loader has no `NODE_ENV`-style branch.

To run with different settings per environment, pick one of:

1. **Per-shell exports.** Source a different file per environment before launch:
   ```bash
   source ~/.consensus/dev.env  # exports OPENROUTER_API_KEY, CONSENSUS_MODEL, ...
   python -m scripts.test_pipeline
   ```
2. **Per-invocation overrides.** Set variables inline:
   ```bash
   CONSENSUS_MODEL="anthropic/claude-sonnet-4" LOG_LEVEL=DEBUG \
     python -m scripts.test_pipeline
   ```
3. **Programmatic construction.** Build `LLMConfig` / `EmbeddingConfig` / `SamplingConfig` directly rather than calling `from_env`. Useful for tests and for library consumers that already manage their own settings.

A `.env` file at the repository root sits in `.gitignore`. Nothing auto-loads it. Export the variables yourself, or use a tool such as `direnv` or `dotenv` outside the library to populate the process environment. <!-- VERIFY: the `.env` file contents and the exact shell-init path used in production deployments -->
