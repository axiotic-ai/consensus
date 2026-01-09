# consensus

Python library for **LLM-assisted synthesis** in a **Delphi-style expert consultation** process, aimed at producing a higher-signal and more transparent “scientific opinion” artefact for UK government policy decision-making.

This repo is intentionally **library-first**: structured inputs in, structured YAML artefacts out.

## Principles

- **Neutral facilitator tone**: summarise agreement, disagreement, and uncertainty without advocacy.
- **No novel claims**: the LLM is a synthesis layer, not an adjudicator.
- **Traceability-first**: every synthesised claim must be traceable to `source_id` + evidence quote.
- **Versionable outputs**: outputs are immutable artefacts written to a versioned path for diffing across Delphi rounds.

## Repo layout (high level)

- **`src/consensus/`**: core library (import-safe `src/` layout)
  - **`io/`**: YAML load/save with deterministic formatting
  - **`domain/`**: typed models, schema version, error types
  - **`llm/`**: provider-agnostic interface + OpenRouter adapter
  - **`summarise/`**: orchestration pipeline + prompt rendering
- **`prompts/`**: versioned prompt templates (Mustache), e.g. `prompts/summarise/v1/`
- **`artefacts/`**: synthesis outputs (gitignored by default)
- **`tests/`**: unit + golden scaffolding + fixtures
- **`schemas/`**, **`eval/`**, **`research/`**, **`docs/`**: contracts, evaluation metadata, exploratory work, documentation

## Quickstart (dev)

Create/activate a virtualenv (recommended), then:

```bash
python -m pip install -U pip
python -m pip install -e ".[dev,test]"
pytest -v
```

If you don’t want editable installs, you can run tests via:

```bash
PYTHONPATH=src pytest -v
```

## Configuration

All configuration is via environment variables (no secrets committed).

- **`CONSENSUS_MODEL`**: model identifier used by the LLM client (**required**)
- **`CONSENSUS_TIMEOUT`**: request timeout seconds (default: `60`)
- **`CONSENSUS_MAX_RETRIES`**: retry attempts (default: `3`)
- **`CONSENSUS_MAX_TOKENS`**: max response tokens (default: `4096`)
- **`OPENROUTER_API_KEY`**: OpenRouter API key (required for OpenRouter adapter)

## Outputs / artefacts

Synthesis artefacts are intended to be written under:

`artefacts/<study>/<round>/<question>/<timestamp>.yaml`

They should include provenance fields such as `schema_version`, `generated_at`, `model`, `prompt_version`, and `code_version`.

## Status

This repo currently provides the **scaffolded library structure** (models, I/O, prompt versioning, LLM adapter, test skeleton). The end-to-end synthesis parsing/validation/emission logic is the next step.
