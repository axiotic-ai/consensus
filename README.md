# consensus

Python library for **LLM-assisted synthesis** in a **Delphi-style expert consultation** process, aimed at producing a higher-signal and more transparent “scientific opinion” artefact for UK government policy decision-making.

This repo is intentionally **library-first**: structured inputs in, structured YAML artefacts out.

## Principles

- **Neutral facilitator tone**: summarise agreement, disagreement, and uncertainty without advocacy.
- **No novel claims**: the LLM is a synthesis layer, not an adjudicator.
- **Traceability-first**: every synthesised claim must be traceable to `source_id` + evidence quote.
- **Versionable outputs**: outputs are immutable artefacts written to a versioned path for diffing across Delphi rounds.

## Strategies

The synthesis pipeline supports multiple strategies, allowing comparison of different summarisation approaches:

1.  **Committee (Default, K=5)**: Five parallel deliberation agents (faithfulness, completeness, tension, structure, rigour) produce independent analyses, cross-review in Round 2, then a single aggregator synthesises with dynamic agreement thresholds scaled to panel size. Best for balanced representation and auditability.
2.  **Diffusion (TTD)**: Uses Test-Time Diffusion to iteratively extract an argumentation graph and refine the synthesis. Higher source coverage but more verbose output.
3.  **Single Prompt**: A baseline one-shot approach using a structured prompt. Faster and cheaper, but may lack depth and traceability robustness.

## Repo layout (high level)

- **`src/consensus/`**: core library (import-safe `src/` layout)
  - **`io/`**: YAML load/save with deterministic formatting
  - **`domain/`**: typed models, schema version, error types
  - **`llm/`**: provider-agnostic interface + OpenRouter adapter
  - **`summarise/`**: orchestration pipeline + strategy implementations
- **`prompts/`**: versioned prompt templates (Mustache)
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

## Running the Pipeline

You can run the synthesis pipeline on test data using the provided script.

### 1. Committee Strategy (Default)

```bash
PYTHONPATH=src python scripts/test_pipeline.py \
    --responses tests/fixtures/experts/ai_education_q1/all_responses.yaml \
    --question tests/fixtures/experts/ai_education_q1/question.yaml \
    --output artefacts/test_run_committee \
    --method committee
```

### 2. Diffusion Strategy (TTD)

```bash
PYTHONPATH=src python scripts/test_pipeline.py \
    --responses tests/fixtures/experts/ai_education_q1/all_responses.yaml \
    --question tests/fixtures/experts/ai_education_q1/question.yaml \
    --output artefacts/test_run_diffusion \
    --method diffusion
```

### 3. Single Prompt Strategy

```bash
PYTHONPATH=src python scripts/test_pipeline.py \
    --responses tests/fixtures/experts/ai_education_q1/all_responses.yaml \
    --question tests/fixtures/experts/ai_education_q1/question.yaml \
    --output artefacts/test_run_single \
    --method single_prompt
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

The core pipeline is **functional and tested** (485 unit tests). Both Committee (K=5) and TTD strategies run end-to-end. Committee is the default and recommended strategy, producing structured synthesis with deliberation records, counterarguments, graduated agreement levels, and minority position tracking. Single-prompt strategy also works as a fast baseline.

## License

Copyright (c) 2026 Axiotic.

This project is licensed under the Creative Commons Attribution 4.0 International License.

[![License: CC BY 4.0](https://licensebuttons.net/l/by/4.0/88x31.png)](https://creativecommons.org/licenses/by/4.0/)
