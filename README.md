# consensus

Python library for **LLM-assisted synthesis** in a **Delphi-style expert consultation** process. It produces a higher-signal, more transparent "scientific opinion" artefact for UK government policy decisions.

This repo is intentionally **library-first**: structured inputs in, structured YAML artefacts out.

## Principles

- **Neutral facilitator tone**: summarise agreement, disagreement, and uncertainty without advocacy.
- **No novel claims**: the LLM is a synthesis layer, not an adjudicator.
- **Traceability-first**: every synthesised claim must trace to a `source_id` and an evidence quote.
- **Versionable outputs**: the pipeline writes immutable artefacts to a versioned path so you can diff across Delphi rounds.

## Strategies

The synthesis pipeline supports three strategies so you can compare summarisation approaches:

1.  **Committee (K=5)**: Five parallel deliberation agents (faithfulness, completeness, tension, structure, rigour) produce independent analyses. They cross-review in Round 2, then a single aggregator synthesises with dynamic agreement thresholds scaled to panel size. Best for balanced representation and auditability.
2.  **Diffusion (TTD) - DEFAULT**: Uses Test-Time Diffusion to extract an argumentation graph and refine the synthesis. Higher source coverage but more verbose output.
3.  **Single Prompt**: A baseline one-shot approach using a structured prompt. Faster and cheaper, but with less depth and weaker traceability.

## Synthetic expert panels

Real expert panels are scarce, slow to assemble, and hard to vary for ablation studies. The repo ships a **tarot-seeded persona generator** under `scripts/generate_experts/` that produces diverse synthetic panels as test fixtures.

A three-card draw from the 78-card tarot deck seeds each persona. That gives about 2.9 million distinct seeds with reversals — a high-entropy starting point that resists the stereotype collapse you get when you ask an LLM directly for "a diverse panel". The pipeline runs in two stages: persona generation, then long-form response in each persona's voice. It outputs YAML fixtures the synthesis strategies consume directly.

See `docs/DATA-GENERATION.md` for the full CLI, diversity safeguards, and output layout.

## Repo layout (high level)

- **`src/consensus/`**: core library (import-safe `src/` layout)
  - **`io/`**: YAML load and save with deterministic formatting
  - **`domain/`**: typed models, schema version, error types
  - **`llm/`**: provider-agnostic interface and OpenRouter adapter
  - **`summarise/`**: pipeline orchestration and strategy code
- **`prompts/`**: versioned prompt templates (Mustache)
- **`artefacts/`**: synthesis outputs (gitignored by default)
- **`tests/`**: unit tests, golden scaffolding, and fixtures
- **`schemas/`**, **`eval/`**, **`research/`**, **`docs/`**: contracts, evaluation metadata, exploratory work, documentation

## Quickstart (dev)

Create and activate a virtualenv, then run:

```bash
python -m pip install -U pip
python -m pip install -e ".[dev,test]"
pytest -v
```

To skip editable installs, run tests via:

```bash
PYTHONPATH=src pytest -v
```

## Running the Pipeline

Run the synthesis pipeline on test data with the provided script.

### 1. Committee Strategy

```bash
PYTHONPATH=src python scripts/test_pipeline.py \
    --responses tests/fixtures/experts/ai_education_q1/all_responses.yaml \
    --question tests/fixtures/experts/ai_education_q1/question.yaml \
    --output artefacts/test_run_committee \
    --method committee
```

### 2. Diffusion Strategy (TTD) - DEFAULT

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

Set all configuration through environment variables. The repo commits no secrets.

- **`CONSENSUS_MODEL`**: model identifier used by the LLM client (default: `google/gemini-2.5-flash`)
- **`CONSENSUS_TIMEOUT`**: request timeout seconds (default: `60`)
- **`CONSENSUS_MAX_RETRIES`**: retry attempts (default: `3`)
- **`CONSENSUS_MAX_TOKENS`**: max response tokens (default: `128000`)
- **`OPENROUTER_API_KEY`**: OpenRouter API key (required for the OpenRouter adapter)

## Outputs / artefacts

The pipeline writes synthesis artefacts to:

`artefacts/<study>/<round>/<question>/<timestamp>.yaml`

Each artefact should carry provenance fields: `schema_version`, `generated_at`, `model`, `prompt_version`, and `code_version`.

## Status

The core pipeline is **functional and tested** (569 unit tests). Both Committee (K=5) and TTD strategies run end-to-end. Diffusion (TTD) is the default. Use it when you need structured synthesis with deliberation records, counterarguments, graduated agreement levels, and minority position tracking. The single-prompt strategy works as a fast baseline.

## License

Copyright (c) 2026 Axiotic.

This project is licensed under the Creative Commons Attribution 4.0 International License.

[![License: CC BY 4.0](https://licensebuttons.net/l/by/4.0/88x31.png)](https://creativecommons.org/licenses/by/4.0/)
