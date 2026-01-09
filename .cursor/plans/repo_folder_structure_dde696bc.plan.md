---
name: Repo folder structure
overview: Establish a Python `src/`-layout repo structure aligned with your Delphi summarisation layering rules, while cleanly separating core library code from artefacts and evaluation/research materials.
todos:
  - id: scaffold-dirs
    content: Create `src/consensus/` package with `io/`, `domain/`, `llm/`, `summarise/` and minimal module stubs.
    status: completed
  - id: packaging-basics
    content: Add `pyproject.toml` and minimal config for running tests/linting in Python.
    status: completed
    dependencies:
      - scaffold-dirs
  - id: gitignore-artefacts
    content: Add `.gitignore` entries so `artefacts/` is excluded by default (with optional placeholder to keep the directory).
    status: completed
  - id: prompt-versioning
    content: Add `prompts/summarise/v1/` and define a `prompt_version` convention that maps to these files.
    status: completed
  - id: test-skeleton
    content: Create `tests/unit/`, `tests/golden/`, and `tests/fixtures/` with a minimal structure for contract/golden testing.
    status: completed
    dependencies:
      - scaffold-dirs
---

# Folder structure for consensus

## Proposed top-level tree (Python library-only, `src/` layout)

```
.cursor/
  rules/

src/
  consensus/
    __init__.py
    config.py
    io/
    domain/
    llm/
    summarise/

tests/
  unit/
  golden/
  fixtures/

prompts/
  summarise/
    v1/

schemas/
  yaml/

artefacts/

eval/

research/

docs/

scripts/
```

## Why this structure (and how it maps to your rules)

- **`src/consensus/`**: keeps the core library import-safe and packaging-friendly (avoids “import from repo root” pitfalls). This is where the rule-mandated layers live.
  - **`src/consensus/io/`**: YAML load/save, file handling, deterministic YAML formatting.
  - **`src/consensus/domain/`**: typed models, schema versions, validation, error types.
  - **`src/consensus/llm/`**: provider-agnostic interface + adapters (OpenAI + Gemini; and OpenRouter if you want a single gateway).
  - **`src/consensus/summarise/`**: orchestration pipeline (prepare → call LLM → validate → emit) and synthesis policies (“no novel claims”, preserve dissent).
  - **`src/consensus/config.py`**: env-var config (model name, timeouts, retries, max tokens), no secrets committed.

- **`tests/`**: split to support both fast unit tests and high-signal golden/contract tests.
  - **`tests/unit/`**: pure logic tests (validation, ID stability, YAML formatting).
  - **`tests/golden/`**: fixtures + expected synthesis YAML outputs to enforce determinism + traceability.
  - **`tests/fixtures/`**: input YAML examples and synthetic expert responses.

- **`prompts/`**: versioned prompt templates (e.g. `prompts/summarise/v1/...`) so `prompt_version` can be a real version string and diffs are explicit.
  - Keeping prompts outside `src/` makes them easy to review/edit; we’ll ensure they’re referenced by version and (later) packaged or copied for runtime.

- **`schemas/`**: human-readable YAML contract docs and/or exported schemas (e.g., JSON Schema) to support forward evolution and external review.

- **`artefacts/`**: immutable synthesis outputs, written to versioned paths, **gitignored by default** (your choice), but still standardized for reproducibility.

- **`eval/`** and **`research/`**: keeps evaluation metadata and exploratory work separate from core library code, matching your evaluation discipline.

- **`docs/`**: architecture notes, methodology notes, schema evolution rationale.

- **`scripts/`**: optional developer utilities (one-off dataset prep, fixture generation) without polluting library APIs.

## Policy defaults baked into the structure

- **Traceability-first**: golden tests and schemas make it hard to regress on claim→source→quote requirements.
- **Versionability**: prompts + artefacts versioning are first-class directories, supporting diff-based iteration across Delphi rounds.
- **Separation of concerns**: core library stays clean; research/eval remain isolated.

## Decisions we’ve already locked in (from your answers)

- **Language**: Python
- **Entrypoint**: library-only for now (no CLI required immediately)
- **Packaging**: `src/` layout
- **Artefacts**: written under `artefacts/` but gitignored by default
- Prompts shoudl sit in mustach templates in a prompts folder which we can the parse at runtime to make managing the prompts and there cimposable parts much easier

## Implementation todos (after you approve)

- **scaffold-dirs**: Create the directory tree and minimal `__init__.py` files under `src/consensus/`.
- **packaging-basics**: Add `pyproject.toml` (minimal deps) and a basic test runner config.
- **gitignore-artefacts**: Add `.gitignore` rules for `artefacts/` (with an optional `.keep` placeholder).
- **prompt-versioning**: Add `prompts/summarise/v1/` and a convention for `prompt_version` strings.
- **test-skeleton**: Add `tests/unit/` + `tests/golden/` scaffolding and a place for fixtures.