# Consensus — Architecture Map

## Module overview

```
src/consensus/
├── __init__.py              # Package root
├── config.py                # LLMConfig, OutputConfig, SamplingConfig, LoggingConfig
├── logging_utils.py         # Context-aware LLM logging
├── domain/
│   ├── models.py            # Core data models (Claim, Synthesis, Graph, etc.)
│   └── errors.py            # ConsensusError hierarchy
├── io/
│   ├── yaml_io.py           # Deterministic YAML load/save
│   ├── xml_io.py            # Partial XML parsing for OOB
│   └── checkpoints.py       # TTD checkpoint management
├── llm/
│   ├── client.py            # Abstract LLMClient (sync + async)
│   └── openrouter.py        # OpenRouter adapter
├── summarise/
│   ├── pipeline.py          # SynthesisPipeline orchestrator
│   ├── strategies.py        # Diffusion / SinglePrompt / Committee strategies
│   ├── prompts.py           # Mustache template renderer
│   └── template_utils.py    # Format helpers for template context
└── diffusion/
    ├── runner.py            # TTDRunner — main diffusion loop
    ├── state.py             # DiffusionState + DenoiseStep tracking
    ├── state_io.py          # State serialization
    ├── protocols.py         # Protocol interfaces (DraftGenerator, Retriever, etc.)
    ├── fitness.py           # NSGA-II fitness evaluation + Pareto selection
    ├── graph_tasks.py       # Graph draft generation, denoising, merging
    ├── synthesis_tasks.py   # Synthesis draft generation, denoising, merging
    ├── narrative_tasks.py   # Narrative generation + denoising
    ├── resolver.py          # LLM-based gap identification + resolution
    └── retrieval.py         # Hybrid/Graph/Response retrievers
```

## Data flow

```
Expert Responses (YAML)
    ↓
SynthesisPipeline.run()
    ↓ (selects strategy)
┌─────────────────────────────────────────────┐
│ DiffusionStrategy (3-stage TTD) - DEFAULT           │
│  Stage 1: Graph Extraction                  │
│    GraphDraftGenerator → ArgumentationGraph  │
│    TTDRunner (evolve + NSGA-II select)      │
│  Stage 2: Synthesis Generation              │
│    SynthesisDraftGenerator → Synthesis       │
│    TTDRunner (evolve + NSGA-II select)      │
│  Stage 3: Narrative Generation              │
│    NarrativeDraftGenerator → str             │
│    TTDRunner (evolve + NSGA-II select)      │
├─────────────────────────────────────────────┤
│ SinglePromptStrategy (one-shot baseline)    │
│  Single LLM call → parse XML → Synthesis    │
├─────────────────────────────────────────────┤
│ CommitteeStrategy (multi-agent)    │
└─────────────────────────────────────────────┘
    ↓
Synthesis (run) / PipelineResult (run_full: Synthesis + Graph + Narrative + Provenance)
    ↓
Versioned YAML artefact
```

## Core domain models

| Model | Fields | Purpose |
|-------|--------|---------|
| `ExpertResponse` | source_id, text, metadata | Raw expert input |
| `Claim` | id, text, sources[], confidence, uncertainty | Atomic synthesised claim |
| `SourceReference` | source_id, quote, context | Traceability link |
| `Synthesis` | claims[], methodology, provenance | Complete synthesis output |
| `GraphNode` | id, label, type, evidence | Argumentation node |
| `GraphEdge` | source, target, relation, weight | Argumentation edge |
| `ArgumentationGraph` | nodes[], edges[], metadata | Full argument structure |
| `PipelineResult` | synthesis, graph, narrative, provenance | Final deliverable |

## TTD (test-time diffusion) pipeline

1. **Draft** — Generate N candidate drafts with diverse sampling params
2. **Evaluate** — Score each on multiple dimensions via LLM rubrics
3. **Select** — NSGA-II multi-objective selection (Pareto fronts + crowding distance)
4. **Denoise** — Identify gaps → retrieve evidence → resolve gaps
5. **Repeat** for `max_steps` iterations
6. **Merge** — Combine top candidates into final output

## Key protocols (interfaces)

- `DraftGenerator[T]` — generate initial drafts
- `FitnessEvaluator[T]` — score drafts on dimensions
- `GapIdentifier[T]` — find weaknesses in a draft
- `Retriever` — fetch supporting evidence for gaps
- `GapResolver[T]` — refine draft with retrieved evidence
- `Merger[T]` — combine multiple candidates

All protocols are generic over T (ArgumentationGraph | Synthesis | str).

## System overview

Consensus is a library-first Python package. It turns a panel of expert
responses into a verified, quote-grounded synthesis. The entry point is
`SynthesisPipeline.run(context, responses)` in
`src/consensus/summarise/pipeline.py`. The pipeline picks one of three
strategies (`CommitteeStrategy`, `DiffusionStrategy`, `SinglePromptStrategy`)
and feeds the result through a shared post-processing chain: normalise
source IDs → resolve quotes → verify quotes → coverage gate → revision →
citations → minority reports.

All LLM access is provider-agnostic. `OpenRouterClient`
(`src/consensus/llm/openrouter.py`) and `JinaEmbeddingClient`
(`src/consensus/llm/embedding.py`) both use stdlib `urllib.request`, so the
library has no third-party HTTP dependency. The pipeline runs on a
single-threaded `asyncio` loop. Parallelism inside a strategy comes from
`asyncio.gather`. The pipeline returns a frozen `PipelineResult` and writes
a versioned YAML artefact to local disk.

## Layers

The package has five dependency-ordered layers under `src/consensus/`.
Inner layers do not import outer ones.

| Layer | Path | Purpose | Depends on |
|-------|------|---------|------------|
| Domain | `src/consensus/domain/` | Frozen value types: `Claim`, `Synthesis`, `ArgumentationGraph`, `ExpertResponse`, plus `ConsensusError` hierarchy. | stdlib only |
| I/O | `src/consensus/io/` | YAML, XML, Cypher serialisation; `CheckpointManager` for resumable runs. | domain |
| LLM | `src/consensus/llm/` | Provider-agnostic `LLMClient` and `EmbeddingClient` ABCs, OpenRouter + Jina adapters, `CostTracker`. | domain, config |
| Diffusion | `src/consensus/diffusion/` | Generic `TTDRunner[T]`, stage-specific task modules, retrievers, embedding index, fitness evaluator. | llm, domain, io |
| Synthesis | `src/consensus/summarise/` | Strategies, `SynthesisPipeline` façade, prompt rendering, committee orchestration, post-processing. | every layer below |

Two cross-cutting modules sit beside the layers. Both Committee and
Diffusion use them: `src/consensus/resolution/quote_resolver.py` (LLM-driven
quote resolution) and `src/consensus/verification/quote_verifier.py`
(rapidfuzz-backed verbatim check). `logging_utils.py` and `config.py` are
ambient utilities used at every layer.

## Directory structure rationale

The top-level split separates the installable library from everything else.

- `src/consensus/` — the only installable code. One subpackage per layer
  (`domain/`, `io/`, `llm/`, `diffusion/`, `summarise/`). No scripts,
  fixtures, or experiment outputs live here. The `src/` layout keeps
  imports honest: tests cannot rely on cwd-based discovery by accident.
- `prompts/` — all Mustache templates, versioned by subdirectory
  (`prompts/diffusion/v1/`, `prompts/summarise/v1/`). Bumping the version
  directory rather than editing in place lets each artefact record its
  `prompt_version` for reproducibility. Partials take an underscore prefix
  (`_persona.mustache`).
- `tests/` — pytest tree with `unit/`, `integration/`, `golden/`, and
  `fixtures/`. Unit tests mirror module paths. Fixtures live under
  `tests/fixtures/experts/<question>/`.
- `scripts/` — experiment drivers, fixture generators, batch shell runners.
  Anything outside the library API lives here.
- `artefacts/`, `artifacts/`, `runs/` — pipeline outputs. Both spellings of
  artefacts/artifacts exist in the tree and are not duplicates of each
  other. `runs/` holds numbered experiment snapshots. The output sink
  duplication is recorded as known tech debt.
- `docs/`, `research/`, `eval/` — design notes, research notes, evaluation
  metadata. Detailed design sub-docs live under `docs/architecture/`.
- `schemas/yaml/`, `experiments/`, `.planning/` — schema notes, ad-hoc
  experiment data, GSD workflow artefacts.

Repository root carries `pyproject.toml` (PEP 621 + mypy + ruff + pytest
config colocated, the single source of dependencies), `setup_env.sh` for
conda bootstrap, `LICENSE` (CC BY 4.0), and one top-level runner
`run_n50_ttdr_e2e.py`.

## Architectural constraints

- **Threading model.** A single-threaded `asyncio` event loop drives the
  pipeline. Shared state like `CostTracker` is lock-free by design. The
  comment at `src/consensus/llm/cost_tracker.py:55` records the invariant.
  Sub-tasks use only `asyncio.gather` and `asyncio.create_task`. Blocking
  stdlib calls move onto the loop via `asyncio.to_thread`
  (`openrouter.py:93`).
- **Immutability.** Every domain dataclass is `@dataclass(frozen=True)`.
  Collections default to `tuple[...]` via `field(default_factory=tuple)`.
  Updates flow through `dataclasses.replace(obj, field=…)`.
  `SCHEMA_VERSION = "1.0"` in `src/consensus/domain/models.py` pins the
  artefact schema.
- **No global state at the package boundary.** Callers inject
  configuration via `LLMConfig`, `EmbeddingConfig`, and `OutputConfig`
  dataclasses (`src/consensus/config.py`), plus `TTDConfig`
  (`src/consensus/diffusion/runner.py`). The only ambient state is
  contextvars in `logging_utils.py`. They tag log lines with trajectory
  and stage labels.
- **Provider neutrality.** The library only knows about OpenRouter and
  Jina. Model id is data, set per call via the `CONSENSUS_MODEL` env var.
  A new provider takes a single new `LLMClient` subclass. No caller
  changes are needed.
- **No third-party HTTP client.** Both adapters use `urllib.request` only.
  This keeps the dependency graph minimal. The cost is hand-rolled retry,
  backoff, and 429 handling (`openrouter.py:90-111`).
- **Strict typing.** `mypy --strict` is on: `disallow_untyped_defs`,
  `disallow_any_generics`, `no_implicit_optional`, `warn_return_any`.
  Every non-`__init__` module starts with `from __future__ import
  annotations`.
- **Quote provenance is a hard invariant.** Every claim source flows
  through `_normalise_source_ids` → `QuoteResolver` → `verify_quote` →
  coverage gate → optional revision pass. A claim counts as verified only
  after a rapidfuzz match against the original expert response. The
  pipeline keeps failures with `verification_status='failed'`/`'absent'`
  rather than dropping them silently.
- **Protocol-driven seams.** `LLMClient`, `EmbeddingClient`,
  `SynthesisStrategy`, `SynthesisContext`, and every TTD building block
  (`DraftGenerator`, `GapIdentifier`, `GapResolver`, `Retriever`, `Merger`,
  `FitnessEvaluator`) are `typing.Protocol`s or `abc.ABC`s. New stages and
  providers plug in without touching callers.

## Entry points

**Library API** (`src/consensus/`):

- `consensus.summarise.pipeline.SynthesisPipeline(...)` — primary entry.
  `run(context, responses)` returns a `Synthesis`. `run_full(context, responses)`
  returns a `PipelineResult`.
- `consensus.config.LLMConfig.from_env()` /
  `consensus.config.EmbeddingConfig.from_env()` — load config from
  environment variables (`OPENROUTER_API_KEY`, `CONSENSUS_MODEL`,
  `JINA_API_KEY`, plus optional tuning knobs).
- `consensus.io.yaml_io.{load_yaml, save_yaml}` — deterministic YAML
  serialisation for fixtures and artefacts.
- `consensus.configure_logging` — the only re-export from
  `consensus/__init__.py`.

**Scripts** (repo `scripts/` and root):

- `run_n50_ttdr_e2e.py` (repo root) — full N=50 TTD end-to-end runner.
- `scripts/test_pipeline.py` — committee / diffusion / single_prompt smoke
  runner against a fixture.
- `scripts/run_n50_e2e.py`, `scripts/mobius_*.py`,
  `scripts/reconstruction_*.py` — experiment drivers.
- `scripts/generate_experts/` — synthetic expert panel generator package.
  Tarot-seeded two-stage pipeline (persona → response in voice). See
  `docs/DATA-GENERATION.md`.

**Shell drivers** (`scripts/`):

- `run_h2h_v{2,3,4}.sh` — head-to-head batch runners.
- `run_stoch_batch*.sh`, `run_remaining_stoch.sh` — stochasticity batches.

`setup_env.sh` at the repo root bootstraps the conda env.
