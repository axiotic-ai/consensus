# Symphonia — Architecture Map

> Auto-generated 2026-02-20. 29 modules, 7,295 lines Python.

## Module Overview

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

## Data Flow

```
Expert Responses (YAML)
    ↓
SynthesisPipeline.run()
    ↓ (selects strategy)
┌─────────────────────────────────────────────┐
│ DiffusionStrategy (3-stage TTD)             │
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
│ CommitteeStrategy (planned, not implemented)│
└─────────────────────────────────────────────┘
    ↓
PipelineResult (Synthesis + Graph + Narrative + Provenance)
    ↓
Versioned YAML artefact
```

## Core Domain Models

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

## TTD (Test-Time Diffusion) Pipeline

1. **Draft** — Generate N candidate drafts with diverse sampling params
2. **Evaluate** — Score each on multiple dimensions via LLM rubrics
3. **Select** — NSGA-II multi-objective selection (Pareto fronts + crowding distance)
4. **Denoise** — Identify gaps → retrieve evidence → resolve gaps
5. **Repeat** for `max_steps` iterations
6. **Merge** — Combine top candidates into final output

## Key Protocols (interfaces)

- `DraftGenerator[T]` — generate initial drafts
- `FitnessEvaluator[T]` — score drafts on dimensions
- `GapIdentifier[T]` — find weaknesses in a draft
- `Retriever` — fetch supporting evidence for gaps
- `GapResolver[T]` — refine draft with retrieved evidence
- `Merger[T]` — combine multiple candidates

All protocols are generic over T (ArgumentationGraph | Synthesis | str).
