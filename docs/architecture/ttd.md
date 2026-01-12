# Test-Time Diffusion Architecture

## Overview

The Test-Time Diffusion (TTD) module implements iterative refinement for generating argumentation graphs and syntheses. It is inspired by the TTD-DR framework from Google's "Deep Researcher with Test-Time Diffusion" ([arxiv.org/abs/2507.16075](https://arxiv.org/abs/2507.16075)).

**Key insight**: Rather than generating artefacts in a single LLM call, TTD treats generation as an iterative "denoising" process — starting from a rough draft and progressively refining it using targeted retrieval.

## Core Concepts

### Diffusion Analogy

| Diffusion Model | TTD for Synthesis |
|-----------------|-------------------|
| Start with noise | Start with rough draft |
| Denoise over steps | Refine over steps |
| Conditioned on input | Guided by retrieval |
| Single trajectory | Parallel candidates (self-evolution) |

### Self-Evolution

TTD generates **N parallel candidates**, each evolving independently through **S denoising steps**, then merges them into a final artefact. This:

- Explores diverse extraction/synthesis strategies
- Reduces variance through aggregation
- Preserves dissent (different candidates may surface different claims)

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        TTDRunner[T]                                 │
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐          │
│  │   Draft 1    │    │   Draft 2    │    │   Draft N    │          │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘          │
│         │                   │                   │                   │
│         ▼                   ▼                   ▼                   │
│  ┌──────────────────────────────────────────────────────┐          │
│  │              Denoising Loop (S steps)                │          │
│  │                                                      │          │
│  │   ┌─────────────┐     ┌─────────────┐               │          │
│  │   │ identify    │ ──▶ │  retrieve   │               │          │
│  │   │ gaps        │     │  context    │               │          │
│  │   └─────────────┘     └──────┬──────┘               │          │
│  │                              │                       │          │
│  │                              ▼                       │          │
│  │                       ┌─────────────┐               │          │
│  │                       │   denoise   │               │          │
│  │                       │   draft     │               │          │
│  │                       └─────────────┘               │          │
│  └──────────────────────────────────────────────────────┘          │
│         │                   │                   │                   │
│         ▼                   ▼                   ▼                   │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐          │
│  │  Refined 1   │    │  Refined 2   │    │  Refined N   │          │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘          │
│         │                   │                   │                   │
│         └───────────────────┼───────────────────┘                   │
│                             ▼                                       │
│                      ┌─────────────┐                                │
│                      │   Merger    │                                │
│                      └──────┬──────┘                                │
│                             │                                       │
│                             ▼                                       │
│                     Final Artefact                                  │
└─────────────────────────────────────────────────────────────────────┘

              ┌─────────────────────────────────┐
              │         Retriever               │
              │  ┌───────────┐ ┌─────────────┐  │
              │  │   Graph   │ │ Raw         │  │
              │  │   Nodes   │ │ Responses   │  │
              │  └───────────┘ └─────────────┘  │
              └─────────────────────────────────┘
```

## Components

### TTDRunner

The main orchestrator. Generic over artefact type `T` (either `ArgumentationGraph` or `Synthesis`).

```python
ttd: TTDRunner[Synthesis] = TTDRunner(
    draft_generator=SynthesisDraftGenerator(...),
    denoiser=SynthesisDenoiser(...),
    retriever=HybridRetriever(),
    merger=SynthesisMerger(),
    config=TTDConfig(n_initial_drafts=3, n_denoise_steps=2),
)
result = ttd.run(question, responses, graph=existing_graph)
```

### Protocols

| Protocol | Responsibility |
|----------|----------------|
| `DraftGenerator[T]` | Generate N initial drafts from expert responses |
| `Denoiser[T]` | Identify gaps and refine a draft using retrieved context |
| `Retriever` | Fetch relevant content from graph and/or raw responses |
| `Merger[T]` | Combine N refined candidates into a single artefact |

### State Tracking

`DiffusionState[T]` tracks each trajectory:

- `trajectory_id`: Unique identifier
- `current_draft`: Latest version
- `steps`: List of `DenoiseStep` records (for audit)
- `is_complete`: Whether all steps have run

`DenoiseStep` records what happened at each step:

- Gaps identified
- Retrieval queries issued
- Items retrieved
- Changes summary

## Task Implementations

### Graph Extraction

| Component | Implementation |
|-----------|----------------|
| Draft | `GraphDraftGenerator` — extracts claims/evidence from responses |
| Denoise | `GraphDenoiser` — fills gaps, improves atomicity, adds edges |
| Merge | `GraphMerger` — unions nodes, deduplicates by text similarity |

### Synthesis Generation

| Component | Implementation |
|-----------|----------------|
| Draft | `SynthesisDraftGenerator` — generates initial synthesis |
| Denoise | `SynthesisDenoiser` — strengthens evidence, adds counterarguments |
| Merge | `SynthesisMerger` — combines claims, reconciles agreement levels |

## Retrieval

`HybridRetriever` searches both the argumentation graph and raw expert responses:

```
Query: "Missing evidence for claim about funding"
        │
        ├──▶ Graph Nodes ──▶ Matching claims/evidence
        │
        └──▶ Raw Responses ──▶ Matching text spans
        
Results ranked by keyword overlap (production: use embeddings)
```

Configurable weights:
- `graph_weight`: Preference for graph-sourced results (default 0.6)
- `response_weight`: Preference for response-sourced results (default 0.4)

## Integration with Pipeline

`SynthesisPipeline.run_full()` executes two TTD runs in sequence:

```
Expert Responses
      │
      ▼
┌─────────────────┐
│ TTD for Graph   │ ◀── retrieves from responses only
└────────┬────────┘
         │
         ▼
  ArgumentationGraph
         │
         ▼
┌─────────────────┐
│ TTD for Synth   │ ◀── retrieves from graph + responses
└────────┬────────┘
         │
         ▼
    Synthesis
```

## Configuration

```python
@dataclass(frozen=True)
class TTDConfig:
    n_initial_drafts: int = 3      # Parallel candidates
    n_denoise_steps: int = 2       # Refinement iterations
    retrieval_top_k: int = 5       # Items retrieved per step
    parallel_execution: bool = False  # Future: async execution
```

**Tradeoffs**:
- More drafts → better coverage, higher cost
- More steps → better refinement, diminishing returns
- Higher top_k → more context, potential noise

## Prompt Templates

Located in `prompts/diffusion/v1/`:

| Template | Purpose |
|----------|---------|
| `graph_draft.mustache` | Initial extraction prompt |
| `graph_denoise.mustache` | Graph refinement with gaps/context |
| `graph_merge.mustache` | Multi-graph merging |
| `synthesis_draft.mustache` | Initial synthesis prompt |
| `synthesis_denoise.mustache` | Synthesis refinement |
| `synthesis_merge.mustache` | Multi-synthesis merging |

## Audit Trail

Every run produces a trace via `DiffusionState.get_trace()`:

```python
[
    {
        "step": 0,
        "timestamp": "2026-01-09T10:30:00Z",
        "gaps_count": 3,
        "retrieved_count": 8,
        "changes_summary": "Added 2 nodes, linked 3 evidence quotes"
    },
    {
        "step": 1,
        "timestamp": "2026-01-09T10:30:15Z",
        "gaps_count": 1,
        "retrieved_count": 4,
        "changes_summary": "Added counterargument, refined claim atomicity"
    }
]
```

## Future Extensions

1. **Embedding-based retrieval**: Replace keyword overlap with semantic search
2. **Async parallel execution**: Run trajectories concurrently
3. **Adaptive step count**: Early-stop when gaps fall below threshold
4. **Fitness scoring**: NSGA-II for multi-objective optimisation (per protocol)
5. **LLM-as-judge**: Evaluate drafts during evolution to guide selection

## References

- Han et al., "Deep Researcher with Test-Time Diffusion" (2025) — [arxiv.org/abs/2507.16075](https://arxiv.org/abs/2507.16075)
- Protocol Section 5.4: Test-Time Diffusion-inspired denoising
- Protocol Section 5.5: Evolutionary synthesis optimisation

