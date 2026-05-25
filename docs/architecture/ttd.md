# Test-Time Diffusion (TTD) Strategy

**Note**: This document specifically details the **Diffusion Strategy**. The consensus engine now supports multiple strategies (including Single Prompt and Committee), but TTD remains the core reference implementation for high-quality, traceable synthesis.

## Overview

The Test-Time Diffusion (TTD) module implements iterative refinement for generating argumentation graphs and syntheses. It is inspired by the TTD-DR framework from Google's "Deep Researcher with Test-Time Diffusion" ([arxiv.org/abs/2507.16075](https://arxiv.org/abs/2507.16075)).

**Key insight**: Rather than generating artefacts in a single LLM call, TTD treats generation as an iterative (agentic) "denoising" process — starting from a rough draft and progressively refining it using targeted retrieval.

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
┌─────────────────────────────────────────────────────────────────────────┐
│                           TTDRunner[T]                                  │
│                                                                         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │   Draft 1    │    │   Draft 2    │    │   Draft N    │              │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘              │
│         │                   │                   │                       │
│         ▼                   ▼                   ▼                       │
│  ┌──────────────────────────────────────────────────────────┐          │
│  │              Agentic Pipeline (S steps)                  │          │
│  │                                                           │          │
│  │   ┌─────────────────────────────────────────┐            │          │
│  │   │  FitnessEvaluator (6 parallel judges)   │            │          │
│  │   │  ┌──────┐ ┌──────┐ ┌──────┐             │            │          │
│  │   │  │Judge1│ │Judge2│ │ ... │             │            │          │
│  │   │  └──┬───┘ └──┬───┘ └──┬──┘             │            │          │
│  │   │     └────────┴────────┘                 │            │          │
│  │   │              │                           │            │          │
│  │   │              ▼                           │            │          │
│  │   │     ┌─────────────────┐                 │            │          │
│  │   │     │  Assemble       │                 │            │          │
│  │   │     │  Feedback Doc   │                 │            │          │
│  │   │     └─────────────────┘                 │            │          │
│  │   └─────────────────────────────────────────┘            │          │
│  │                  │                                        │          │
│  │                  ▼                                        │          │
│  │         ┌─────────────────┐                              │          │
│  │         │  GapIdentifier  │  ← identifies gaps AND       │          │
│  │         │  (LLM call)     │    generates queries         │          │
│  │         └────────┬────────┘                              │          │
│  │                  │                                        │          │
│  │                  ▼                                        │          │
│  │         ┌─────────────────┐                              │          │
│  │         │   Retriever     │  ← executes queries against  │          │
│  │         │                 │    graph/responses           │          │
│  │         └────────┬────────┘                              │          │
│  │                  │                                        │          │
│  │                  ▼                                        │          │
│  │         ┌─────────────────┐                              │          │
│  │         │  GapResolver    │  ← synthesizes retrieved     │          │
│  │         │  (LLM call)     │    content into draft        │          │
│  │         └─────────────────┘                              │          │
│  │                                                           │          │
│  └──────────────────────────────────────────────────────────┘          │
│         │                   │                   │                       │
│         ▼                   ▼                   ▼                       │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │  Refined 1   │    │  Refined 2   │    │  Refined N   │              │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘              │
│         │                   │                   │                       │
│         │                   ▼                   │                       │
│         │            ┌─────────────┐            │                       │
│         │            │  NSGA-II    │            │                       │
│         └───────────▶│  Selection  │◀───────────┘                       │
│                      │ (Pareto)    │                                    │
│                      └──────┬──────┘                                    │
│                             │                                           │
│                             ▼                                           │
│                      ┌─────────────┐                                    │
│                      │   Merger    │                                    │
│                      └──────┬──────┘                                    │
│                             │                                           │
│                             ▼                                           │
│                     Final Artefact                                      │
└─────────────────────────────────────────────────────────────────────────┘

              ┌──────────────────────────────────────┐
              │         Retriever                    │
              │  ┌───────────┐ ┌─────────────┐       │
              │  │   Graph   │ │ Raw         │       │
              │  │   Nodes   │ │ Responses   │       │
              │  └───────────┘ └─────────────┘       │
              └──────────────────────────────────────┘

              ┌──────────────────────────────────────┐
              │    Fitness Evaluator                 │
              │  (6 dimension-specific judges)       │
              └──────────────────────────────────────┘
```

## Components

### TTDRunner

The main orchestrator. Generic over artefact type `T` (either `ArgumentationGraph` or `Synthesis`).

```python
ttd: TTDRunner[Synthesis] = TTDRunner(
    draft_generator=SynthesisDraftGenerator(...),
    gap_identifier=LLMGapIdentifier(...),
    retriever=HybridRetriever(),
    gap_resolver=LLMGapResolver(...),
    merger=SynthesisMerger(),
    config=TTDConfig(n_initial_drafts=3, n_denoise_steps=2),
    fitness_evaluator=LLMFitnessEvaluator(...),  # Optional
)
result = ttd.run(question, responses, graph=existing_graph)
```

### Protocols (Agentic Pipeline)

| Protocol | Responsibility | LLM Call? |
|----------|----------------|-----------|
| `FitnessEvaluator[T]` | Score draft on 6 dimensions, generate feedback | Yes (6 parallel) |
| `GapIdentifier[T]` | Identify gaps AND generate retrieval queries | Yes |
| `Retriever` | Execute queries against graph/responses | No |
| `GapResolver[T]` | Synthesize retrieved content into draft | Yes |
| `DraftGenerator[T]` | Generate N initial drafts from expert responses | Yes |
| `Merger[T]` | Combine N refined candidates into a single artefact | Yes |

### Data Classes

| Class | Purpose |
|-------|---------|
| `IdentifiedGap` | Gap description + retrieval query pair |
| `RetrievalResult` | Content + source_id + relevance score |
| `FitnessEvaluation` | 6 dimension scores + feedback generation |
| `FitnessScore` | Score + rationale + suggestions for one dimension |

### State Tracking

`DiffusionState[T]` tracks each trajectory:

- `trajectory_id`: Unique identifier
- `current_draft`: Latest version
- `steps`: List of `DenoiseStep` records (for audit)
- `is_complete`: Whether all steps have run

`DenoiseStep` records what happened at each step:

- Gaps identified (descriptions)
- Retrieval queries issued
- Items retrieved
- Changes summary
- Fitness evaluation (if enabled)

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
        
Results ranked by embeddings
```

Configurable weights:
- `graph_weight`: Preference for graph-sourced results (default 0.6)
- `response_weight`: Preference for response-sourced results (default 0.4)

## Integration with Pipeline

The `DiffusionStrategy` executes two TTD runs in sequence:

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
    n_initial_drafts: int = 3           # Parallel candidates
    n_denoise_steps: int = 3            # Refinement iterations
    retrieval_top_k: int = 25           # Items retrieved per step
    parallel_execution: bool = False    # Sequential by default for simplicity
    use_fitness_feedback: bool = True   # Include fitness in denoising
    use_nsga2_selection: bool = True    # Use Pareto selection at merge
    fitness_threshold: int = 3          # Scores <= this get feedback
```

**Tradeoffs**:
- More drafts → better coverage, higher cost
- More steps → better refinement, diminishing returns
- Higher top_k → more context, potential noise
- Fitness evaluation → better guidance, additional LLM calls

## Fitness Evaluation (LLM-as-Judge)

Each denoising step can optionally evaluate the draft using **dimension-specific LLM judges** with explicit rubrics.

### Multi-Prompt Architecture

Instead of a single monolithic judge, fitness evaluation uses **6 separate prompts** (one per dimension):

**Benefits**:
- Focused evaluation with less cognitive load per LLM call
- Enables **parallel evaluation** of all dimensions (6 concurrent calls)
- Clearer prompts with evolutionary framing
- Easier to iterate and improve individual dimension rubrics
- More actionable, dimension-specific feedback

### Fitness Dimensions

| Dimension | Description | Hard Constraint |
|-----------|-------------|-----------------|
| `groundedness` | Every claim has verbatim evidence | Yes (must score ≥4) |
| `coverage` | All major content from sources represented | No |
| `atomicity` | Each claim is a single proposition | No |
| `non_redundancy` | Claims are distinct without duplication | No |
| `relation_coherence` | Edges/agreement levels are justified | No |
| `dissent_preservation` | Conflicting viewpoints are preserved | No |

### Rubric Structure (9-band → 1-5 scale)

Each dimension uses a **criterion-referenced 9-band rubric** (inspired by IELTS academic writing assessment):

| Band Range | Output Score | Quality Level |
|------------|--------------|---------------|
| 9, 8 | 5 | Exceptional |
| 7, 6 | 4 | Good |
| 5 | 3 | Acceptable |
| 4, 3 | 2 | Below Standard |
| 2, 1 | 1 | Inadequate |

Each band has **detailed descriptors** with specific indicators to check.

### Evolutionary Feedback Loop

```
┌─────────────┐
│   Draft     │
└──────┬──────┘
       │
       ├──────▶ Judge: Groundedness ──┐
       ├──────▶ Judge: Coverage ───────┤
       ├──────▶ Judge: Atomicity ──────┤ 6 parallel LLM calls
       ├──────▶ Judge: Non-Redundancy ─┤ (one per dimension)
       ├──────▶ Judge: Relation ───────┤
       └──────▶ Judge: Dissent ────────┘
                      │
                      ▼
              ┌──────────────────┐
              │ FitnessEvaluation│
              │  - 6 dimension   │
              │    scores        │
              │  - rationales    │
              │  - suggestions   │
              └────────┬─────────┘
                       │
                       ▼
              ┌─────────────────────┐
              │  .to_feedback()     │
              │  → Evolutionary     │
              │    Feedback Doc     │
              └────────┬────────────┘
                       │
                       ▼
              ┌─────────────────────┐
              │ Denoiser Prompt     │
              │ + fitness_feedback  │
              └─────────────────────┘
```

### Evolutionary Framing

Each dimension-specific prompt includes **evolutionary framing**:

> "You are one fitness evaluator in a multi-objective evolutionary system.
> Your feedback will guide the next generation of candidate [graphs/syntheses].
> Think of this as communicating with future iterations..."

This helps the LLM understand:
- Its role is to provide **actionable feedback** for the next iteration
- The draft will **evolve** based on this feedback
- It's part of a **multi-objective optimization** (other dimensions assessed separately)
- Feedback should be **specific and constructive**

### Assembled Feedback Document

After all 6 dimensions are evaluated, results are assembled into a comprehensive **Evolutionary Feedback Document**:

```markdown
# Fitness Evaluation for Next Generation

This evaluation was performed as part of an evolutionary optimization process.
Your task is to address the identified weaknesses while maintaining strengths.

## ⚠️ CRITICAL: Validity Failure (if applicable)
**Groundedness score: 3/5** (requires ≥4 for validity)
[Detailed rationale and priority actions]

## Fitness Score Summary

| Dimension | Score | Status |
|-----------|-------|--------|
| Groundedness | 3/5 | ❌ Weak |
| Coverage | 4/5 | ✓ Good |
| Atomicity | 3/5 | ⚠️ Needs Work |
...

## Priority Improvements (Score ≤ 3)

### 1. Groundedness (Score: 3/5)

**Assessment**: [Detailed rationale from LLM judge]

**Actionable Steps**:
- [Specific suggestion 1]
- [Specific suggestion 2]

### 2. Atomicity (Score: 3/5)
...

## Strengths to Preserve

- **Coverage** (4/5): [Brief rationale]...

---

## Evolutionary Guidance

This feedback represents one generation in an iterative refinement process.
Use the actionable steps above to evolve this draft toward higher fitness.
Future evaluations will assess whether these improvements have been made.
```

This document is injected into the denoiser prompt as `{{fitness_feedback}}`.

### NSGA-II Selection

After all trajectories complete, NSGA-II ranks candidates by Pareto dominance:

```python
# Pareto dominance: A dominates B if
# - A >= B on ALL dimensions
# - A > B on AT LEAST ONE dimension

Candidate A: (5, 5, 4, 4, 5, 4)  ←─┐
Candidate B: (5, 4, 4, 4, 5, 4)    │ A dominates B
                                   │
Front 0: [A, C]  ← Non-dominated (neither dominates the other)
Front 1: [B]     ← Dominated by front 0
```

Selection takes candidates from front 0 for merging, discarding dominated candidates.

## Prompt Templates

Located in `prompts/diffusion/v1/`.

> **Note on layout changes**: The original design had separate `*_draft`, `*_denoise`, and `*_merge` prompts at the top of `prompts/diffusion/v1/`. The current layout consolidates these into per-stage subdirectories. Drafting is a single prompt per stage. Denoising is split into gap identification and gap resolution (with a patch-style variant). Merging no longer has a dedicated prompt — merger components combine candidates programmatically.

### Generation & Refinement (Graph)

| Template | Purpose |
|----------|---------|
| `graph/extraction_single.mustache` | Initial extraction prompt (replaces former `graph_draft.mustache`) |
| `graph/gap_identify.mustache` | Identify gaps for denoising (part of former `graph_denoise.mustache`) |
| `graph/gap_resolve.mustache` | Resolve identified gaps (part of former `graph_denoise.mustache`) |
| `graph/gap_resolve_patch.mustache` | Patch-style gap resolution variant |
| `graph/resolution.mustache` | Resolution step for graph refinement |
| _(no dedicated merge prompt)_ | Multi-graph merging is now programmatic; former `graph_merge.mustache` was removed |

### Generation & Refinement (Synthesis)

| Template | Purpose |
|----------|---------|
| `synthesis/draft_graph.mustache` | Initial synthesis prompt used by `SynthesisDraftGenerator` (see `synthesis_tasks.py:133`); replaces former `synthesis_draft.mustache` |
| `synthesis/draft.mustache` | Alternate synthesis draft prompt |
| `synthesis/gap_identify.mustache` | Identify gaps for denoising (part of former `synthesis_denoise.mustache`) |
| `synthesis/gap_resolve.mustache` | Resolve identified gaps (part of former `synthesis_denoise.mustache`) |
| `synthesis/gap_resolve_patch.mustache` | Patch-style gap resolution variant |
| `synthesis/quote_resolve.mustache` | Quote-level resolution for synthesis refinement |
| _(no dedicated merge prompt)_ | Multi-synthesis merging is now programmatic; former `synthesis_merge.mustache` was removed |

### Fitness Evaluation (Graph)

| Template | Dimension |
|----------|-----------|
| `graph/fitness_evaluation/groundedness.mustache` | Claim-to-evidence anchoring (hard constraint) |
| `graph/fitness_evaluation/coverage.mustache` | Proportional source representation |
| `graph/fitness_evaluation/atomicity.mustache` | Single-proposition claims |
| `graph/fitness_evaluation/non_redundancy.mustache` | Semantic distinctness |
| `graph/fitness_evaluation/relation_coherence.mustache` | Edge justification and typing |
| `graph/fitness_evaluation/dissent_preservation.mustache` | Explicit conflict representation |

### Fitness Evaluation (Synthesis)

| Template | Dimension |
|----------|-----------|
| `synthesis/fitness_evaluation/faithfulness.mustache` | Source accuracy (hard constraint) |
| `synthesis/fitness_evaluation/structural_clarity.mustache` | Logical organization |
| `synthesis/fitness_evaluation/dissent_visibility.mustache` | Disagreement prominence |
| `synthesis/fitness_evaluation/neutrality.mustache` | Absence of advocacy |
| `synthesis/fitness_evaluation/traceability.mustache` | Citation completeness |
| `synthesis/fitness_evaluation/completeness.mustache` | Question/source coverage |

## Audit Trail

Every run produces a trace via `DiffusionState.get_trace()`:

```python
[
    {
        "step": 0,
        "timestamp": "2026-01-09T10:30:00Z",
        "gaps_count": 3,
        "retrieved_count": 8,
        "changes_summary": "Step 0: refined; addressed weak dimensions: coverage, atomicity",
        "fitness": {
            "groundedness": 4,
            "coverage": 3,
            "atomicity": 3,
            "non_redundancy": 4,
            "relation_coherence": 4,
            "dissent_preservation": 4
        }
    },
    {
        "step": 1,
        "timestamp": "2026-01-09T10:30:15Z",
        "gaps_count": 1,
        "retrieved_count": 4,
        "changes_summary": "Step 1: refined; addressed weak dimensions: groundedness",
        "fitness": {
            "groundedness": 5,
            "coverage": 4,
            "atomicity": 4,
            "non_redundancy": 4,
            "relation_coherence": 5,
            "dissent_preservation": 4
        }
    }
]
```

## Implemented Features

- ✅ **Multi-prompt fitness evaluation**: Each dimension evaluated independently
- ✅ **Evolutionary framing**: Prompts frame evaluation as communication with future generations
- ✅ **NSGA-II selection**: Pareto-optimal candidate selection
- ✅ **Comprehensive feedback**: Rich evolutionary feedback documents
- ✅ **Audit trail**: Complete trace of denoising steps with fitness scores

## Future Extensions

1. **Parallel fitness evaluation**: Concurrent LLM calls for all 6 dimensions
2. **Embedding-based retrieval**: Replace keyword overlap with semantic search
3. **Async trajectory execution**: Run parallel candidates concurrently
4. **Adaptive step count**: Early-stop when fitness scores plateau
5. **Crowding distance**: Full NSGA-II with diversity preservation within fronts

## References

- Han et al., "Deep Researcher with Test-Time Diffusion" (2025) — [arxiv.org/abs/2507.16075](https://arxiv.org/abs/2507.16075)
- Protocol Section 5.4: Test-Time Diffusion-inspired denoising
- Protocol Section 5.5: Evolutionary synthesis optimisation
