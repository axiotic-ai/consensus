# Test-Time Diffusion (TTD) Flow

This document describes the Test-Time Diffusion pipeline implemented in the `consensus.diffusion` module, including how each stage works, the parameters that control behavior, and the current implementation status.

## Overview

The TTD pipeline implements an iterative refinement approach inspired by the "Deep Researcher with Test-Time Diffusion" paper. The key insight is that synthesis can be treated as a **denoising process**: start with a "noisy" draft and iteratively refine it using retrieval and fitness-guided feedback.

The pipeline runs three stages sequentially:

1. **Graph Extraction** (`graph_extraction`): Extract an argumentation graph from expert responses
2. **Synthesis Generation** (`synthesis_generation`): Generate a structured synthesis from the graph
3. **Narrative Generation** (`narrative_generation`): Generate cohesive prose from the synthesis

Each stage uses the same generic `TTDRunner` with stage-specific implementations of the protocols.

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           SynthesisPipeline                                 │
│  (orchestrates strategy selection: diffusion / single_prompt / committee)   │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          DiffusionStrategy                                  │
│  (runs three TTD stages: graph → synthesis → narrative)                     │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
           ┌───────────────────────┼───────────────────────┐
           ▼                       ▼                       ▼
┌────────────────────┐  ┌────────────────────┐  ┌────────────────────┐
│   TTDRunner        │  │   TTDRunner        │  │   TTDRunner        │
│   <Graph>          │  │   <Synthesis>      │  │   <str>            │
│                    │  │                    │  │                    │
│ • GraphDraft       │  │ • SynthesisDraft   │  │ • NarrativeDraft   │
│   Generator        │  │   Generator        │  │   Generator        │
│ • GraphDenoiser    │  │ • SynthesisDenoiser│  │ • NarrativeDenoiser│
│ • ResponseRetriever│  │ • HybridRetriever  │  │ • ResponseRetriever│
│ • GraphMerger      │  │ • SynthesisMerger  │  │ • NarrativeMerger  │
│ • GraphFitness     │  │ • SynthesisFitness │  │ • SynthesisFitness │
│   Evaluator        │  │   Evaluator        │  │   Evaluator        │
└────────────────────┘  └────────────────────┘  └────────────────────┘
```

---

## TTDRunner: The Core Loop

The `TTDRunner[T]` is a generic class that implements the TTD loop for any artefact type `T`:

```
TTDRunner.run()
│
├── 1. Generate Initial Drafts (or load from checkpoint)
│   └── DraftGenerator.generate(question, responses, n_drafts)
│
├── 2. Initialize Trajectories
│   └── Create DiffusionState[T] for each draft with:
│       • Trajectory ID (traj_01, traj_02, ...)
│       • Random SamplingConfig (if randomize_sampling=True)
│
├── 3. Evolve Each Trajectory (S denoising steps)
│   │
│   └── For each step:
│       │
│       ├── a. Fitness Evaluation (optional)
│       │   └── FitnessEvaluator.evaluate() → FitnessEvaluation
│       │   └── evaluation.to_feedback() → markdown feedback doc
│       │
│       ├── b. Gap Identification
│       │   └── GapIdentifier.identify(draft, fitness_feedback)
│       │   └── Returns: List[IdentifiedGap] with description + query
│       │
│       ├── c. Retrieval
│       │   └── Retriever.retrieve(query, top_k, graph, responses)
│       │   └── Deduplicate by source_id
│       │
│       ├── d. Gap Resolution
│       │   └── GapResolver.resolve(draft, gaps, retrieved, feedback)
│       │   └── Returns: refined draft
│       │
│       └── e. Record Step + Checkpoint
│           └── state.record_step(...)
│           └── CheckpointManager.save_trajectory(...)
│
├── 4. Weighted-sum Selection (optional, if >1 candidate) <!-- OUTDATED: prior NSGA-II claim. Actual selector is weighted-sum (runner.py:412, runner.py:758). -->
│   └── Evaluate final fitness for all candidates
│   └── Sort by weighted-sum score → select top candidate
│
└── 5. Merge Final Candidates
    └── Merger.merge(candidates) → final artefact
```

---

## Stage 1: Graph Extraction

**Purpose**: Extract an argumentation graph from expert responses, preserving provenance.

### Components

| Component | Implementation | Prompts Used |
|-----------|----------------|--------------|
| DraftGenerator | `GraphDraftGenerator` | `graph/extraction_single.mustache`, `graph/resolution.mustache` |
| GapIdentifier | `GraphDenoiser.identify` | Heuristic (no LLM) |
| GapResolver | `GraphDenoiser.resolve` | Heuristic (no LLM) |
| Retriever | `ResponseOnlyRetriever` | — |
| Merger | `GraphMerger` | Code-only (text deduplication) |
| FitnessEvaluator | `LLMFitnessEvaluator` | `graph/fitness_evaluation/*.mustache` |

### Draft Generation Process

The `GraphDraftGenerator` uses a **map-reduce** approach:

1. **Map Phase**: For each expert response, extract claims/evidence/relationships using `extraction_single.mustache`
   - Runs in parallel (asyncio.gather)
   - Node IDs are namespaced by expert (e.g., `expert_01_c001`)

2. **Merge Phase**: Concatenate all expert graphs

3. **Resolve Phase**: Find cross-expert relationships using `resolution.mustache`
   - Identify identical/similar claims across experts
   - Add cross-expert support/attack edges

### Fitness Dimensions (Graph)

| Dimension | Description | Hard Constraint |
|-----------|-------------|-----------------|
| Groundedness | Every claim has ≥1 verbatim quote | Yes (must ≥4) |
| Coverage | All source content represented | No |
| Atomicity | One proposition per claim | No |
| Non-Redundancy | Claims semantically distinct | No |
| Relation Coherence | Edges have textual justification | No |
| Dissent Preservation | Conflicts explicitly represented | No |

### Current Limitations

- Gap identification uses heuristics, not the `graph/gap_identify.mustache` prompt
- Gap resolution uses heuristics, not the `graph/gap_resolve.mustache` prompt
- Merge uses code heuristics; no dedicated merge prompt exists

---

## Stage 2: Synthesis Generation

**Purpose**: Generate a structured synthesis (claims + agreement/disagreement + uncertainties) from the graph and responses.

### Components

| Component | Implementation | Prompts Used |
|-----------|----------------|--------------|
| DraftGenerator | `SynthesisDraftGenerator` | `synthesis/draft_graph.mustache` |
| GapIdentifier | `SynthesisDenoiser.identify` | Heuristic (no LLM) |
| GapResolver | `SynthesisDenoiser.resolve` | Heuristic (no LLM) |
| Retriever | `HybridRetriever` | — |
| Merger | `SynthesisMerger` | Code-only (deduplication) |
| FitnessEvaluator | `LLMFitnessEvaluator` | `synthesis/fitness_evaluation/*.mustache` |

### Retrieval Strategy

Uses `HybridRetriever` which searches both:
- **Graph nodes**: Claims and evidence from Stage 1
- **Raw responses**: Original expert text

Weighting: 60% graph, 40% responses (configurable)

### Fitness Dimensions (Synthesis)

| Dimension | Description | Hard Constraint |
|-----------|-------------|-----------------|
| Faithfulness | No novel claims; accurate representation | Yes (must ≥4) |
| Structural Clarity | Logical organization | No |
| Dissent Visibility | Disagreements prominent | No |
| Neutrality | No advocacy or evaluation | No |
| Traceability | All statements cite sources | No |
| Completeness | All aspects covered | No |

### Current Limitations

- Gap identification uses heuristics (e.g., check for single-source claims)
- Gap resolution uses simple keyword matching (e.g., "however" → counterargument)
- Does not use `synthesis/gap_identify.mustache` or `synthesis/gap_resolve.mustache`

---

## Stage 3: Narrative Generation

**Purpose**: Generate cohesive prose that faithfully represents the synthesis.

### Components

| Component | Implementation | Prompts Used |
|-----------|----------------|--------------|
| DraftGenerator | `NarrativeDraftGenerator` | `narrative/draft.mustache` |
| GapIdentifier | `NarrativeDenoiser.identify` | `narrative/narrative_critique.mustache` |
| GapResolver | `NarrativeDenoiser.resolve` | `narrative/narrative_refine.mustache` |
| Retriever | `ResponseOnlyRetriever` | — (queries empty) |
| Merger | `NarrativeMerger` | `narrative/narrative_final_merge.mustache` |
| FitnessEvaluator | `LLMFitnessEvaluator` | `narrative/fitness_evaluation/*.mustache` |

### Process

1. Generate narrative drafts from synthesis claims
2. Critique drafts against synthesis (check for hallucinations, omissions)
3. Refine drafts based on critique
4. Merge multiple narrative candidates into final prose

**Note**: This is the only stage where gap identification and resolution are fully LLM-based.

---

## Configuration Reference

### TTDConfig

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_initial_drafts` | 5 | Number of parallel candidate trajectories |
| `n_denoise_steps` | 2 | Refinement steps per trajectory |
| `retrieval_top_k` | 25 | Max gaps to query; max results per query |
| `use_fitness_feedback` | True | Include fitness feedback in denoising |
| `selection_weights` | None | Per-stage weighted-sum coefficients for final candidate selection |
| `fitness_threshold` | 3 | Dimensions ≤ this are "weak" |
| `randomize_sampling` | True | Vary LLM params per trajectory |
| `temp_range` | (0.5, 1.2) | Temperature range for randomization |
| `top_p_range` | (0.8, 1.0) | Top-p range for randomization |
| `top_k_choices` | (40,) | Top-k choices for randomization |

### LLMConfig (Environment Variables)

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `CONSENSUS_MODEL` | Yes | — | Model identifier (e.g., `openai/gpt-4`) |
| `OPENROUTER_API_KEY` | Yes | — | API key for OpenRouter |
| `CONSENSUS_TIMEOUT` | No | 60 | Request timeout (seconds) |
| `CONSENSUS_MAX_RETRIES` | No | 3 | Max retry attempts |
| `CONSENSUS_MAX_TOKENS` | No | 128000 | Max response tokens |

### PipelineContext

| Field | Description |
|-------|-------------|
| `study_id` | Identifier for the consultation |
| `round_id` | Delphi round number |
| `question_id` | Question identifier |
| `question_text` | Full question text |
| `code_version` | Git SHA for provenance |
| `force_restart` | Clear existing checkpoints |

---

## Checkpointing

Checkpoints enable resumption of interrupted runs and provide an audit trail.

### Directory Structure

```
artefacts/.checkpoints/<study_id>/<round_id>/<question_id>/
├── graph_extraction/
│   ├── initial_drafts.yaml
│   └── trajectories/
│       ├── traj_01.yaml
│       └── traj_02.yaml
├── synthesis_generation/
│   ├── initial_drafts.yaml
│   └── trajectories/
│       └── ...
└── narrative_generation/
    ├── initial_drafts.yaml
    └── trajectories/
        └── ...
```

### Checkpoint Contents

**Initial Drafts**: Serialized artefacts (graph/synthesis/narrative) from the draft generation phase.

**Trajectory State**: For each trajectory:
- Current draft
- Initial draft
- All denoising steps with:
  - Gaps identified
  - Queries executed
  - Items retrieved
  - Fitness evaluation scores
  - Changes summary
- Sampling configuration

### Recovery Logic

1. On startup, `TTDRunner` checks for existing checkpoints
2. If `initial_drafts.yaml` exists, load instead of regenerating
3. For each trajectory, load from checkpoint and resume from `current_step`
4. Deterministic trajectory IDs (`traj_01`, `traj_02`) ensure alignment

---

## Data Flow: Artefact Types

### ArgumentationGraph

```yaml
schema_version: "1.0"
study_id: "..."
round_id: "1"
question_id: "Q1"
generated_at: "2026-01-13T..."
model: "..."
prompt_version: "v1"
code_version: "abc123"
nodes:
  - node_id: "expert_01_c001"
    node_type: "claim"
    text: "Atomic claim..."
    sources: ["expert_01"]
    evidence:
      - source_id: "expert_01"
        quote: "Verbatim..."
edges:
  - edge_id: "x001"
    edge_type: "supports"
    from_node: "expert_01_e001"
    to_node: "expert_01_c001"
    sources: ["expert_01"]
```

### Synthesis

```yaml
schema_version: "1.0"
# ... provenance fields ...
claims:
  - claim_id: "C1"
    text: "Synthesized claim..."
    agreement_level: "majority"  # consensus|majority|divided|minority
    sources:
      - source_id: "expert_01"
        quote: "Supporting quote..."
    counterarguments:
      - "Dissenting view..."
areas_of_agreement:
  - "Topic: Summary"
areas_of_disagreement:
  - "Topic: Summary"
uncertainties:
  - "Acknowledged limitation..."
narrative: "Cohesive prose summary..."
```

---

## Implementation Status

### Fully Implemented ✓

- Generic TTD loop with checkpointing
- Per-trajectory sampling randomization
- Per-dimension fitness evaluation (parallel)
- Feedback document assembly
- Weighted-sum candidate selection <!-- OUTDATED: prior NSGA-II Pareto selection claim. Actual selector is weighted-sum (runner.py:412, runner.py:758). -->
- Graph draft generation (map-reduce)
- Synthesis draft generation
- Narrative generation with LLM critique/refine

### Partially Implemented / Heuristic

| Feature | Status | Notes |
|---------|--------|-------|
| Graph gap identify | Heuristic | Prompt exists but unused |
| Graph gap resolve | Heuristic | Prompt exists but unused |
| Graph merge | Code-only | No merge prompt; deduplication only |
| Synthesis gap identify | Heuristic | Prompt exists but unused |
| Synthesis gap resolve | Heuristic | Prompt exists but unused |
| Synthesis merge | Code-only | Prompt exists but unused |

### Not Implemented

- Parallel trajectory execution
- Committee strategy
- Round 2/3 annotation handling
- Diff generation between rounds

---

## Extending the Pipeline

### Adding a New Stage

1. Create artefact type in `domain/models.py`
2. Implement protocols in a new `*_tasks.py`:
   - `DraftGenerator[T]`
   - `GapIdentifier[T]` (or use `LLMGapIdentifier`)
   - `GapResolver[T]` (or use `LLMGapResolver`)
   - `Merger[T]`
3. Create prompt templates in `prompts/diffusion/v1/<stage>/`
4. Add fitness evaluation prompts in `<stage>/fitness_evaluation/`
5. Wire up in `DiffusionStrategy`

### Switching to LLM Gap Identification

To use the existing prompts instead of heuristics:

```python
from consensus.diffusion.resolver import LLMGapIdentifier, LLMGapResolver

gap_identifier = LLMGapIdentifier(
    llm_client=self._llm_client,
    prompt_renderer=PromptRenderer(prompts_dir / "graph" / "gap_identify.mustache"),
)

gap_resolver = LLMGapResolver(
    llm_client=self._llm_client,
    prompt_renderer=PromptRenderer(prompts_dir / "graph" / "gap_resolve.mustache"),
    output_parser=parse_graph_from_yaml,  # You'll need to implement this
)
```

---

## See Also

- [Checkpointing](./checkpointing.md) - Detailed checkpoint structure
- [Protocol](../protocol.md) - Full Delphi process specification
- [Prompts README](../../prompts/diffusion/v1/README.md) - Template documentation
