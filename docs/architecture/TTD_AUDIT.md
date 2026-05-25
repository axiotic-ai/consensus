# TTD Implementation Audit

**Date**: 2026-01-14  
**Audited Files**: All `consensus/diffusion/*.py`, `consensus/summarise/strategies.py`, and prompt templates.

This document describes what the TTD code **actually does**, verified against the implementation, not the documentation.

---

## Executive Summary

The TTD implementation has three phases:

| Phase | Gap Identify | Gap Resolve | Merger | Retriever |
|-------|-------------|-------------|--------|-----------|
| **Graph Extraction** | LLM (with heuristic fallback) | LLM (with heuristic fallback) | Code-only (text dedup) | ResponseOnlyRetriever |
| **Synthesis Generation** | LLM (with heuristic fallback) | LLM (with heuristic fallback) | Code-only (text dedup) | HybridRetriever |
| **Narrative Generation** | LLM (via critique prompt) | LLM (via refine prompt) | LLM (via merge prompt) | ResponseOnlyRetriever (unused) |

**Key finding**: The LLM gap identification/resolution prompts (`gap_identify.mustache`, `gap_resolve.mustache`) **are used** but with heuristic fallbacks if XML parsing fails.

---

## TTDConfig Defaults

From `runner.py`:

```python
@dataclass(frozen=True)
class TTDConfig:
    n_initial_drafts: int = 5
    n_denoise_steps: int = 2
    retrieval_top_k: int = 25
    selection_weights: dict[str, dict[str, float]] | None = None  # Weighted-sum selection (replaces former NSGA-II flag)
    use_fitness_feedback: bool = True
    fitness_threshold: int = 3  # Dimensions ≤ this get feedback
    randomize_sampling: bool = True
    temp_range: tuple[float, float] = (0.5, 1.2)
    top_p_range: tuple[float, float] = (0.8, 1.0)
    top_k_choices: tuple[int, ...] = (40,)
```

**Note** (OUTDATED — field `parallel_execution` no longer exists in `TTDConfig`): An earlier `parallel_execution` flag was documented as `False` for "sequential" but code actually uses `asyncio.gather` on trajectories regardless:

```python
# runner.py line 221-236
trajectory_tasks = []
for state in states:
    if not state.is_complete:
        trajectory_tasks.append(self._evolve_trajectory(...))

if trajectory_tasks:
    await asyncio.gather(*trajectory_tasks)
```

So trajectories **are executed in parallel**. The flag has since been removed from `TTDConfig`.

---

## Phase 1: Graph Extraction

### Orchestration (`strategies.py._extract_graph`)

```python
draft_generator = GraphDraftGenerator(...)
denoiser = GraphDenoiser(...)       # Used as BOTH GapIdentifier and GapResolver
retriever = ResponseOnlyRetriever() # Graph doesn't exist yet
merger = GraphMerger()
fitness_evaluator = LLMFitnessEvaluator(...)
```

### Step 1: Draft Generation (`GraphDraftGenerator.generate`)

Uses a **map-reduce** pattern:

1. **Map Phase**: For each expert response:
   - Call LLM with `graph/extraction_single.mustache`
   - Parse XML output into nodes/edges
   - Namespace all node IDs: `{expert_id}_{node_id}`

2. **Merge Phase**: Simple concatenation of all nodes/edges

3. **Resolution Phase** (if >1 expert):
   - Call LLM with `graph/resolution.mustache`
   - Inputs: all claims (node_id, text, sources)
   - Outputs: cross-expert edges and merge instructions

**Actual prompt used** (`extraction_single.mustache`):
- Extracts claims, evidence_quotes, and within-expert edges
- Required output: XML with `<graph><nodes><node id="" type="">...</node></nodes><edges>...</edges></graph>`
- Node types: `claim | evidence_quote | counterclaim | uncertainty`
- Edge types: `supports | attacks | refines | about | depends_on`

### Step 2: Denoising Loop (per trajectory)

For each of `n_denoise_steps` (default 5):

#### 2a. Fitness Evaluation (if enabled)

6 parallel LLM calls, one per dimension:
- `groundedness` (hard constraint: must ≥4)
- `coverage`
- `atomicity`
- `non_redundancy`
- `relation_coherence`
- `dissent_preservation`

Prompts: `graph/fitness_evaluation/{dimension}.mustache`

Output assembled into evolutionary feedback document.

#### 2b. Gap Identification (`GraphDenoiser.identify`)

**Primary path**: LLM call using `graph/gap_identify.mustache`
- Input: formatted graph draft + optional fitness_feedback
- Output: XML `<gaps><gap><description>...</description><query>...</query></gap></gaps>`
- Expected: 3-5 gaps

**Fallback path** (if XML parsing fails):
```python
def _heuristic_identify(self, draft: ArgumentationGraph) -> list[IdentifiedGap]:
    gaps = []
    
    # 1. Claims without evidence
    for node in draft.nodes:
        if node.node_type == "claim" and not node.evidence:
            gaps.append(f"Missing evidence for claim: {node.text[:50]}...")
    
    # 2. Unlinked evidence nodes
    for node in draft.nodes:
        if node.node_type == "evidence_quote" and node.node_id not in linked_evidence:
            gaps.append(f"Unlinked evidence: {node.text[:50]}...")
    
    # 3. No attack edges
    if len(claim_ids) > 1 and not attack_edges:
        gaps.append("No conflict relations identified - check for disagreements")
    
    # 4. Generic coverage
    gaps.append("Check for claims in source material not yet extracted")
    
    # Wraps each string as IdentifiedGap(description=g, query=g)
    return [IdentifiedGap(description=g, query=g) for g in gaps]
```

**Key observation**: Query equals description in fallback mode.

#### 2c. Retrieval (`ResponseOnlyRetriever.retrieve`)

Keyword-based retrieval from expert responses:
- Uses Jaccard-like overlap scoring: `|intersection| / |union|` of word sets
- Searches: claims, evidence, uncertainties from structured `ExpertResponse`
- For `ProseResponse` (duck-typed via `hasattr`): searches full response text

**No embedding-based search**. Pure keyword overlap.

#### 2d. Gap Resolution (`GraphDenoiser.resolve`)

**Primary path**: LLM call using `graph/gap_resolve.mustache`
- Input: draft graph + gaps + retrieved content + optional fitness_feedback
- Output: complete refined graph XML

**Fallback path** (if XML parsing fails):
```python
def _heuristic_resolve(self, draft, retrieved):
    # Add retrieved content as new nodes if not already present
    for result in retrieved:
        if result.content.lower() not in existing_texts:
            node_type = "claim" if "claim" in result.source_type else "evidence_quote"
            new_nodes.append(GraphNode(...))
    
    return ArgumentationGraph(..., nodes=tuple(new_nodes), edges=tuple(new_edges))
```

### Step 3: Selection (OUTDATED — code uses weighted-sum selection via `selection_weights`)

The section below describes a previous NSGA-II / Pareto-dominance selection design. The current implementation uses **weighted-sum selection**: `runner.py:412` calls `self._weighted_select(states, stage=stage_id)`, which sorts candidates by a weighted sum of their final fitness scores using per-stage weights from `selection_weights` (default weights come from `DEFAULT_SELECTION_WEIGHTS` in the fitness module). There is no `use_nsga2_selection` flag in `TTDConfig` and no `dominates` method in `fitness.py` — both are historical.

Former NSGA-II description (no longer accurate):

> If `use_nsga2_selection=True` and `len(states) > 1`:
> 1. Evaluate final fitness for all candidates (parallel)
> 2. Compute Pareto fronts via non-dominated sorting
> 3. Select all candidates from front 0
>
> **Actual Pareto dominance** (`fitness.py`):
> ```python
> # No such method exists in current code.
> # def dominates(self, other) -> bool:
> #     at_least_as_good = all(s >= o for s, o in zip(self_scores, other_scores))
> #     strictly_better = any(s > o for s, o in zip(self_scores, other_scores))
> #     return at_least_as_good and strictly_better
> ```

### Step 4: Merge (`GraphMerger.merge`)

**Code-only, no LLM**:
```python
# Deduplicate nodes by exact text (case-insensitive)
for state in candidates:
    for node in state.current_draft.nodes:
        key = node.text.lower().strip()
        if key not in all_nodes:
            all_nodes[key] = node
        else:
            # Merge evidence from duplicate
            merged_evidence = existing.evidence + node.evidence
            merged_sources = tuple(set(existing.sources + node.sources))

# Deduplicate edges by from/to/type
for edge in graph.edges:
    key = f"{edge.from_node}:{edge.to_node}:{edge.edge_type}"
```

---

## Phase 2: Synthesis Generation

### Orchestration (`strategies.py._generate_synthesis`)

```python
draft_generator = SynthesisDraftGenerator(...)
denoiser = SynthesisDenoiser(...)    # Used as BOTH GapIdentifier and GapResolver
retriever = HybridRetriever()        # Searches graph (60%) + responses (40%)
merger = SynthesisMerger()
fitness_evaluator = LLMFitnessEvaluator(...)
```

### Step 1: Draft Generation (`SynthesisDraftGenerator.generate`)

`n_drafts` parallel LLM calls using `synthesis/draft.mustache`:
- Input: question + formatted expert responses
- Output: XML with `<synthesis><narrative>...<claims>...<areas_of_agreement>...<areas_of_disagreement>...<uncertainties>...</synthesis>`

**XML parsing extracts**:
- Claims with `claim_id`, `text`, `agreement_level`, `sources`, `counterarguments`
- Areas of agreement/disagreement (handles both structured `<theme>+<summary>` and plain text)
- Uncertainties

### Step 2: Denoising Loop

#### 2a. Fitness Evaluation

6 parallel LLM calls:
- `completeness`
- `dissent_visibility`
- `faithfulness` (hard constraint: must ≥4)
- `neutrality`
- `structural_clarity`
- `traceability`

Prompts: `synthesis/fitness_evaluation/{dimension}.mustache`

#### 2b. Gap Identification (`SynthesisDenoiser.identify`)

**Primary path**: LLM call using `synthesis/gap_identify.mustache`
- Input: formatted synthesis + optional fitness_feedback
- Output: XML gaps

**Fallback path** (if XML parsing fails):
```python
def _heuristic_identify(self, draft: Synthesis) -> list[IdentifiedGap]:
    gaps = []
    
    for claim in draft.claims:
        # Single-source claims
        if len(claim.sources) == 1:
            gaps.append(f"Find additional evidence for: {claim.text[:50]}...")
        
        # Majority/consensus without counterarguments
        if claim.agreement_level in ("consensus", "majority") and not claim.counterarguments:
            gaps.append(f"Find dissenting views on: {claim.text[:50]}...")
    
    # Imbalanced agreement/disagreement
    if len(draft.areas_of_agreement) > 2 * len(draft.areas_of_disagreement):
        gaps.append("Check for additional areas of disagreement")
    
    if not draft.uncertainties:
        gaps.append("Identify uncertainties in the expert responses")
```

#### 2c. Retrieval (`HybridRetriever.retrieve`)

Searches both:
1. **Graph nodes** (weight: 0.6):
   - Node text
   - Evidence quotes attached to nodes

2. **Raw responses** (weight: 0.4):
   - Structured ExpertResponse: claims, evidence, uncertainties
   - ProseResponse: full response text (truncated to 500 chars)
   - Synthesis objects (in Narrative phase): claims, areas of agreement/disagreement

Scoring: Same Jaccard-like keyword overlap.

#### 2d. Gap Resolution (`SynthesisDenoiser.resolve`)

**Primary path**: LLM call using `synthesis/gap_resolve.mustache`
- Output: complete refined synthesis XML

**Fallback path**:
```python
def _heuristic_resolve(self, draft, retrieved):
    for claim in draft.claims:
        for result in retrieved:
            if self._texts_related(claim.text, result.content):
                # Check for contradicting evidence
                if "disagree" in result.content.lower() or "however" in result.content.lower():
                    additional_counter.append(result.content[:100])
                else:
                    additional_sources.append(SourceReference(...))
    
    # Look for uncertainties in retrieved content
    for result in retrieved:
        if "uncertain" in result.content.lower() or "unclear" in result.content.lower():
            new_uncertainties.append(result.content[:150])
```

`_texts_related` uses 20% keyword overlap threshold.

### Step 3: NSGA-II Selection

Same as Graph phase but with synthesis fitness dimensions.

### Step 4: Merge (`SynthesisMerger.merge`)

**Code-only, no LLM**:
```python
# Deduplicate claims by first 100 chars of text
for claim in synthesis.claims:
    key = claim.text.lower().strip()[:100]
    if key not in all_claims:
        all_claims[key] = claim
    else:
        # Merge sources and counterarguments
        # Deduplicate sources by source_id
        # Recalculate agreement_level based on source count:
        #   ≥3 sources -> "consensus"
        #   2 sources -> "majority"
        #   else -> keep existing

# Merge areas of agreement/disagreement/uncertainties as sets
all_agreement = set()
for state in candidates:
    all_agreement.update(synthesis.areas_of_agreement)
```

**Note**: `narrative=""` in merged synthesis. Narrative is generated in Phase 3.

---

## Phase 3: Narrative Generation

### Orchestration (`strategies.py._generate_narrative_ttd`)

```python
draft_generator = NarrativeDraftGenerator(...)
denoiser = NarrativeDenoiser(..., context_synthesis=synthesis)  # Holds synthesis as ground truth
retriever = ResponseOnlyRetriever()  # Effectively unused
merger = NarrativeMerger(llm_client, ...)  # LLM-based merge
fitness_evaluator = LLMFitnessEvaluator(...)  # Uses synthesis fitness dimensions
```

**Key difference**: Narrative phase uses LLM for merge (unlike Graph/Synthesis).

### Step 1: Draft Generation (`NarrativeDraftGenerator.generate`)

`n_drafts` parallel LLM calls using `narrative/draft.mustache`:
- Input: question + formatted synthesis (claims, areas of agreement/disagreement, uncertainties)
- Output: Plain prose text (no XML)

### Step 2: Denoising Loop

#### 2a. Fitness Evaluation

Uses **synthesis fitness dimensions** (same as Phase 2):
- `completeness`, `dissent_visibility`, `faithfulness`, `neutrality`, `structural_clarity`, `traceability`

#### 2b. Gap Identification (`NarrativeDenoiser.identify`)

**LLM call** using `narrative/narrative_critique.mustache`:
- Input: narrative draft + source synthesis + optional fitness_feedback
- Output: XML `<gaps><gap>Description of issue</gap></gaps>`

**No retrieval queries generated** - query is empty string:
```python
gaps.append(IdentifiedGap(
    description=gap.text.strip(),
    query=""  # No external retrieval needed, context is fixed
))
```

#### 2c. Retrieval

`ResponseOnlyRetriever.retrieve` is called but effectively unused because:
1. Queries are empty strings (from identify step)
2. Context is the Synthesis object, not ExpertResponse

HybridRetriever handles Synthesis objects by searching claims, areas of agreement/disagreement.

#### 2d. Gap Resolution (`NarrativeDenoiser.resolve`)

**LLM call** using `narrative/narrative_refine.mustache`:
- Input: current narrative + critique (gaps as bullet list) + source synthesis + optional fitness_feedback
- Output: Plain prose text (rewritten narrative)

Early return if no gaps and no fitness_feedback:
```python
if not gaps and not fitness_feedback:
    return draft
```

### Step 3: NSGA-II Selection

Same as previous phases.

### Step 4: Merge (`NarrativeMerger.merge`)

**LLM call** using `narrative/narrative_final_merge.mustache`:
- Input: all narrative drafts
- Output: Single merged narrative prose

---

## Sampling Parameter Randomization

From `runner.py`:
```python
# Sampling configs generated upfront for both draft generation and denoising
if self._config.randomize_sampling:
    sampling_configs = [
        SamplingConfig.random(
            temp_range=self._config.temp_range,      # (0.5, 1.2)
            top_p_range=self._config.top_p_range,    # (0.8, 1.0)
            top_k_choices=self._config.top_k_choices # (0, 20, 40, 100)
        )
        for _ in range(self._config.n_initial_drafts)
    ]
```

Each trajectory gets its own random `SamplingConfig` which is used consistently throughout its lifecycle:

**Applied to**:
- `DraftGenerator.generate(sampling_configs=sampling_configs)` ✓
- `GapIdentifier.identify(sampling=state.sampling_config)` ✓
- `GapResolver.resolve(sampling=state.sampling_config)` ✓

**NOT applied to**:
- `FitnessEvaluator.evaluate` (deterministic evaluation preferred)
- `Merger.merge` (final merge should be consistent)

This ensures each trajectory has distinctive initial drafts AND distinctive denoising behavior.

---

## LLM Client Usage

From `llm/client.py` and `llm/openrouter.py`:

```python
class LLMClient:
    async def a_generate(
        self,
        prompt: str,
        sampling: SamplingConfig | None = None
    ) -> LLMResponse
```

OpenRouter adapter applies sampling if provided:
```python
if sampling:
    params["temperature"] = sampling.temperature
    params["top_p"] = sampling.top_p
    if sampling.top_k > 0:
        params["top_k"] = sampling.top_k
```

---

## Checkpointing

Checkpoints saved at:
- After initial drafts generated
- After each denoising step per trajectory

Structure:
```
artefacts/.checkpoints/<study_id>/<round_id>/<question_id>/
├── graph_extraction/
│   ├── initial_drafts.yaml
│   └── trajectories/
│       ├── traj_01.yaml
│       └── traj_02.yaml
├── synthesis_generation/
│   └── ...
└── narrative_generation/
    └── ...
```

Recovery logic:
1. Check for `initial_drafts.yaml` → load if exists
2. For each trajectory, check for checkpoint → resume from `current_step`

---

## LLM Call Count (Default Config)

Per run with `n_initial_drafts=3`, `n_denoise_steps=5`:

### Graph Phase
- Draft generation: `n_experts` (parallel per expert) + 1 resolution = **n_experts + 1** calls per draft × 3 drafts
- Denoising: (6 fitness + 1 gap_identify + 1 gap_resolve) × 5 steps × 3 trajectories = **120** calls
- Final fitness: 6 × 3 = **18** calls
- Merge: **0** (code-only)

### Synthesis Phase
- Draft generation: **3** calls (parallel)
- Denoising: **120** calls
- Final fitness: **18** calls
- Merge: **0** (code-only)

### Narrative Phase
- Draft generation: **3** calls
- Denoising: (6 fitness + 1 critique + 1 refine) × 5 × 3 = **120** calls
- Final fitness: **18** calls
- Merge: **1** call (LLM-based)

**Total**: Approximately **250-400+ LLM calls** per full pipeline run, depending on expert count.

---

## Discrepancies from Documentation

| Item | Documentation Says | Code Actually Does |
|------|-------------------|-------------------|
| `parallel_execution` flag | Controls parallel vs sequential | Field has been removed from `TTDConfig`; trajectories always run in parallel via `asyncio.gather` |
| Graph gap identify | "Heuristic (no LLM)" | Uses LLM with heuristic fallback |
| Graph gap resolve | "Heuristic (no LLM)" | Uses LLM with heuristic fallback |
| Synthesis gap identify | "Heuristic (no LLM)" | Uses LLM with heuristic fallback |
| Synthesis gap resolve | "Heuristic (no LLM)" | Uses LLM with heuristic fallback |
| Graph merge | "Prompt exists but unused" | True - code-only text dedup |
| Synthesis merge | "Prompt exists but unused" | True - code-only text dedup |
| Embedding-based retrieval | "Consider replacing" | Not implemented - keyword overlap only |
| Groundedness hard constraint | "must score ≥4" | Code checks `score == 5` in `is_valid()` |

---

## Summary of Actual Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                     GRAPH EXTRACTION (Stage 1)                       │
├─────────────────────────────────────────────────────────────────────┤
│ 0. Generate N sampling configs (temp, top_p, top_k per trajectory)  │
│ 1. For each draft (with its sampling config):                       │
│    a. For each expert:                                              │
│       └── LLM(extraction_single.mustache, sampling) → graph         │
│    b. Concatenate all expert graphs                                 │
│    c. LLM(resolution.mustache, sampling) → cross-expert edges       │
│ 2. For each of N trajectories, S steps (same sampling as draft):    │
│    a. 6× LLM(fitness/{dim}.mustache) → feedback doc                 │
│    b. LLM(gap_identify.mustache, sampling) → gaps                   │
│    c. Keyword search in responses → retrieved content               │
│    d. LLM(gap_resolve.mustache, sampling) → refined graph           │
│ 3. NSGA-II: 6× LLM fitness per candidate → Pareto front             │
│ 4. Code merge: text dedup nodes/edges                               │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   SYNTHESIS GENERATION (Stage 2)                     │
├─────────────────────────────────────────────────────────────────────┤
│ 0. Generate N sampling configs                                      │
│ 1. N× LLM(synthesis/draft.mustache, sampling[i]) → initial synths   │
│ 2. For each of N trajectories, S steps (same sampling as draft):    │
│    a. 6× LLM(fitness/{dim}.mustache) → feedback doc                 │
│    b. LLM(gap_identify.mustache, sampling) → gaps                   │
│    c. Keyword search in graph + responses → retrieved content       │
│    d. LLM(gap_resolve.mustache, sampling) → refined synthesis       │
│ 3. NSGA-II: 6× LLM fitness per candidate → Pareto front             │
│ 4. Code merge: text dedup claims, set-union areas                   │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   NARRATIVE GENERATION (Stage 3)                     │
├─────────────────────────────────────────────────────────────────────┤
│ 0. Generate N sampling configs                                      │
│ 1. N× LLM(narrative/draft.mustache, sampling[i]) → initial narrs    │
│ 2. For each of N trajectories, S steps (same sampling as draft):    │
│    a. 6× LLM(fitness/{dim}.mustache) → feedback doc                 │
│    b. LLM(narrative_critique.mustache, sampling) → gaps             │
│    c. Retrieval effectively unused (queries empty)                  │
│    d. LLM(narrative_refine.mustache, sampling) → refined narrative  │
│ 3. NSGA-II: 6× LLM fitness per candidate → Pareto front             │
│ 4. LLM(narrative_final_merge.mustache) → final narrative            │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Recommendations

1. **Update documentation** to reflect that gap identification/resolution uses LLM with heuristic fallback.

2. **Fix `parallel_execution` flag** - either use it or remove it.

3. **Groundedness validity check** - documentation says ≥4 but code checks `== 5`. Align these.

4. **Consider embedding-based retrieval** - keyword overlap is limited.

5. **Narrative retrieval** - currently bypassed. Either remove or implement proper synthesis-based retrieval.

