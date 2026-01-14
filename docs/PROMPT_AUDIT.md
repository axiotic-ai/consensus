# Prompt Context Audit

**Date**: 2026-01-14  
**Purpose**: Systematic verification that all prompts receive correct context from the code

## Summary

This document audits all 36 Mustache templates in the `prompts/` directory, verifies that code passes correct context variables, and identifies any mismatches or issues.

---

## 1. Summarise Module (Legacy)

### 1.1 `summarise/v1/main.mustache`

**Purpose**: Generate synthesis from expert responses (single-step, non-TTD approach)

**Expected Context**:
- `question` (string): The question being addressed
- `responses` (list): Formatted expert responses with fields:
  - `response_id` (string)
  - `claims` (list of strings)
  - `evidence` (list of strings)
  - `uncertainties` (list of strings)

**Used By**: Old pipeline (not TTD-based)

**Context Provided**: ✅ CORRECT
- Code calls `format_expert_responses()` which provides all required fields
- Located in `summarise/pipeline.py` (legacy)

**Issues**: None (legacy module, not actively used in TTD flow)

---

## 2. Graph Stage (Stage 1: ArgumentationGraph)

### 2.1 `graph/extraction_single.mustache`

**Purpose**: Extract graph from a single expert response (map phase)

**Expected Context**:
- `question` (string)
- `expert_id` (string)
- `response` (string): Full text of expert response

**Used By**: `GraphDraftGenerator._a_extract_single_expert()` in `graph_tasks.py:133`

**Context Provided**: ✅ CORRECT
```python
prompt = renderer.render(
    question=question,
    expert_id=expert_id,
    response=response_text
)
```

**Issues**: None

---

### 2.2 `graph/resolution.mustache`

**Purpose**: Identify cross-expert relationships and merge duplicate claims

**Expected Context**:
- `question` (string)
- `claims` (list): Each item has:
  - `node_id` (string)
  - `text` (string)
  - `sources` (list of strings)

**Used By**: `GraphDraftGenerator._resolve_relationships()` in `graph_tasks.py:313`

**Context Provided**: ✅ CORRECT
```python
claims_data = [
    {"node_id": n.node_id, "text": n.text, "sources": list(n.sources)}
    for n in graph.nodes if n.node_type == "claim"
]
prompt = renderer.render(question=question, claims=claims_data)
```

**Issues**: None

---

### 2.3 `graph/gap_identify.mustache`

**Purpose**: Identify gaps in graph and generate retrieval queries

**Expected Context**:
- `draft` (dict): Formatted graph with `nodes` and `edges`
  - Each node: `node_id`, `node_type`, `text`, `sources`, `evidence`
  - Each edge: `edge_id`, `edge_type`, `from_node`, `to_node`
- `fitness_feedback` (string, optional)

**Used By**: Should be used by `GraphDenoiser.identify()` in `graph_tasks.py:459`

**Context Provided**: ❌ **MISSING - NOT IMPLEMENTED**

Current implementation is heuristic-only and doesn't call LLM. The prompt exists but is unused.

**Issue**: GraphDenoiser.identify() uses hard-coded heuristics instead of LLM-based gap identification

---

### 2.4 `graph/gap_resolve.mustache`

**Purpose**: Fill identified gaps with retrieved content

**Expected Context**:
- `draft` (dict): Formatted graph
- `gaps` (list): Each item has `description` and `query`
- `retrieved` (list): Each item has `source_id`, `source_type`, `content`
- `fitness_feedback` (string, optional)

**Used By**: Should be used by `GraphDenoiser.resolve()` in `graph_tasks.py:508`

**Context Provided**: ❌ **MISSING - NOT IMPLEMENTED**

Current implementation uses heuristic node addition, not LLM-based gap resolution.

**Issue**: GraphDenoiser.resolve() doesn't use the prompt

---

### 2.5-2.10 Graph Fitness Evaluation Prompts

**Prompts**:
- `graph/fitness_evaluation/groundedness.mustache`
- `graph/fitness_evaluation/coverage.mustache`
- `graph/fitness_evaluation/atomicity.mustache`
- `graph/fitness_evaluation/non_redundancy.mustache`
- `graph/fitness_evaluation/relation_coherence.mustache`
- `graph/fitness_evaluation/dissent_preservation.mustache`

**Expected Context** (all):
- `question` (string)
- `draft` (dict): Formatted graph with `nodes` and `edges`
- `responses` (list): Formatted expert responses

**Used By**: `LLMFitnessEvaluator._evaluate_single_dimension()` in `fitness.py:560`

**Context Provided**: ✅ CORRECT
```python
prompt = renderer.render(
    question=question,
    draft=draft,
    responses=formatted_responses,
)
```

**Issues**: None - all fitness prompts receive correct context

---

### 2.11 `graph/draft.mustache` and `graph/draft_prose.mustache`

**Status**: 🔍 **UNUSED**

These prompts exist but are not referenced in the codebase. The graph extraction uses a map-reduce approach (extraction_single + merge + resolution) instead of a single draft prompt.

**Recommendation**: Consider removing or documenting why they exist

---

### 2.12 `graph/merge.mustache`

**Status**: 🔍 **UNUSED**

The merge operation is done via Python logic (`GraphMerger.merge()`) not via LLM prompt.

**Recommendation**: Document this or remove prompt if not planned for use

---

## 3. Synthesis Stage (Stage 2: Synthesis)

### 3.1 `synthesis/draft.mustache`

**Purpose**: Generate initial synthesis from expert responses

**Expected Context**:
- `question` (string)
- `responses` (list): Formatted expert responses
- `response_count` (int)

**Used By**: `SynthesisDraftGenerator.generate()` in `synthesis_tasks.py:80`

**Context Provided**: ✅ CORRECT
```python
prompt = self._prompt_renderer.render(
    question=question,
    responses=format_expert_responses(list(responses)),
    response_count=len(responses),
)
```

**Issues**: None

---

### 3.2 `synthesis/gap_identify.mustache`

**Purpose**: Identify gaps in synthesis

**Expected Context**:
- `draft` (dict): Formatted synthesis with `claims`, `areas_of_agreement`, `areas_of_disagreement`, `uncertainties`
- `fitness_feedback` (string, optional)

**Used By**: Should be used by `SynthesisDenoiser.identify()`

**Context Provided**: ❌ **MISSING - NOT IMPLEMENTED**

Current implementation uses heuristic gap identification only.

**Issue**: Same as graph stage - denoiser uses heuristics instead of LLM

---

### 3.3 `synthesis/gap_resolve.mustache`

**Purpose**: Fill identified gaps in synthesis

**Expected Context**:
- `draft` (dict): Formatted synthesis
- `gaps` (list)
- `retrieved` (list)
- `fitness_feedback` (string, optional)

**Used By**: Should be used by `SynthesisDenoiser.resolve()`

**Context Provided**: ❌ **MISSING - NOT IMPLEMENTED**

Current implementation modifies synthesis via Python logic.

---

### 3.4-3.9 Synthesis Fitness Evaluation Prompts

**Prompts**:
- `synthesis/fitness_evaluation/completeness.mustache`
- `synthesis/fitness_evaluation/dissent_visibility.mustache`
- `synthesis/fitness_evaluation/faithfulness.mustache`
- `synthesis/fitness_evaluation/neutrality.mustache`
- `synthesis/fitness_evaluation/structural_clarity.mustache`
- `synthesis/fitness_evaluation/traceability.mustache`

**Expected Context**:
- `question` (string)
- `draft` (dict): Formatted synthesis
- `responses` (list): Formatted expert responses OR formatted synthesis (for Stage 3)

**Used By**: `LLMFitnessEvaluator._evaluate_single_dimension()`

**Context Provided**: ⚠️ **PARTIAL ISSUE**

The faithfulness prompt expects `graph_nodes` but this is not being passed:

```mustache
## Source Argumentation Graph

### Nodes

{{#graph_nodes}}
- **[{{node_id}}]** ({{node_type}}): "{{text}}"
...
{{/graph_nodes}}
```

**Issue**: Faithfulness evaluation for synthesis should receive graph context but doesn't

---

### 3.10 `synthesis/draft_prose.mustache` and `synthesis/narrative_merge.mustache`

**Status**: 🔍 **UNCLEAR USAGE**

`narrative_merge.mustache` appears to be an alternative to narrative stage prompts but isn't clearly used.

---

### 3.11 `synthesis/merge.mustache`

**Status**: 🔍 **UNUSED**

Merge is done via Python logic in `SynthesisMerger.merge()`.

---

## 4. Narrative Stage (Stage 3: Narrative from Synthesis)

### 4.1 `narrative/draft.mustache`

**Purpose**: Generate initial narrative from synthesis

**Expected Context**:
- `question` (string)
- `synthesis` (dict): Formatted synthesis

**Used By**: `NarrativeDraftGenerator.generate()` in `narrative_tasks.py:58`

**Context Provided**: ✅ CORRECT
```python
prompt = self._prompt_renderer.render(
    question=question,
    synthesis=format_synthesis_for_template(synthesis)
)
```

**Issues**: None

---

### 4.2 `narrative/narrative_critique.mustache`

**Purpose**: Identify weaknesses in narrative against source synthesis

**Expected Context**:
- `narrative` (string): Draft narrative
- `synthesis` (dict): Source synthesis
- `fitness_feedback` (string, optional)

**Used By**: `NarrativeDenoiser.identify()` in `narrative_tasks.py:98`

**Context Provided**: ✅ CORRECT
```python
prompt = renderer.render(
    narrative=draft,
    synthesis=format_synthesis_for_template(self._context_synthesis),
    fitness_feedback=fitness_feedback
)
```

**Issues**: None

---

### 4.3 `narrative/narrative_refine.mustache`

**Purpose**: Rewrite narrative to address critique

**Expected Context**:
- `narrative` (string): Current draft
- `critique` (string): Formatted list of gaps
- `synthesis` (dict): Source synthesis
- `fitness_feedback` (string, optional)

**Used By**: `NarrativeDenoiser.resolve()` in `narrative_tasks.py:137`

**Context Provided**: ✅ CORRECT
```python
prompt = renderer.render(
    narrative=draft,
    critique="\n".join([f"- {g.description}" for g in gaps]),
    synthesis=format_synthesis_for_template(self._context_synthesis),
    fitness_feedback=fitness_feedback
)
```

**Issues**: None

---

### 4.4 `narrative/narrative_final_merge.mustache`

**Purpose**: Merge multiple narrative candidates

**Expected Context**:
- `narratives` (list of strings)

**Used By**: `NarrativeMerger.merge()` in `narrative_tasks.py:163`

**Context Provided**: ⚠️ **TEMPLATE ISSUE**

Template expects:
```mustache
{{#narratives}}
### Draft {{.}}
{{.}}
{{/narratives}}
```

But this renders `### Draft <text>` followed by the same text, which looks wrong.

**Issue**: Template uses `{{.}}` twice - should be indexed or structured differently

**Fix needed**: Change template to:
```mustache
{{#narratives}}
### Draft
{{.}}

---
{{/narratives}}
```

---

### 4.5-4.10 Narrative Fitness Evaluation Prompts

**Prompts**:
- `narrative/fitness_evaluation/completeness.mustache`
- `narrative/fitness_evaluation/dissent_visibility.mustache`
- `narrative/fitness_evaluation/faithfulness.mustache`
- `narrative/fitness_evaluation/neutrality.mustache`
- `narrative/fitness_evaluation/structural_clarity.mustache`
- `narrative/fitness_evaluation/traceability.mustache`

**Expected Context**:
- `question` (string)
- `draft` (string): The narrative text
- `responses` (list): Should be synthesis formatted, not expert responses

**Used By**: `LLMFitnessEvaluator._evaluate_single_dimension()`

**Context Provided**: ⚠️ **TYPE MISMATCH POTENTIAL**

For narrative evaluation, `draft` is a string (the narrative) not a dict. However, some fitness templates assume structured fields like `draft.claims`.

**Issue**: Need to verify narrative fitness templates expect plain string draft, not structured

---

## Critical Issues Summary

### High Priority

1. **Graph Gap Identification/Resolution Not Implemented** (`graph_tasks.py`)
   - `GraphDenoiser.identify()` should use `gap_identify.mustache` but uses heuristics
   - `GraphDenoiser.resolve()` should use `gap_resolve.mustache` but uses heuristics
   - **Impact**: TTD refinement loop for graphs is not LLM-guided

2. **Synthesis Gap Identification/Resolution Not Implemented** (`synthesis_tasks.py`)
   - Same issue as graph stage
   - **Impact**: TTD refinement loop for synthesis is not LLM-guided

3. **Synthesis Faithfulness Missing Graph Context**
   - Template expects `graph_nodes` but none is passed
   - **Impact**: Faithfulness evaluation cannot check claims against source graph

### Medium Priority

4. **Narrative Merge Template Issue** (`narrative_final_merge.mustache`)
   - Double-rendering of narrative text in template
   - **Impact**: Confusing LLM prompt structure

5. **Type Confusion in Narrative Fitness**
   - Some templates may expect structured `draft` but receive plain string
   - Needs verification of all narrative fitness templates

### Low Priority

6. **Unused Prompts**
   - `graph/draft.mustache`
   - `graph/draft_prose.mustache`
   - `graph/merge.mustache`
   - `synthesis/merge.mustache`
   - `synthesis/draft_prose.mustache`
   - Should be documented or removed

---

## Recommendations

### Immediate Actions

1. **Implement LLM-based gap identification/resolution**:
   - Modify `GraphDenoiser` to use prompts instead of heuristics
   - Modify `SynthesisDenoiser` to use prompts instead of heuristics

2. **Fix synthesis faithfulness context**:
   - Pass `graph_nodes` when evaluating synthesis faithfulness
   - Requires graph to be available in synthesis evaluation context

3. **Fix narrative merge template**:
   - Update template to properly structure multiple narratives

### Design Decisions Needed

- Should graph/synthesis merges be LLM-based or Python-based?
  - Current: Python-based (simple concatenation + deduplication)
  - Alternative: Use merge prompts for smarter consolidation
  - **Recommendation**: Document current approach and keep Python-based for determinism

### Documentation

- Create `prompts/README.md` explaining which prompts are used in TTD flow
- Document the map-reduce strategy for graph extraction
- Clarify merge strategy (LLM vs. Python)

---

## Prompt Inventory

### Active Prompts (31)

**Graph Stage (11)**:
- ✅ extraction_single.mustache
- ✅ resolution.mustache
- ✅ groundedness.mustache
- ✅ coverage.mustache
- ✅ atomicity.mustache
- ✅ non_redundancy.mustache
- ✅ relation_coherence.mustache
- ✅ dissent_preservation.mustache
- ⚠️ gap_identify.mustache (exists but unused)
- ⚠️ gap_resolve.mustache (exists but unused)
- 🔍 draft.mustache (unused)
- 🔍 draft_prose.mustache (unused)
- 🔍 merge.mustache (unused)

**Synthesis Stage (13)**:
- ✅ draft.mustache
- ✅ completeness.mustache
- ✅ dissent_visibility.mustache
- ⚠️ faithfulness.mustache (missing graph context)
- ✅ neutrality.mustache
- ✅ structural_clarity.mustache
- ✅ traceability.mustache
- ⚠️ gap_identify.mustache (exists but unused)
- ⚠️ gap_resolve.mustache (exists but unused)
- 🔍 draft_prose.mustache (unused)
- 🔍 merge.mustache (unused)
- 🔍 narrative_merge.mustache (unclear)

**Narrative Stage (7)**:
- ✅ draft.mustache
- ✅ narrative_critique.mustache
- ✅ narrative_refine.mustache
- ⚠️ narrative_final_merge.mustache (template issue)
- ✅ completeness.mustache
- ✅ dissent_visibility.mustache
- ✅ faithfulness.mustache
- ✅ neutrality.mustache
- ✅ structural_clarity.mustache
- ✅ traceability.mustache

**Legacy (1)**:
- ✅ summarise/v1/main.mustache (not used in TTD)

---

## Test Coverage

### Recommended Tests

1. **Template Variable Validation**:
   - For each active prompt, extract expected variables
   - Write test asserting code provides all required variables

2. **Template Rendering Tests**:
   - Golden tests for each prompt with real data
   - Verify output structure matches expected format

3. **Integration Tests**:
   - End-to-end tests for each stage (graph, synthesis, narrative)
   - Verify all prompts are called with correct context

---

**End of Audit**

