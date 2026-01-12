# Diffusion Prompts v1

Version: `v1.2` (Multi-Prompt Fitness Evaluation)

## Purpose

Prompt templates for the Test-Time Diffusion (TTD) pipeline. These templates
guide the LLM through iterative extraction and refinement of argumentation
graphs and syntheses, with **dimension-specific fitness evaluation prompts**
for focused LLM-as-judge assessment.

## Architecture: Multi-Prompt Fitness Evaluation

Fitness evaluation uses **separate prompts for each dimension** rather than a single combined prompt:

**Benefits**:
- Each dimension evaluated independently with dedicated focus
- Enables parallel LLM calls (6 concurrent evaluations)
- Clearer prompts with less cognitive load per evaluation
- Easier to iterate and improve individual dimensions
- Better evolutionary framing ("communicate with future generations")

**Process**:
1. For each dimension, render its specific prompt template
2. Call LLM to evaluate just that dimension
3. Parse YAML output for that dimension
4. Assemble all 6 dimension scores into a complete `FitnessEvaluation`
5. Generate unified feedback document for next generation

---

## Files

### Graph Generation
- `graph_draft.mustache` - Initial extraction of claims/evidence/relations
- `graph_denoise.mustache` - Identify gaps and refine graph structure
- `graph_merge.mustache` - Merge multiple graph candidates

### Synthesis Generation
- `synthesis_draft.mustache` - Initial synthesis from graph/responses
- `synthesis_denoise.mustache` - Identify ambiguities and refine synthesis
- `synthesis_merge.mustache` - Merge multiple synthesis candidates

### Graph Fitness Evaluation (6 separate prompts)
- `judge_graph_groundedness.mustache` - Evaluate claim-to-evidence anchoring (HARD CONSTRAINT)
- `judge_graph_coverage.mustache` - Evaluate proportional source representation
- `judge_graph_atomicity.mustache` - Evaluate single-proposition claims
- `judge_graph_non_redundancy.mustache` - Evaluate semantic distinctness
- `judge_graph_relation_coherence.mustache` - Evaluate edge justification and typing
- `judge_graph_dissent_preservation.mustache` - Evaluate explicit conflict representation

### Synthesis Fitness Evaluation (6 separate prompts)
- `judge_synthesis_faithfulness.mustache` - Evaluate source accuracy (HARD CONSTRAINT)
- `judge_synthesis_structural_clarity.mustache` - Evaluate logical organization
- `judge_synthesis_dissent_visibility.mustache` - Evaluate disagreement prominence
- `judge_synthesis_neutrality.mustache` - Evaluate absence of advocacy
- `judge_synthesis_traceability.mustache` - Evaluate citation completeness
- `judge_synthesis_completeness.mustache` - Evaluate question/source coverage

---

## Evolutionary Framing

All fitness evaluation prompts frame the assessment as part of an **evolutionary optimization process**:

> "You are one fitness evaluator in a multi-objective evolutionary system.
> Your feedback will guide the next generation of candidate [graphs/syntheses].
> Think of this as communicating with future iterations..."

This framing helps the LLM understand:
- Its role is to provide actionable feedback, not just scores
- The draft will evolve based on this feedback
- Specificity and concrete suggestions are crucial
- It's part of a multi-objective optimization (other dimensions assessed separately)

---

## Template Variables

### Common Variables
| Variable | Type | Description |
|----------|------|-------------|
| `question` | string | The question being addressed |
| `responses` | array | Expert responses |

### Graph-Specific Variables
| Variable | Type | Description |
|----------|------|-------------|
| `current_graph` | object | Current graph state (for denoising) |
| `gaps` | array | Identified gaps to address |
| `retrieved_context` | array | Retrieved content for refinement |
| `fitness_feedback` | string | Assembled feedback from fitness evaluation |

### Synthesis-Specific Variables
| Variable | Type | Description |
|----------|------|-------------|
| `graph` | object | Argumentation graph to synthesise from |
| `current_synthesis` | object | Current synthesis state (for denoising) |
| `graph_nodes` | array | Graph nodes (for reference during evaluation) |
| `graph_edges` | array | Graph edges (for reference during evaluation) |
| `fitness_feedback` | string | Assembled feedback from fitness evaluation |

### Judge-Specific Variables
| Variable | Type | Description |
|----------|------|-------------|
| `draft` | object | Graph or synthesis being evaluated |
| `draft.nodes` | array | Graph nodes (for judge_graph_* prompts) |
| `draft.edges` | array | Graph edges (for judge_graph_* prompts) |
| `draft.claims` | array | Synthesis claims (for judge_synthesis_* prompts) |

---

## Fitness Evaluation Rubrics

Each dimension uses a **9-band criterion-referenced rubric** (inspired by IELTS writing assessment) converted to a 1-5 output scale:

| Band Range | Output Score | Quality Level |
|------------|--------------|---------------|
| 9, 8 | 5 | Exceptional |
| 7, 6 | 4 | Good |
| 5 | 3 | Acceptable |
| 4, 3 | 2 | Below Standard |
| 2, 1 | 1 | Inadequate |

### Graph Evaluation Dimensions

| Dimension | Description | Hard Constraint? |
|-----------|-------------|------------------|
| **Groundedness** | Every claim anchored to verbatim source evidence | **Yes** (must score ≥4) |
| **Coverage** | Proportional representation of all source content | No |
| **Atomicity** | Each claim is a single indivisible proposition | No |
| **Non-Redundancy** | Claims are semantically distinct | No |
| **Relation Coherence** | Edges are justified and correctly typed | No |
| **Dissent Preservation** | Conflicts and minority views are explicit | No |

### Synthesis Evaluation Dimensions

| Dimension | Description | Hard Constraint? |
|-----------|-------------|------------------|
| **Faithfulness** | No novel claims; source material accurately represented | **Yes** (must score ≥4) |
| **Structural Clarity** | Logical organisation into coherent sections | No |
| **Dissent Visibility** | Disagreements prominently and fairly represented | No |
| **Neutrality** | No evaluative language, advocacy, or recommendations | No |
| **Traceability** | Every statement cites specific source_ids | No |
| **Completeness** | All question aspects and sources are covered | No |

---

## Output Format (Per Dimension)

Each dimension prompt outputs:

```yaml
dimension: <dimension_name>
band: <1-9>          # Internal 9-band assessment
score: <1-5>         # Converted output score
rationale: |
  <Multi-line detailed explanation>
suggestions:
  - "<Actionable improvement with specific IDs>"
  - "<Another concrete suggestion>"
# ... dimension-specific additional fields (e.g., critical_issues, exemplars, etc.)
```

---

## Assembled Feedback Document

After evaluating all dimensions, the system assembles them into a unified **Evolutionary Feedback Document** passed to the next denoising iteration:

```markdown
# Fitness Evaluation for Next Generation

This evaluation was performed as part of an evolutionary optimization process...

## Fitness Score Summary

| Dimension | Score | Status |
|-----------|-------|--------|
| Groundedness | 4/5 | ✓ Good |
| Coverage | 3/5 | ⚠️  Needs Work |
...

## Priority Improvements (Score ≤ 3)

### 1. Coverage (Score: 3/5)

**Assessment**: Source r1_s03 is underrepresented...

**Actionable Steps**:
- Add claims from r1_s03 addressing topic X
- Balance representation across all sources

## Strengths to Preserve

- **Groundedness** (4/5): All claims have supporting evidence...

---

## Evolutionary Guidance

This feedback represents one generation in an iterative refinement process...
```

---

## Version History

- **v1.2** (current): Multi-prompt architecture with evolutionary framing
  - Separated each dimension into its own prompt
  - Added evolutionary framing for better LLM guidance
  - Enhanced feedback assembly into unified document

- **v1.1**: Enhanced rubrics with 9-band IELTS-style criterion-referenced assessment

- **v1** (initial): Basic TTD prompts with gap identification and refinement
