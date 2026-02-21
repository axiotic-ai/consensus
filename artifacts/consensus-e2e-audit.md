# Consensus Pipeline E2E Audit — Observational Report

**Observer**: Huginn  
**Date**: 2026-02-21  
**Target**: consensus pipeline (`/Users/samj/axiotic/consensus/`)  
**Run analysed**: `artefacts/e2e_run_004/`

---

## 1. Quote Verification Flow

### 1.1 Performance Cap Silently Fails Most Real Quotes

**Location**: `src/consensus/verification/quote_verifier.py:82-90`

The near-match sliding window has a hard performance cap:

```python
if q_len > 150 or len(norm_source) > 5000 or q_len * len(norm_source) > 200000:
    return VerificationResult(status="failed", match_score=1.0)
```

This means any quote >150 chars OR any source text >5000 chars skips near-match entirely and can only pass via exact substring. Expert responses from 12 experts are virtually guaranteed to exceed 5000 chars individually. **The near-match path is dead code in production.**

Only exact substring matches (after normalisation) will pass. LLM-extracted quotes are nearly always paraphrases or partial extractions — exact substring matching will fail on most of them.

### 1.2 Run 004 Shows Verification Never Ran (or Wasn't Persisted)

**Location**: `artefacts/e2e_run_004/graph.yaml`, `artefacts/e2e_run_004/synthesis.yaml`

Every single quote in both files has:
```yaml
verification_status: unverified
match_score: -1.0
```

This is the **default/initial state**, not a verification result. Verified quotes would show `verified`/`near_match`/`failed` with `match_score` >= 0.0. The `verify_graph_quotes()` function in `graph_tasks.py` and `_verify_synthesis_quotes()` in `strategies.py` do set these fields — but the serialized output in run 004 retains the defaults.

**Hypothesis**: Run 004 artefacts were produced by a code path or script that either (a) ran before verification was wired in, or (b) serialized the graph/synthesis before the verification pass executed. The `DiffusionStrategy.run()` does call verification, so this may be a test-script issue rather than a pipeline bug.

### 1.3 Sampled Quotes Are Paraphrases, Not Verbatim

Examining 5 quotes from `graph.yaml`:

| Node | Quote | Assessment |
|------|-------|------------|
| `sen_neglect_policy` | "outcome of decades of deliberate policy neglect" | Paraphrase — likely condensed from longer passage |
| `sen_resource_perversion` | "systemic perversion of the very concept of equitable resource allocation" | Could be verbatim substring — plausible pass if source <5000 chars |
| `policy_implementation_gap` | "a widening chasm between the stated intent..." | Paraphrase/near-verbatim — would need near-match |
| `sen_resource_perversion` | "chronic underfunding of SEN services" | Short phrase — likely exact match candidate |
| `specialist_expertise_reduction` | "there's been a persistent underestimation and devaluing of specialist expertise" | Appears in two experts (05, 09) — possibly verbatim |

**Observation**: The quotes are a mix of plausible near-verbatim extractions and paraphrases. Many would pass exact substring if the source text were short enough, but the 5000-char source cap means the near-match fallback is unreachable.

---

## 2. Citation Pipeline — "0 Citations"

### 2.1 Citation Format Mismatch

**Location**: `src/consensus/diffusion/narrative_tasks.py:230` vs `prompts/diffusion/v1/narrative/draft.mustache`

The prompt instructs:
> Include inline citations using claim IDs (e.g., **[C1, C3]**)

But `parse_citation_markers()` uses regex `r"\[(C\d+(?:,\s*C\d+)*)\]"` — it only matches `[C1]`, `[C1, C3]` format (C followed by digits).

The actual narrative in run 004 uses **full claim IDs**:
```
[claim_policy_practice_chasm, resource_allocation_limitations]
[systemic_neglect_drivers]
```

These don't match the `C\d+` regex. The template variable `claims_with_ids` renders claim IDs as their full string (e.g., `resource_allocation_limitations`), not as `C1`, `C2` short labels.

**Root cause**: The prompt says `[C1, C3]` but the template feeds full claim IDs. The LLM follows the template data, not the example format. The parser then can't find them.

### 2.2 parse_narrative_to_statements Is Never Called

**Location**: grep across entire `src/consensus/` for calls to `parse_narrative_to_statements`

The function is defined at `narrative_tasks.py:237` but **never invoked anywhere in the pipeline**. It is dead code. The `Synthesis.narrative_statements` field defaults to an empty tuple and is never populated during a pipeline run.

This means even if the citation regex were fixed, no code path would execute it.

### 2.3 Narrative Does Contain Citations — They're Just Unparsed

The run 004 narrative is well-cited in its own format:
```
[claim_policy_practice_chasm, resource_allocation_limitations]
[systemic_neglect_drivers]
[systemic_exhaustion_momentum]
```

Every substantive statement has bracketed claim IDs. The LLM followed instructions well — the pipeline just can't read them.

---

## 3. Cost Tracking — Disconnected

### 3.1 CostTracker.record_call() Is Never Called

**Location**: `src/consensus/llm/cost_tracker.py` (defines `record_call`), `src/consensus/llm/client.py` (no reference to CostTracker)

`LLMClient` has **no import of or reference to CostTracker**. The tracker is instantiated in `DiffusionStrategy.run()` and passed to `TTDRunner` -> `TTDManager`, but `TTDManager` only uses it for:

1. `check_budget()` — budget gating (runner.py)
2. `log_stage_summary()` — logging (runner.py)  
3. `calls_by_stage` read — for the completion log (runner.py)

None of these *write* to the tracker. `record_call()` is never invoked. The tracker always shows 0 calls, 0 tokens.

**Consequence**: 
- Budget gating (`check_budget`) always returns True (0 < any limit)
- Stage summaries always show "0 LLM calls"
- Pipeline cost summary in `PipelineResult` is always zeroed

### 3.2 The Wiring Gap

The `CostTracker` needs to be called from `LLMClient.a_generate()` (or a wrapper) every time an LLM call completes. Currently there's no hook — the tracker exists as plumbing with no connection to the water supply.

---

## 4. Fitness / Judge Calibration

### 4.1 Architecture

**Location**: `src/consensus/diffusion/fitness.py`

The fitness evaluator uses **per-dimension LLM-as-judge** — each of 6 dimensions gets its own prompt and independent LLM call. This is a sound design for avoiding dimension interference.

Scoring is 1-5 scale with:
- Hard constraint gates: `groundedness >= 4` for graphs, `faithfulness >= 4` for synthesis
- Weighted-sum selection with stage-specific default weights
- Weak-dimension feedback generation for the denoiser

### 4.2 Score Distribution Concern

Structural reasons fitness scores would cluster at 4-5:

1. **No calibration anchoring**: The fitness prompts are rubric-based but the LLM has no calibration examples. LLM judges exhibit positive bias without examples of what a "2" or "3" looks like.

2. **Self-evaluation bias**: The same model family (Gemini Flash) generates the drafts and evaluates them. Self-evaluation tends toward leniency.

3. **No adversarial dimension**: All 6 dimensions for both graph and synthesis are positively framed ("does it have X?"). There's no dimension that penalizes (e.g., "rate the severity of hallucinations found").

4. **Default score on parse failure is 1**: If the judge occasionally fails to produce valid XML, scores would be bimodal (1 or 4-5). The "all 4-5" observation suggests parsing works fine and the judge is simply lenient.

### 4.3 Weighted Selection Still Functions

Even with compressed 4-5 scores, weighted selection can differentiate trajectories (4.2 vs 4.8 weighted sum). The selection mechanism is sound — the signal-to-noise ratio of the judge is the concern, not the selection algorithm.

---

## 5. Log Coverage Gaps — Summary

| Area | Status | Impact |
|------|--------|--------|
| LLM call counting | **Not wired** — record_call() never called | Budget gating inert; cost reporting zeroed |
| Token usage | **Not tracked** — same root cause | No visibility into token consumption |
| Quote verification results | **Not persisted in run 004** — all show `unverified` defaults | Can't assess actual verification pass rate |
| Narrative citation parsing | **Dead code** — parse_narrative_to_statements never called | No provenance metrics despite citations existing |
| Fitness scores in artefacts | **Not persisted** — only logged, not saved to YAML | Post-hoc calibration analysis impossible |
| Per-step evolution deltas | Logged via `changes_summary` string | Adequate for debugging but not structured |

---

## Findings Summary

| ID | Status | Area | Statement | Severity |
|----|--------|------|-----------|----------|
| F01 | insight | Quote Verifier | Performance cap (150/5000) makes near-match dead code for real workloads | high |
| F02 | observation | Run 004 | All verification_status fields show defaults — verification either didn't run or wasn't persisted | medium |
| F03 | insight | Citations | Regex expects `[C1]` but LLM outputs `[claim_id]` — format mismatch between prompt example and template data | high |
| F04 | insight | Citations | `parse_narrative_to_statements` is defined but never called — provenance pipeline is unwired | high |
| F05 | insight | Cost Tracking | `CostTracker.record_call()` has no call sites — tracker instantiated but never fed data | high |
| F06 | observation | Fitness | Scores cluster at 4-5; no calibration anchoring or adversarial dimensions | medium |
| F07 | observation | Fitness | Fitness scores not persisted to artefact YAML — only visible in transient logs | low |

---

*Observed by Huginn. No interventions proposed — findings forwarded for downstream assessment.*
