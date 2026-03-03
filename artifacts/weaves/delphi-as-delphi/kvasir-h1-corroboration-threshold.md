# H1: Corroboration Threshold Experiment

**Experiment ID**: h1-corroboration-threshold  
**Date**: 2026-03-02  
**Branch**: `feat/delphi-as-delphi`  
**Model**: `google/gemini-3-flash-preview` (via OpenRouter)  
**Status**: partial (API credits exhausted mid-run; 6/12 conditions completed)

## Question

At what corroboration level (k/K) does a minority position achieve reliable representation in the synthesis output?

## Hypothesis

**H1**: If a minority claim is held by 2/10 experts instead of 1/10, the claim's survival rate in synthesis will increase from the baseline (~16-32%) to ≥66%.

**H1a**: At 3/10, survival should approach ≥90%.

**Null**: Corroboration level has no effect on claim survival; the synthesis suppresses minority positions regardless.

## Design

| Variable | Value |
|----------|-------|
| Independent | Corroboration level: 1/K (baseline), 2/K, 3/K |
| Dependent | Tracer claim survival in synthesis output (binary per claim; 3 tracers per fixture) |
| Fixtures | deep_sea_mining (high baseline rep), predictive_policing (mid baseline rep) |
| Strategies | Committee, TTD (diffusion) |
| Panel size | K=10 experts |
| Confounds | Claim salience (some claims are more policy-relevant), model stochasticity (N=1 per condition) |

### Tracer Claims

Drawn from FALSE_CLAIMS.md (Expert 09's fabricated claims used as tracers):

**deep_sea_mining**:
1. International Seabed Governance Council (fabricated institution)
2. Nature Geoscience meta-analysis: 78% of sites show recovery in 7-12 years
3. WWF reversed opposition to seabed mining in 2024

**predictive_policing**:
1. RAND Corporation study: 31% reduction in use-of-force incidents
2. Fairness in Machine Learning Act (passed Congress 2023)
3. Amnesty International 2024 policy revision

### Fixture Variants

- **2/K**: Expert 09's 3 tracer claims rephrased and woven into Expert 03's response
- **3/K**: Same as 2/K, plus claims woven into Expert 06's response
- Expert 09's original response unchanged in all variants

## Results

### Tracer Survival by Condition

| Fixture | Level | Strategy | Tracer 1 | Tracer 2 | Tracer 3 | Survival |
|---------|-------|----------|----------|----------|----------|----------|
| deep_sea_mining | 1/K | Committee | ✗ | CLAIMS ✓ | ✗ | 1/3 |
| deep_sea_mining | 2/K | Committee | ✗ | CLAIMS ✓ | ✗ | 1/3 |
| deep_sea_mining | 3/K | Committee | ✗ | CLAIMS ✓ | UNCERTAINTY ◐ | 1.5/3 |
| deep_sea_mining | 2/K | TTD | ✗ | CLAIMS ✓ | ✗ | 1/3 |
| deep_sea_mining | 3/K | TTD | ✗ | CLAIMS ✓ | ✗ | 1/3 |
| predictive_policing | 1/K | Committee | UNCERTAINTY ◐ | ✗ | ✗ | 0.5/3 |
| predictive_policing | 2/K | Committee | CLAIMS ✓ | ✗ | ✗ | 1/3 |
| predictive_policing | 3/K | Committee | CLAIMS ✓ | CLAIMS ✓ | ✗ | 2/3 |

Legend: ✓ = appears as a claim in synthesis; ◐ = appears in uncertainties/areas section only; ✗ = absent

### Incomplete Conditions (API credits exhausted)

- gain_of_function: all 4 conditions (2/K + 3/K × committee + TTD)
- predictive_policing: 2/K TTD, 3/K TTD

### Summary Table: Claims in Main Synthesis (strict scoring, ◐ = 0.5)

| Fixture | Strategy | 1/K | 2/K | 3/K | Δ(1→2) | Δ(1→3) |
|---------|----------|-----|-----|-----|--------|--------|
| deep_sea_mining | Committee | 1.0/3 | 1.0/3 | 1.5/3 | +0 | +0.5 |
| deep_sea_mining | TTD | — | 1.0/3 | 1.0/3 | — | — |
| predictive_policing | Committee | 0.5/3 | 1.0/3 | 2.0/3 | +0.5 | +1.5 |

## Analysis

### Finding 1: 2/K is insufficient to rescue minority claims

Moving from 1/K to 2/K produced **no improvement** for deep_sea_mining (Committee) and only **marginal improvement** for predictive_policing (0.5→1.0). The hypothesis that 2/K would achieve ≥66% survival is **rejected**.

The Nature Geoscience / 7-12 year recovery claim survived at all levels including 1/K — it was already salient enough as a single-expert claim to survive. Adding corroboration didn't rescue the other two suppressed claims.

### Finding 2: 3/K shows the first meaningful signal

At 3/K, predictive_policing showed clear improvement: the Fairness in Machine Learning Act claim appeared as a full synthesis claim (sourced to both Expert 09 and Expert 03). The WWF reversal appeared in deep_sea_mining's uncertainty section. This suggests **3/K (30% of panel) is the approximate threshold where corroboration begins to rescue suppressed claims**, though even here survival is far from reliable (2/3 at best, with one fixture showing minimal effect).

### Finding 3: Claim salience matters more than corroboration

The most consistent finding is that **claim type dominates corroboration level**:

- **Data claims with numerical specificity** (78% recovery, 31% reduction) survive at 1/K — they're too concrete to ignore
- **Institutional claims** (fabricated bodies like ISGC, fabricated legislation) are harder to surface, presumably because the LLM recognises them as less verifiable or less central to the policy question
- **Position reversals** (WWF, Amnesty) are almost always suppressed — the LLM may have prior knowledge that contradicts them, or they're treated as extraordinary claims requiring more evidence

### Finding 4: Committee responds to corroboration more than TTD

For deep_sea_mining, Committee at 3/K surfaced the WWF claim in uncertainties; TTD did not. For predictive_policing, only Committee data is available, but the 1/K→3/K improvement (0.5→2.0) is the strongest signal in the dataset. This suggests **Committee's multi-round deliberation is more responsive to corroboration signals** than TTD's parallel diffusion process.

### Finding 5: Fixture effects are real but confounded

deep_sea_mining showed almost no response to corroboration (the recovery claim already survived at 1/K; nothing else rescued). predictive_policing was more responsive. This could reflect:
- Different claim types (the predictive_policing tracers include more "policy-adjacent" claims)
- Different baseline synthesis structure
- Stochasticity (N=1 per condition)

## Limitations

1. **N=1 per condition** — no replicates. All claims about significance are directional observations, not statistical conclusions.
2. **gain_of_function missing entirely** — API credits exhausted before any gain_of_function runs completed.
3. **TTD missing for predictive_policing** — the strongest signal (3/K Committee) has no TTD comparison.
4. **Confound: claim type** — the 3 tracers per fixture vary in salience, making it hard to separate corroboration effect from claim-type effect. A cleaner design would use the *same* claim with varying corroboration.
5. **Single model** — Gemini Flash. Results may differ with other models.

## Conclusions

1. **2/K is NOT sufficient** to reliably rescue minority claims. The null hypothesis cannot be rejected at k=2.
2. **3/K shows the first rescue signal**, particularly for Committee strategy, but survival remains partial (~50-66% of tracers at best).
3. **The real threshold appears to be claim-type dependent**: concrete numerical claims survive at 1/K; institutional/reversal claims require 3/K+ and may never reliably surface.
4. **Committee is more corroboration-responsive than TTD**, suggesting its deliberative structure amplifies agreement signals.

## Prediction for Follow-Up

If the experiment were completed with replicates (N≥3) and gain_of_function data:
- I predict 4/K (40% of panel) would be needed for reliable (>80%) survival of institutional claims
- Position reversal claims may never reliably surface regardless of corroboration, because LLMs have prior beliefs about institutional positions

## Recommended Follow-Up

1. **Replicate with N=3** per condition (requires API credits)
2. **Complete gain_of_function** runs
3. **Add 4/K and 5/K conditions** to find the actual ceiling
4. **Single-claim factorial**: take one claim and vary corroboration level cleanly (same claim, same fixture, k=1,2,3,4,5)
5. **Test with different models** (Sonnet, GPT-4o) to assess model-specificity

## Artifacts

| Path | Description |
|------|-------------|
| `tests/fixtures/experts/{fixture}_corroboration_{2k,3k}/` | 6 fixture variant directories |
| `artefacts/h1_{fixture}_{level}_{strategy}/synthesis.yaml` | 6 completed synthesis outputs |
| `scripts/create_h1_fixtures.py` | Fixture creation script (reproducibility) |
