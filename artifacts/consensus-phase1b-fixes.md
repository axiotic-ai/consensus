# Consensus Phase 1B Fixes

**Date**: 2026-02-19
**Author**: Smiðr

## Fix 1e: Add numpy to pyproject.toml

**File**: `pyproject.toml`

Added `numpy>=1.24` to `[project] dependencies`, matching the version spec already in `requirements.txt`.

## Fix 1f: Guard empty LLM responses

**Files modified**:
- `src/consensus/diffusion/narrative_tasks.py` — 4 guards added:
  - `NarrativeDraftGenerator.generate`: raises `RuntimeError` if LLM returns empty draft
  - `NarrativeDenoiser.identify`: returns empty gaps list with warning on empty response
  - `NarrativeDenoiser.resolve`: raises `RuntimeError` on empty refinement response
  - `NarrativeMerger.merge`: raises `RuntimeError` on empty merge response
- `src/consensus/diffusion/graph_tasks.py` — 1 guard added:
  - `GraphDraftGenerator._a_extract_single_expert`: detects empty response, logs warning, triggers retry loop (consistent with existing retry logic)
- `src/consensus/diffusion/synthesis_tasks.py` — 1 guard added:
  - `SynthesisDraftGenerator.generate`: raises `RuntimeError` on empty synthesis draft

**Rationale**: graph_tasks.py and synthesis_tasks.py denoisers already have XML parse fallbacks that handle empty/malformed content gracefully. The critical unguarded paths were the initial generation methods where empty content would silently propagate as empty strings.

## Fix 1g: Harmonise agreement vocabulary

**Canonical levels** (from `src/consensus/domain/models.py` `Claim.agreement_level`):
`consensus | majority | divided | minority`

**Files modified**:
- `prompts/diffusion/v1/synthesis/gap_resolve.mustache` line 126: `contested` → `divided`
- `prompts/diffusion/v1/synthesis/gap_identify.mustache` line 69: `contested` → `divided`
- `prompts/diffusion/v1/synthesis/fitness_evaluation/dissent_visibility.mustache` lines 89, 92: `contested` → `divided`

**Verification**: `grep -rn 'contested' prompts/` now returns zero hits. All templates use the canonical vocabulary.

## Test Results

162 passed, 26 failed (all pre-existing — async plugin config issues and unrelated assertion failures). No regressions from these changes.
