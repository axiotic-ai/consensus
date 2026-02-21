# Consensus Phase 2 — Correctness Fixes

**Date**: 2026-02-19
**Author**: Smiðr

## Fix 2a: Synthesis claims added to narrative merge prompt

- **`prompts/diffusion/v1/narrative/narrative_final_merge.mustache`**: Added `## Source Claims` section with `{{#synthesis}}{{#claims}}` block, matching the pattern from `narrative_critique.mustache`. Added instruction: "Do not drop any claims from the source data. If drafts disagree about a claim, preserve both perspectives. Faithfulness to the source claims takes priority over narrative flow."
- **`src/consensus/diffusion/narrative_tasks.py`**: `NarrativeMerger.__init__` now accepts `context_synthesis: Synthesis | None = None`. The `merge()` method passes formatted synthesis data to the template via `format_synthesis_for_template()`.
- **`src/consensus/summarise/strategies.py`**: Updated `NarrativeMerger` instantiation to pass `context_synthesis=synthesis`.

## Fix 2b: Expert response delimitation

Wrapped raw expert response content in `<expert_response>` XML tags in all mustache templates that inject them:

- `prompts/diffusion/v1/graph/extraction_single.mustache` — `<expert_response id="{{expert_id}}">{{{response}}}</expert_response>`
- 6 synthesis fitness evaluation templates (`completeness`, `dissent_visibility`, `faithfulness`, `neutrality`, `structural_clarity`, `traceability`) — `<expert_response id="{{response_id}}">{{response}}</expert_response>`

## Fix 2c: Evidence requirement in resolution prompt

- **`prompts/diffusion/v1/graph/resolution.mustache`**: Added `<quote>` elements to the edge examples in the XML schema. Added guideline #4: "Every edge must include a `<quote>` element containing a verbatim excerpt from the source claim text that justifies the relationship."

## Fix 2d: Pipeline wall-clock timeout

- **`src/consensus/diffusion/runner.py`**:
  - Added `max_stage_seconds: int = 1800` to `TTDConfig`.
  - Added `_stage_start_time` tracking in `TTDManager`.
  - Added wall-clock check at the start of each denoising step in `_evolve_trajectory()`. On timeout, logs a warning and returns early, allowing the runner to merge whatever trajectories completed.

## Fix 2e: Test failures resolved

1. `test_default_config` — Updated stale assertions: `n_denoise_steps` 5→3, `retrieval_top_k` 5→25.
2. `test_default_sampling_config` — Updated stale assertion: `top_k_choices` (0,20,40,100)→(40,).
3. `test_single_prompt_strategy_parsing` — Changed `self.mock_client.generate` to `self.mock_client.a_generate = AsyncMock(...)`, wrapped `strategy.run()` in `asyncio.run()`.
4. `test_committee_not_implemented` — Wrapped `pipeline.run()` in `asyncio.run()`.

**Result**: All 4 targeted tests pass. 6 other pre-existing async test failures (HybridRetriever, ResponseOnlyRetriever) remain — these were not in scope.
