# E2E Pipeline Test Fix — Mock LLM Dispatch

**Date**: 2026-02-19
**Status**: Complete

## Problem

The E2E test (`tests/unit/test_e2e_pipeline.py`) had 3 failing tests because the mock LLM's prompt dispatch logic had ordering issues:

1. **Fitness prompts** matched narrative checks before reaching the fitness check (narrative fitness templates contain words like "refine", "improve", "narrative")
2. **Synthesis draft** prompt fell through to fallback instead of matching synthesis check
3. Graph ended up with empty nodes due to cascading parse failures

## Fix Applied

The mock LLM dispatch was reordered with more specific matchers:

1. **Fitness check moved early** — uses distinctive "evolutionary fitness" marker that all fitness templates share
2. **Synthesis draft** uses distinctive "neutral facilitator" + "synthesi" match
3. **Graph gap stages** use "analyzing" + "graph" and "retrieved" + "graph"
4. **Narrative stages** checked last with specific template phrases ("merging multiple narrative", "strict editor", "expert editor refining", "summarizing the results")
5. **Synthesis gap resolve** returns proper `<synthesis>` XML with `<claims>`, `<areas_of_agreement>`, `<areas_of_disagreement>`

## Verification

- `pytest tests/unit/test_e2e_pipeline.py -v` — **4/4 passed**
- `pytest tests/ -q` — **244/244 passed**, zero regressions
