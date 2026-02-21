# feat: incremental denoise pipeline — verification preservation, cost tracking, embeddings

## Summary

Overhaul of the TTD (Test-Time Diffusion) denoise pipeline to preserve quote verification through denoise steps, add cost tracking, wire semantic embeddings for retrieval-augmented gap resolution, and harden prompt templates for LLM schema compliance.

### Breaking Changes
None. New features are additive. Patch-based resolver has a feature flag (`incremental_resolve: bool = True` on TTDConfig) for instant rollback to full-regen behaviour.

---

## What Changed (for reviewers coming from `main`)

### 1. Patch-Based Gap Resolver (core fix)
**Problem**: `gap_resolver.resolve()` rebuilt the entire graph/synthesis from LLM XML on each denoise step, creating new `SourceReference` objects with default `unverified` status. Every denoise step destroyed all prior verification work.

**Fix**: New patch-based resolver that applies surgical XML patches (add/modify/remove operations) to the existing graph, preserving `verification_status` on untouched nodes. Falls back to full regen if patch XML is malformed.

**Files**:
- `src/consensus/diffusion/graph_tasks.py` — `GraphDenoiser` now has `_apply_patch()` and `_parse_patch_operations()`
- `src/consensus/diffusion/synthesis_tasks.py` — `SynthesisDenoiser` wired with same patch pattern
- `prompts/diffusion/v1/graph/gap_resolve_patch.mustache` — new template with schema, examples, negative constraints
- `prompts/diffusion/v1/synthesis/gap_resolve_patch.mustache` — synthesis equivalent

**E2E results**: Graph verification went from 0% (run 004) to 81% (run 008). Patch fallback rate: 0% with `gemini-3-flash-preview`.

### 2. Quote Verification System (new)
Verifies that `SourceReference` quotes actually appear in the expert responses they claim to cite. Uses fuzzy matching with configurable thresholds.

**Files**:
- `src/consensus/verification/__init__.py`
- `src/consensus/verification/quote_verifier.py`
- `src/consensus/summarise/strategies.py` — belt-and-suspenders `verify_graph_quotes()` after `_extract_graph()`

### 3. CostTracker (new)
Tracks LLM call counts and token usage per pipeline stage via contextvar-based stage tracking. Wired into `OpenRouterClient`.

**Files**:
- `src/consensus/llm/cost_tracker.py`
- `src/consensus/llm/openrouter.py` — `_call_api()` now reports to CostTracker

**Note**: Shows $0.00 for cost because `input_price_per_1k` defaults to 0. Needs a model pricing table (TODO).

### 4. Semantic Embeddings + Retrieval (new)
Jina embeddings (`jina-embeddings-v3`, 1024 dims) for retrieval-augmented gap resolution. Indexes expert response chunks and graph nodes, retrieves relevant context during `gap_identify`.

**Files**:
- `src/consensus/llm/embedding.py` — Jina client with User-Agent header (required for 200 response)
- `src/consensus/diffusion/embedding_index.py` — FAISS-backed index
- `src/consensus/diffusion/chunking.py` — response chunking for embedding

**Env**: Requires `JINA_API_KEY`.

### 5. Prompt Template Hardening
**Problem**: `gemini-2.5-flash` and `gemini-3-flash-preview` treated XML schemas as suggestions — inventing operations like `remove_source`, referencing non-existent node IDs.

**Fix**: Added `⚠️ CRITICAL CONSTRAINTS` blocks, concrete examples, explicit operation inventories, and negative constraints naming forbidden operations.

**Files**:
- `prompts/diffusion/v1/graph/gap_resolve_patch.mustache`
- `prompts/diffusion/v1/synthesis/gap_resolve_patch.mustache`
- `prompts/diffusion/v1/synthesis/draft.mustache` — XML structure constraints
- `prompts/diffusion/v1/synthesis/fitness_evaluation/faithfulness.mustache` — was requesting YAML while parser expected XML

### 6. Neo4j Export (new, optional)
Exports knowledge graphs to Cypher for Neo4j visualisation.

**Files**:
- `src/consensus/io/neo4j_export.py`
- `scripts/graph_to_neo4j.py`

### 7. Test Coverage
13 new test files, 355 tests total (was 323 on main). Includes:
- `tests/integration/test_patch_denoise.py` — draft→denoise→merge verification preservation
- `tests/unit/test_patch_resolver.py` — patch XML parsing
- `tests/unit/test_synthesis_patch_resolver.py` — synthesis patch path
- `tests/unit/test_cost_tracker.py`
- `tests/unit/test_embedding.py`
- `tests/unit/test_quote_verification.py`
- And 7 more (see diff)

---

## E2E Performance (2×1, gemini-3-flash-preview)

| Metric | main (run 004) | This branch (run 008) |
|--------|---------------|----------------------|
| Graph verification | 0% | **81%** |
| Synthesis verification | 0% | **69%** |
| Patch fallbacks | N/A | **0** |
| LLM calls | 320 | **115** |
| Input tokens | 3.2M | **735K** |
| Runtime | ~8min | **~2.5min** |

---

## Known Issues / TODOs
- CostTracker needs model pricing table (currently $0.00)
- Synthesis initial drafts are thin (1 claim each) — gap resolver compensates but richer drafts would improve downstream
- Narrative merger drops citations (1 in run 008 vs 7 in run 005)
- Circular import between `consensus.diffusion` ↔ `consensus.summarise` forces method-level imports
- Sibling drift pattern between `graph_tasks.py` and `synthesis_tasks.py` — candidate for shared mixin

## Commits (7)
1. `70ed048` — verification, cost tracking, embedding, neo4j export, test coverage
2. `29019c9` — CostTracker wired into OpenRouterClient via contextvar
3. `1cd2602` — patch-based gap resolver with feature flag
4. `dd399d0` — Jina embedding 403 fix (User-Agent header)
5. `5e58b25` — SynthesisDenoiser patch path wired
6. `387bda8` — patch resolver prompt tightening
7. `c640464` — synthesis draft + faithfulness template fixes
