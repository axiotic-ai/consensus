# Development

This doc covers the daily developer loop for `consensus`. It walks you through local setup, the lint and type-check chain, tests, debugging, and the file-layout rules for new code. For config values see `docs/CONFIGURATION.md`. For the full test taxonomy see `tests/golden/README.md` and the testing section below.

## Local setup

`consensus` is a `src/`-layout Python library. Install it editable with the `dev` and `test` extras and you have the full inner loop. No JavaScript, no Docker, no database.

1. Clone and enter the repo.
2. Create an isolated environment. Either:
   - Conda (matches `SETUP.md` Option 1/2):
     ```bash
     conda create -n consensus python=3.11 -y
     conda activate consensus
     ```
   - Or venv:
     ```bash
     python3.11 -m venv .venv
     source .venv/bin/activate
     ```
3. Install in editable mode with dev and test extras:
   ```bash
   python -m pip install -U pip
   python -m pip install -e ".[dev,test]"
   ```
4. Export the secrets you need. Nothing loads automatically — `python-dotenv` is not on the import path.
   ```bash
   export OPENROUTER_API_KEY="sk-or-v1-..."
   export JINA_API_KEY="..."           # only if you run the diffusion strategy with semantic retrieval
   export CONSENSUS_MODEL="google/gemini-2.5-flash"   # optional, this is the default
   ```
   See `docs/CONFIGURATION.md` for the full variable list and defaults.
5. Smoke-check the install:
   ```bash
   pytest -v -k "not e2e" tests/unit/test_yaml_io.py
   ```

The repo is the editable install root. `pyproject.toml` sets `package-dir = {"" = "src"}`, so `pip install -e .` registers `src/consensus` on `sys.path`. After that, `import consensus` works from any cwd. If you skip the editable install, run with `PYTHONPATH=src` instead. The README and the CI-style commands cover both paths.

A `setup_env.sh` helper at the repo root bootstraps the conda path. You do not need it.

## Build commands

There is no compile step. The package is pure Python and ships a `py.typed` marker (`pyproject.toml:49`). The dev loop runs lint, type-check, and tests straight against the source tree.

| Command | What it does |
| --- | --- |
| `pip install -e ".[dev,test]"` | Editable install plus mypy, ruff, types-PyYAML, pytest, pytest-cov, pytest-asyncio. |
| `ruff check src tests` | Lint. Rules: `E,W,F,I,B,C4,UP,ARG,SIM`. `E501` is off — the formatter handles line length. |
| `ruff check --fix src tests` | Apply safe fixes (mostly import ordering). |
| `ruff format src tests` | Format. Line length 88, target `py311`. |
| `mypy src` | Strict type check. `disallow_untyped_defs`, `disallow_any_generics`, `no_implicit_optional`, `warn_return_any`, `warn_unused_ignores`. |
| `pytest -v` | Run the test suite. `addopts = "-v --tb=short"` is baked in. |
| `pytest --cov=consensus tests/` | Coverage report. No threshold is enforced. |

There is no `Makefile`, no `tox.ini`, no orchestration script. Run the four commands above in order before you open a PR.

## Code style

One toolchain handles both linting and formatting: **ruff**. There is no separate Prettier, Black, or isort step. Ruff rule `I` delivers isort behaviour.

- **Formatter:** `ruff format`, line length 88, Python 3.11 target.
- **Linter:** `ruff check`, rule selection `E,W,F,I,B,C4,UP,ARG,SIM`. `E501` is off — the formatter handles line length.
- **Import sort:** ruff isort, `known-first-party = ["consensus"]`.
- **Type checker:** `mypy --strict` on `src/`. The `chevron` import gets `ignore_missing_imports` (`pyproject.toml:62`).
- **Naming and structure conventions** rely on social enforcement, not lint. The patterns are:
  - Files and functions: `snake_case`.
  - Module-private helpers: leading underscore (`_normalise_source_ids`).
  - Constants: `SCREAMING_SNAKE_CASE` at module top (`SCHEMA_VERSION`, `MODEL_PRICING`).
  - Classes: `UpperCamelCase` with role suffixes: `Strategy`, `Runner`, `Generator`, `Denoiser`, `Merger`, `Renderer`, `Resolver`, `Verifier`, `Evaluator`, `Client`, `Config`, `Error`.
  - Async and sync siblings on one client: prefix the async with `a_` (`a_generate` and `generate` on `LLMClient`).
  - Every non-`__init__` module starts with `from __future__ import annotations`.
  - Every module declares `logger = logging.getLogger(__name__)` at the top.
  - Logging uses `%`-style formatting (`logger.info("Round %d done", n)`), not f-strings.
  - Domain models are `@dataclass(frozen=True)`. Collections default to `tuple()` via `field(default_factory=tuple)`. Mutations flow through `dataclasses.replace(obj, field=...)`.
  - Validation sits in `__post_init__` (see `SamplingConfig.__post_init__` in `src/consensus/config.py:126`).
  - Public sequence inputs are typed `Sequence[T]`, not `list[T]`.

There is no `.editorconfig` and no pre-commit hook. Run `ruff format` and `mypy src` by hand.

## Running tests

The test runner is pytest. `.planning/codebase/TESTING.md` documents layout, fixtures, and mocking patterns. This section covers the day-to-day workflow.

### Run the whole suite

```bash
pytest -v
```

The `pyproject.toml` config sets `testpaths = ["tests"]`, `python_files = ["test_*.py"]`, `asyncio_mode = "auto"`. Async tests need no decorator.

### Run a subset

```bash
pytest -v tests/unit/                            # unit tests only
pytest -v tests/integration/                     # integration tests only
pytest -v tests/golden/                          # golden snapshot tests
pytest -v tests/unit/test_openrouter.py          # one module
pytest -v tests/unit/test_openrouter.py::TestOpenRouterClient::test_make_request_timeout
pytest -v -k "quote and not redteam"             # keyword filter
pytest -v -x                                     # stop on first failure
pytest -v --lf                                   # rerun last failures
pytest -v -s tests/unit/test_strategies.py       # show stdout/stderr
```

If you skipped `pip install -e`, prefix with `PYTHONPATH=src`:

```bash
PYTHONPATH=src pytest -v
```

### Coverage

```bash
pytest --cov=consensus --cov-report=term-missing tests/
```

No threshold is enforced. `pytest-cov >= 4.0` is installed for ad-hoc checks.

### Writing new tests

- Mirror the source module: a test for `src/consensus/llm/openrouter.py` lives at `tests/unit/test_openrouter.py`.
- Write pytest-style tests: function-based, or `class TestX:` without inheriting `unittest.TestCase`. The tree mixes both styles for historical reasons — 4 of 41 test files extend `unittest.TestCase`. Do not extend `unittest.TestCase` unless you are editing a file already in that style.
- Two shared fixtures live in `tests/conftest.py`: `fixtures_dir` and `prompts_dir`. Use them instead of hand-building paths.
- Mock at the transport seam (`OpenRouterClient._make_request` or `urllib.request.urlopen`) so no test hits the network. Mock `LLMClient` with `MagicMock(spec=LLMClient)` and `a_generate = AsyncMock(return_value=LLMResponse(...))`.
- Do not mock domain dataclasses. They are frozen and cheap — instantiate them directly.
- YAML I/O uses `tmp_path` and a real round-trip. Do not mock it.
- Golden tests under `tests/golden/` pin the YAML artefact shape. `tests/golden/README.md` describes the update steps.

## Adding a new strategy

The synthesis layer has three strategies today: `CommitteeStrategy`, `DiffusionStrategy`, `SinglePromptStrategy`, all in `src/consensus/summarise/strategies.py`. The `SynthesisStrategy` Protocol sits at `src/consensus/summarise/strategies.py:567`:

```python
@runtime_checkable
class SynthesisStrategy(Protocol):
    async def run(
        self,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
    ) -> PipelineResult: ...
```

To add a fourth strategy:

1. Implement a class with `async def run(self, context, responses) -> PipelineResult`. Put it alongside the others in `strategies.py`, or — preferred for anything non-trivial — in a new module under `src/consensus/summarise/`. The existing `strategies.py` is already 1700+ lines and shows up as tech debt in `.planning/codebase/CONCERNS.md`.
2. Wire it into the `SynthesisPipeline.__init__` ladder at `src/consensus/summarise/pipeline.py:103` (the `if method == "diffusion": ... elif method == "single_prompt": ... elif method == "committee": ...` chain).
3. Extend the `method: Literal[...]` type on `SynthesisPipeline.__init__` (`pipeline.py:73`) and on the `--method` argument in `scripts/test_pipeline.py`.
4. Place prompts under `prompts/<strategy>/v1/`. Bump the version directory rather than editing in place. Every artefact records `prompt_version`, and prompt subdirectories are the unit of versioning.
5. Add tests at `tests/unit/test_<strategy>.py` plus an integration entry under `tests/integration/`.
6. The shared post-processing chain `_post_process_synthesis` (`strategies.py:446-554`) ties together quote resolution, verification, coverage, revision, citations, and minority reports. Call it from your strategy unless you have a deliberate reason not to.

## Adding a new LLM adapter

Two ABCs in `src/consensus/llm/` form the transport layer:

- `LLMClient` (`src/consensus/llm/client.py:34`) — requires `async def a_generate(self, prompt, sampling) -> LLMResponse`. The base class provides a sync `generate(...)` wrapper.
- `EmbeddingClient` (`src/consensus/llm/embedding.py:50`) — the equivalent for embeddings.

To add a new provider:

1. Subclass `LLMClient` in a new module under `src/consensus/llm/`. Use `OpenRouterClient` (`src/consensus/llm/openrouter.py`) as the reference. It handles retries (`for attempt in range(self._config.max_retries)` with exponential `await asyncio.sleep(2**attempt)`), 429 backoff, timeout wrapping, and cost tracking.
2. If the provider has config knobs that differ from `LLMConfig`, add a dataclass to `src/consensus/config.py` with a `from_env` classmethod. Use `@dataclass(frozen=True)`. Validate in `__post_init__`.
3. Both existing adapters use stdlib `urllib.request` only — no `requests`, no `httpx`, no SDK. This is a deliberate constraint: zero-runtime-dep adapters. If you need a third-party HTTP client, raise it for discussion first.
4. If the provider has token-priced models, add entries to `MODEL_PRICING` in `src/consensus/llm/cost_tracker.py:28`. Include a `# Source: ...` provenance comment.
5. Tests: `tests/unit/test_<provider>.py`. Monkeypatch `urllib.request.urlopen` to return canned bytes. Cover the retry path, the 429 path, the timeout path, and a happy path.
6. There is no provider registry to update. Callers build the adapter directly and pass it into `SynthesisPipeline(llm_client=...)`.

## Adding a TTD stage

The diffusion strategy already has three stages (graph, synthesis, narrative) wired through one generic `TTDRunner[T]` (`src/consensus/diffusion/runner.py`). To add a fourth:

1. Create `src/consensus/diffusion/<stage>_tasks.py` implementing the building-block Protocols from `src/consensus/diffusion/protocols.py`: `DraftGenerator[T]`, `GapIdentifier[T]`, `GapResolver[T]`, `Merger[T]`. See `synthesis_tasks.py` for the pattern.
2. Add the dimension constants at the top of `strategies.py`. Three lists live there today (`GRAPH_FITNESS_DIMENSIONS`, `SYNTHESIS_FITNESS_DIMENSIONS`, `NARRATIVE_FITNESS_DIMENSIONS`) at `strategies.py:68`. Add a fourth list and a fitness rubric file per dimension at `prompts/diffusion/v1/<stage>/fitness_evaluation/<dim>.mustache`.
3. Add a private `_extract_<thing>` or `_generate_<thing>` method on `DiffusionStrategy` and call it from `DiffusionStrategy.run`.
4. Drop the prompt templates at `prompts/diffusion/v1/<stage>/`. Partials use a leading underscore (`_persona.mustache`).
5. Tests: `tests/unit/test_<stage>_tasks.py` plus an integration test that uses the fixture pattern under `tests/fixtures/experts/<question>/`.

## File-layout conventions

The package layers in `src/consensus/` are dependency-ordered. Inner layers do not import outer ones.

- `domain/` — frozen value types, error hierarchy. Depends on stdlib only.
- `io/` — YAML, XML, Cypher serialisation, checkpoints. Depends on `domain/`.
- `llm/` — provider adapters, cost tracker. Depends on `domain/`, `config`.
- `diffusion/` — generic TTD runner, stage tasks, retrievers. Depends on `llm/`, `domain/`, `io/`.
- `summarise/` — strategies, pipeline façade, prompt rendering, committee orchestration. Depends on every layer below.

Two cross-cutting modules live alongside the layers because both `summarise/committee/` and `summarise/strategies.py` (Diffusion) consume them:

- `src/consensus/resolution/quote_resolver.py` — LLM-driven quote resolution.
- `src/consensus/verification/quote_verifier.py` — rapidfuzz-driven verbatim check.

Put a new utility used by both Committee and Diffusion under `resolution/` or `verification/`, not under `summarise/`. The post-processing chain `_post_process_synthesis` (`strategies.py:446`) ties the two strategies together.

Other location rules:

- Domain model fields: add to `src/consensus/domain/models.py`. Default collection fields to `field(default_factory=tuple)`. Bump `SCHEMA_VERSION` in the same file when the artefact YAML shape changes.
- New experiment script: `scripts/<name>.py`. Invoke with `PYTHONPATH=src`. If it needs a fixture, put it under `tests/fixtures/experts/<question>/`.
- New shell batch driver: `scripts/run_*.sh` or root `run_*.sh`, matching the existing naming.
- New prompt: `prompts/<stage>/v<N>/`. Do not edit existing versioned subtrees in place — bump the version directory and update the call site. Every artefact records `prompt_version` for reproducibility.

Importers reach for the concrete module path: `from consensus.llm.openrouter import OpenRouterClient`, not `from consensus import OpenRouterClient`. Submodule `__init__.py` files are typically empty. `consensus/__init__.py` exports only `configure_logging`.

## Branch conventions

Contributor-facing conventions live in `CONTRIBUTING.md` at the repo root. There is no `.github/PULL_REQUEST_TEMPLATE.md`. Recent branches in `git log` use shapes like `feat/mobius-experiment` and `fix/source-parser-and-draft-recovery`. The main branch is `main`. <!-- VERIFY: whether the team has an unwritten convention for branch names beyond what shows up in recent history -->

Commit message prefixes from recent history: `feat:`, `fix:`, `chore:`, `perf:`, `refactor:`, `fix(F-004):` (with a tracked-fix ID). The style follows Conventional Commits informally. No hook enforces it. <!-- VERIFY: whether a Conventional Commits spec is officially adopted -->

## PR process

There is no `.github/PULL_REQUEST_TEMPLATE.md` and no CI pipeline. `.github/workflows/` is absent — `.planning/codebase/CONCERNS.md` flags this. The lint, type, and test chain is local-only. Before you open a PR:

1. Run the local gate: `ruff format src tests && ruff check src tests && mypy src && pytest -v`. Nothing in CI will catch what you miss.
2. Keep commits atomic. The history is full of focused fixes — `58e7254 fix: scale committee claims cap with panel size + citation preservation`, `ed3b1e1 perf: replace pure-Python Levenshtein with rapidfuzz C implementation`. Match that shape.
3. If you change the artefact YAML shape, bump `SCHEMA_VERSION` in `src/consensus/domain/models.py` and update or add a golden test.
4. If you change a prompt's semantics, create a new version directory (`prompts/<stage>/v<N+1>/`) and update the call site. Do not edit in place.
5. Open the PR on GitHub. The `gh` CLI works. Recent PRs (#26, #27) used the standard GitHub flow.

<!-- VERIFY: review-process expectations (number of approvals, named reviewers) used by the team -->

## Debugging tips

- **Per-call LLM logging.** Set `LOG_LEVEL=DEBUG` to see per-request detail from `OpenRouterClient` (`src/consensus/llm/openrouter.py:151`). Logs carry the current `trajectory / phase / step / stage` labels as a prefix. See `consensus.logging_utils.{set_llm_context, clear_llm_context, format_llm_context}`. Trajectory labels are the fastest way to find which LLM call inside a 50-persona committee blew up.
- **Stage breadcrumbs.** Strategy `run` methods log `Round 1 complete: %d agents, %.1fs` between stages on purpose. Search for `logger.info` lines in `strategies.py` and `committee/orchestrator.py` for the canonical breadcrumb set.
- **Cost tracking.** Pass a `CostTracker(model_name=...)` to the strategy and call `cost_tracker.log_stage_summary(stage)` to see token counts and dollar cost per stage. `MODEL_PRICING` in `src/consensus/llm/cost_tracker.py` carries the rate table. Note: `google/gemini-3-flash-preview` is duplicated in that dict with `(0.0, 0.0)` as the second entry. Cost reports for that model will read `$0` until the duplicate is removed. `.planning/codebase/CONCERNS.md` tracks it.
- **Checkpoints.** `DiffusionStrategy.run` writes per-stage checkpoints via `CheckpointManager` (`src/consensus/io/checkpoints.py`). To force a fresh run, set `force_restart=True` on `PipelineContext`. The default is `False` (safe).
- **Run a strategy end-to-end against a fixture.** `scripts/test_pipeline.py` is the smoke runner:
  ```bash
  PYTHONPATH=src python scripts/test_pipeline.py \
      --responses tests/fixtures/experts/ai_education_q1/all_responses.yaml \
      --question tests/fixtures/experts/ai_education_q1/question.yaml \
      --output artefacts/test_run_committee \
      --method committee
  ```
- **`pytest -s` shows logger output** during a test. Combine with `LOG_LEVEL=DEBUG` to see per-LLM-call breadcrumbs from inside the test.
- **Failing quote verification.** Failures do not drop silently. They show up in `VerificationSummary` with `verification_status` set to `failed` or `absent`. Inspect the resulting `Synthesis.verification` field rather than guessing.
- **Fragile area to be careful around.** `_post_process_synthesis` (`strategies.py:446-554`) is an 8-step pipeline. Step ordering matters and no unit test pins it. Add a step-boundary log when you touch it and run `test_quote_resolution*.py`, `test_normalise_source_ids.py`, `test_dissent.py` together. See `.planning/codebase/CONCERNS.md` for the full fragile-area inventory.

## Next steps

- Configuration reference: `docs/CONFIGURATION.md`.
- Module layout and architectural constraints: `docs/ARCHITECTURE.md`.
- Testing patterns in detail: `.planning/codebase/TESTING.md` and `tests/golden/README.md`.
- Known tech debt, fragile areas, and missing CI: `.planning/codebase/CONCERNS.md`.
