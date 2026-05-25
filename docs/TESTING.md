# Testing

The consensus library uses [pytest](https://docs.pytest.org/) with `asyncio_mode = "auto"`. All tests run offline. Every LLM transport seam is stubbed via `monkeypatch` or `AsyncMock`, and YAML I/O uses `tmp_path`.

## Test framework and setup

- Runner: `pytest >= 7.0` with `pytest-asyncio >= 0.21` and `pytest-cov >= 4.0` (all listed in `pyproject.toml` under `[project.optional-dependencies].test`).
- Config lives in `pyproject.toml` under `[tool.pytest.ini_options]`. There is no separate `pytest.ini`.
- Key settings: `testpaths = ["tests"]`, `python_files = ["test_*.py"]`, `python_functions = ["test_*"]`, `addopts = "-v --tb=short"`, `asyncio_mode = "auto"`.
- Python version: `>=3.11` (`pyproject.toml` `[project] requires-python`).

Install dev and test dependencies before running tests for the first time:

```bash
pip install -e ".[dev,test]"
```

## Running tests

After the editable install, `pytest` resolves imports for you:

```bash
pytest -v                       # Run the full suite
pytest tests/unit/              # Unit tests only
pytest tests/integration/       # Integration tests only
pytest tests/golden/            # Golden tests only (scaffolding only — see below)
pytest tests/unit/test_openrouter.py             # Single file
pytest tests/unit/test_openrouter.py::TestOpenRouterClient::test_make_request_timeout   # Single test
```

If you have not done an editable install, prepend `PYTHONPATH=src`. The layout uses `src/` per `[tool.setuptools] package-dir = {"" = "src"}`:

```bash
PYTHONPATH=src pytest -v
PYTHONPATH=src pytest tests/unit/
```

## Test taxonomy

The suite splits by purpose under `tests/`.

| Directory | Purpose | Files |
| --- | --- | --- |
| `tests/unit/` | Module-level tests. One file per source module, isolated with mocks. | 39 `test_*.py` files |
| `tests/integration/` | Pipeline-level tests. Wire multiple components against mocked LLM clients. | `test_patch_denoise.py` |
| `tests/golden/` | Output-shape contract scaffolding. README and `__init__.py` only — no golden tests yet. | scaffolding only |
| `tests/fixtures/` | YAML fixtures and reference data shared across tests. | data only, no tests |
| `tests/test_committee_ensemble.py` | One test file sits at the `tests/` root rather than under `unit/`. | best-of-N ensemble orchestration |

The full tree holds 41 `test_*.py` files. Within `tests/unit/` alone, the suite defines roughly 533 `test_*` functions and methods.

### Unit tests (`tests/unit/`)

One file per source module. Name it `test_<module>.py` to mirror the file under `src/consensus/`. For example, `test_openrouter.py` covers `src/consensus/llm/openrouter.py`.

Coverage hot spots:

- LLM transport and retries: `test_openrouter.py`, `test_retry_failures.py`
- Embeddings: `test_embedding.py`
- Domain models and traceability: `test_domain_models.py`, `test_traceability.py`, `test_errors.py`
- Strategies and pipeline: `test_strategies.py`, `test_diffusion.py`, `test_e2e_pipeline.py`
- Committee: `test_committee.py`, `test_committee_redteam.py`, `test_graph_informed_committee.py`
- Quote provenance: `test_quote_resolution.py`, `test_quote_resolution_redteam.py`, `test_quote_verification.py`
- Fitness and TTD: `test_fitness.py`, `test_fitness_edge_cases.py`, `test_ttd_manager.py`, `test_synthesis_patch_resolver.py`, `test_patch_resolver.py`
- Graph: `test_graph_integrity.py`, `test_graph_models.py`, `test_claim_namespacing.py`, `test_normalise_source_ids.py`
- Narrative and citations: `test_narrative_provenance.py`, `test_citations.py`, `test_citation_enrichment.py`
- Dissent and evidence: `test_dissent.py`, `test_evidence_density.py`, `test_evidence_quality.py`
- Red-team and adversarial: `test_redteam_fixes.py`
- I/O and config: `test_yaml_io.py`, `test_sampling_config.py`, `test_template_utils.py`, `test_prompts.py`, `test_checkpointing.py`
- Single-prompt baseline: `test_parse_synthesis_xml.py`

### Integration tests (`tests/integration/`)

Sparse for now. `test_patch_denoise.py` drives the patch-resolver against multi-step denoise. Like unit tests, integration tests do not hit real LLMs. They wire larger graphs of components against mocked clients.

### Golden tests (`tests/golden/`)

The directory is scaffolded but empty. `tests/golden/README.md` sets out the purpose: check synthesis output shape against `expected/synthesis_v1.yaml`, and document the update steps for deliberate schema changes. The expected fixture file and `test_synthesis_output.py` are not yet committed. Treat this as a documented contract slot. Add shape-stability tests under this directory.

### End-to-end

`tests/unit/test_e2e_pipeline.py` runs a small panel through the full pipeline with a mocked LLM. Real end-to-end runs with live OpenRouter and Jina are not pytest tests. They live in `scripts/` and at the repo root (`run_n50_ttdr_e2e.py`).

## Writing new tests

### File and naming conventions

- File name: `test_<module>.py` to mirror the source module. For example, `test_quote_verification.py` tests `src/consensus/verification/quote_verifier.py`.
- Class name (when class-based): `Test<Subject>`, for example `TestOpenRouterClient`, `TestStrategies`.
- Function name: `test_<behaviour>`, for example `test_make_request_timeout`, `test_a_generate_retries_on_openrouter_error`.
- Place new files under `tests/unit/<module>.py`. Use `tests/integration/` only when the test drives multiple stages.

### Pytest-style vs unittest-style

The tree mixes both styles. Both pass through the same `pytest` runner:

- Pytest-style (preferred for new tests): plain `assert`, `monkeypatch` fixture, `pytest.raises`, class-based or function-based. See `tests/unit/test_openrouter.py` for the canonical example.
- `unittest.TestCase`-style (older, four files): `self.assertEqual` / `self.assertIsInstance`, `setUp` for state, `asyncio.run(...)` to drive coroutines. See `tests/unit/test_strategies.py`.

Prefer pytest-style for new tests. Use `unittest.TestCase` only when you extend an existing file already in that style.

### Async tests

`asyncio_mode = "auto"` picks up async test functions without a decorator:

```python
async def test_a_generate_returns_response() -> None:
    client = OpenRouterClient(LLMConfig(model="test-model", openrouter_api_key="test"))
    ...
```

Nine files set `@pytest.mark.asyncio` explicitly. Both forms work. The bare async signature is enough.

Inside a `unittest.TestCase`, drive coroutines with `asyncio.run(...)`:

```python
result = asyncio.run(strategy.run(self.context, self.responses))
```

### LLM stubbing approach

No test hits the network. Two patterns lead:

1. Monkeypatch the transport seam — `OpenRouterClient._make_request` or `urllib.request.urlopen`:

   ```python
   def stub_request(self, prompt, sampling=None):
       return LLMResponse(content="ok", model="test-model")
   monkeypatch.setattr(OpenRouterClient, "_make_request", stub_request)
   ```

2. Mock the `LLMClient` abstraction at a higher level:

   ```python
   mock_client = MagicMock(spec=LLMClient)
   mock_client.a_generate = AsyncMock(return_value=LLMResponse(
       content=xml_content, model="test-model",
       prompt_tokens=50, completion_tokens=50,
   ))
   ```

For retry-flow tests, prefer a `nonlocal call_count` closure over `MagicMock.side_effect` lists. It is easier to track which attempt is which:

```python
call_count = 0
def stub_request(self, prompt, sampling=None):
    nonlocal call_count
    call_count += 1
    if call_count == 1:
        raise OpenRouterError("Request timed out after 1s")
    return expected
monkeypatch.setattr(OpenRouterClient, "_make_request", stub_request)
```

### What NOT to mock

- Domain dataclasses — build them directly. They are frozen and cheap.
- YAML I/O — write to `tmp_path` and read it back. Four files use this pattern (`test_yaml_io.py`, `test_prompts.py`, `test_ttd_manager.py`, `test_e2e_pipeline.py`).
- The `rapidfuzz`-backed quote verifier — run the real code against in-memory strings.

### Error testing

Use `pytest.raises` with a `match` regex to assert on the message:

```python
with pytest.raises(OpenRouterError, match="Request timed out after 1s"):
    client._make_request("prompt")
```

## Fixtures

### Shared pytest fixtures (`tests/conftest.py`)

```python
@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures"

@pytest.fixture
def prompts_dir() -> Path:
    return Path(__file__).parent.parent / "prompts"
```

These resolve the canonical paths and keep tests relocatable. Pull them in as parameters where you need them.

### YAML fixtures (`tests/fixtures/`)

```
tests/fixtures/
├── experts/<question>/                # Per-question expert panels
│   ├── all_responses.yaml             # List of expert responses
│   ├── question.yaml                  # The question being synthesised
│   ├── personas.yaml                  # (some panels) persona definitions
│   └── responses/                     # (some panels) per-expert files
├── expert_responses/
│   └── sample_responses.yaml
└── outputs/                           # Reference synthesis outputs
```

Each subdirectory under `experts/` is one panel, for example `ai_education_q1` or `policy_governance_50exp_q1`. Roughly 45 panels are committed, including adversarial and corroboration variants for several topics.

### Inline construction

Build domain objects inline for small cases rather than loading YAML:

```python
self.responses = [
    ExpertResponse(
        response_id="expert_1",
        claims=("Claim A",),
        evidence=("Evidence A",),
    )
]
```

Add a new fixture under `tests/fixtures/experts/<question>/` only when more than one test needs the same panel.

## Coverage

No coverage threshold is set. The repo has no CI (`.github/` does not exist). `pytest-cov` is installed for ad-hoc checks:

```bash
pytest --cov=consensus --cov-report=term-missing tests/
```

Or without an editable install:

```bash
PYTHONPATH=src pytest --cov=consensus --cov-report=term-missing tests/
```

## CI integration

None. There is no `.github/workflows/` directory and no CI config in the repo. Run tests by hand before commits. If you add CI later, point it at `pytest -v` after `pip install -e ".[dev,test]"`.
