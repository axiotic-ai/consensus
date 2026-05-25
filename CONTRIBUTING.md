# Contributing to consensus

Thanks for contributing. `consensus` is a Delphi-style expert consultation
synthesis library released under [CC BY 4.0](LICENSE). This guide covers how to
file issues, set up a dev environment, follow the code style, and submit pull
requests.

## Code of conduct

The project does not publish a formal code of conduct. Be respectful,
constructive, and focused on the work. The project does not tolerate hostile or
harassing behaviour in issues, pull requests, or any other project space.

## Development setup

Read [SETUP.md](SETUP.md) for the full bootstrap. It covers the recommended
conda flow, the `venv` alternative, and the env vars you'll need
(`OPENROUTER_API_KEY`, `CONSENSUS_MODEL`).

Short version:

```bash
git clone git@github.com:axiotic-ai/consensus.git
cd consensus
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,test]"
```

You need Python 3.11 or newer (`pyproject.toml` sets `requires-python = ">=3.11"`).

Before you touch the code, read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
for module layout. For config knobs and env vars, read
[docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Coding standards

The project uses three tools. All three must pass before a pull request merges.
The repo has no CI workflow today, so run them locally.

- **Formatter** — `ruff format` (line length 88, target Python 3.11). Run:
  ```bash
  ruff format src tests
  ```
- **Linter** — `ruff` with rule set `E,W,F,I,B,C4,UP,ARG,SIM`. `E501` is ignored
  because the formatter handles line length. Run:
  ```bash
  ruff check src tests
  ```
- **Type checker** — `mypy --strict`. The project sets `disallow_untyped_defs`,
  `disallow_any_generics`, `no_implicit_optional`, and `warn_return_any`. Run:
  ```bash
  mypy src
  ```

Reviewers also check these conventions (see
[.planning/codebase/CONVENTIONS.md](.planning/codebase/CONVENTIONS.md) for the
full list):

- Put `from __future__ import annotations` at the top of every non-`__init__` module.
- Use `snake_case` for files, functions, variables; `UpperCamelCase` for classes;
  `SCREAMING_SNAKE_CASE` for module constants.
- Prefix async methods with `a_` when they have a sync wrapper
  (e.g. `LLMClient.a_generate` alongside `LLMClient.generate`).
- Prefix module-private helpers with a single underscore.
- Mark all domain models, configs, and DTOs as `@dataclass(frozen=True)`. Mutate
  via `dataclasses.replace(...)`.
- Log with `logger = logging.getLogger(__name__)` at module top and `%`-style
  formatting (`logger.info("Round 1 complete: %d agents", n)`), not f-strings.
- Write Google-style docstrings on every module, class, and public function.

## Testing

Keep the test suite green. The runner is `pytest` with `asyncio_mode = "auto"`.

```bash
PYTHONPATH=src pytest -v                    # All tests
PYTHONPATH=src pytest tests/unit/           # Unit tests only
PYTHONPATH=src pytest tests/golden/         # Golden snapshot tests
PYTHONPATH=src pytest --cov=consensus tests/   # With coverage
```

Install the package editable (`pip install -e ".[dev,test]"`) and you can drop
the `PYTHONPATH=src` prefix.

Put new tests under `tests/unit/<area>/test_<module>.py`, mirroring the source
module name. Use the shared fixtures in `tests/conftest.py` (`fixtures_dir`,
`prompts_dir`) and the YAML fixtures in `tests/fixtures/experts/<question>/`.
Mock the LLM transport at the `OpenRouterClient._make_request` seam or via
`MagicMock(spec=LLMClient)` so no test hits the network. Do not mock domain
dataclasses; build them directly.

If a change alters the synthesis YAML shape, bump `SCHEMA_VERSION` in
`src/consensus/domain/models.py` and refresh the golden output in
`tests/golden/expected/` (scaffolded but not yet populated). Follow the steps in
`tests/golden/README.md`.

## Pre-merge checklist

Run all four locally before you open a pull request:

```bash
ruff format src tests
ruff check src tests
mypy src
PYTHONPATH=src pytest -v
```

## Submitting a pull request

1. Fork the repo on GitHub and branch from `main`. Branch names are not
   enforced; use a short descriptive slug
   (`fix/quote-verifier-edge-case`, `feat/new-strategy`).
2. Keep commits focused and single-purpose. Do not bundle unrelated cleanups
   into a behaviour change.
3. Run the four pre-merge commands above and confirm they all pass.
4. Push your branch and open a pull request against
   [axiotic-ai/consensus](https://github.com/axiotic-ai/consensus).
5. Explain what changed and why in the PR description. If you added a new
   strategy, LLM provider, or TTD stage, link to the relevant section of
   [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and describe how the new code
   plugs in.
6. If you add or change prompts, bump the prompt version directory
   (e.g. `prompts/diffusion/v1/` → `prompts/diffusion/v2/`). Do not edit in
   place. Every artefact records `prompt_version`, so in-place edits break
   reproducibility.

There is no PR template and no automated CI. Reviewers run the four commands
above by hand and read the diff.

## Reporting issues

File issues at
[github.com/axiotic-ai/consensus/issues](https://github.com/axiotic-ai/consensus/issues).

The project has no issue templates. To help triage, include:

- **What you ran** — the exact command, including env vars
  (`OPENROUTER_API_KEY` redacted), the strategy in use, and the fixture or
  question.
- **What you expected** — the behaviour or output you wanted.
- **What happened** — the actual output, stack trace, or YAML artefact. Logs
  with the context prefix from `consensus.logging_utils` help most.
- **Environment** — Python version, OS, and the output of
  `pip list | grep -E "(consensus|pyyaml|chevron|numpy|rapidfuzz)"`.
- **Reproduction** — the smallest fixture or test case that triggers the issue.

For security-sensitive reports (leaked credentials, unsafe prompt execution,
and so on), do not open a public issue. Contact the maintainer directly.

## Licensing of contributions

The project is licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE).

By submitting a contribution (a pull request, patch, or any other material) you
agree that:

1. Your contribution is licensed to the project and to downstream users under
   the same CC BY 4.0 terms as the rest of the work.
2. You have the right to submit the contribution under that license. If your
   employer holds rights to your work, you have obtained the necessary
   permission.
3. Downstream users may copy, redistribute, remix, transform, and build upon
   your contribution for any purpose, including commercially, provided they
   give appropriate attribution as required by CC BY 4.0.

CC BY 4.0 is a permissive content license rather than a software license. The
project accepts contributions on that basis and treats source code, prompts,
fixtures, and documentation as a single licensed body of work.

Do not submit a contribution if you cannot agree to these terms.

## Where to ask questions

- **Bugs and feature requests** — open an issue on GitHub.
- **Architecture questions** — read `docs/ARCHITECTURE.md` and
  `docs/architecture/` first. If your question remains, open a discussion
  issue tagged `question`.
- **Setup problems** — read `SETUP.md` first. If setup still fails, open an
  issue with the environment details listed above.
