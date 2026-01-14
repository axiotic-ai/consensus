# Golden Tests

This directory contains golden/contract tests that verify synthesis outputs
remain stable and conform to expected structure.

## Purpose

Golden tests ensure:
- Output YAML structure matches expected schema
- Traceability requirements are enforced
- Deterministic formatting for diffable artefacts
- Claim IDs remain stable across runs

## Structure

```
golden/
├── README.md
├── test_synthesis_output.py   # Golden test implementations
└── expected/                   # Expected output files
    └── synthesis_v1.yaml
```

## Running Golden Tests

```bash
pytest tests/golden/ -v
```

## Updating Golden Files

When intentionally changing output format:
1. Run tests to see diff
2. Review changes carefully
3. Update expected files if changes are correct
4. Commit with explanation of format change



