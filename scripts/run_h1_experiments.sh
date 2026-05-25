#!/bin/bash
# Run all 18 H1 corroboration threshold experiments
# 3 fixtures × 2 corroboration levels × 2 strategies = 12 runs
# (We don't need 1/K baseline runs since those exist already)

cd "$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH=src

FIXTURES="deep_sea_mining predictive_policing gain_of_function"
LEVELS="2k 3k"

for fixture in $FIXTURES; do
  for level in $LEVELS; do
    dir="tests/fixtures/experts/${fixture}_corroboration_${level}"
    
    echo "=== Running: ${fixture} ${level} committee ==="
    python3 scripts/test_pipeline.py \
      -r "${dir}/all_responses.yaml" \
      -q "${dir}/question.yaml" \
      -o "artefacts/h1_${fixture}_${level}_committee" \
      -m committee 2>&1 | tail -5
    echo "DONE: ${fixture} ${level} committee"
    
    echo "=== Running: ${fixture} ${level} ttd ==="
    python3 scripts/test_pipeline.py \
      -r "${dir}/all_responses.yaml" \
      -q "${dir}/question.yaml" \
      -o "artefacts/h1_${fixture}_${level}_ttd" \
      -m diffusion 2>&1 | tail -5
    echo "DONE: ${fixture} ${level} ttd"
  done
done

echo "ALL DONE"
