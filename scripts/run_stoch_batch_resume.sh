#!/bin/bash
set -e
cd "$(cd "$(dirname "$0")/.." && pwd)"
export CONSENSUS_MODEL=google/gemini-3-flash-preview

FIXTURES="autonomous_weapons_q1 ai_education_q1 deep_sea_mining_q1 geoengineering_q1 antibiotic_resistance_q1"

for rep in 2 3; do
  for fixture in $FIXTURES; do
    outdir_c="artefacts/stoch_r${rep}_${fixture}_committee"
    outdir_t="artefacts/stoch_r${rep}_${fixture}_ttd"
    
    if [ ! -d "$outdir_c" ]; then
      echo "=== Rep $rep: $fixture committee === $(date)"
      PYTHONPATH=src .venv/bin/python scripts/test_pipeline.py \
          --responses tests/fixtures/experts/${fixture}/all_responses.yaml \
          --question tests/fixtures/experts/${fixture}/question.yaml \
          --output "$outdir_c" \
          --method committee \
          --no-graph \
          --force-restart 2>&1 | tail -3
    fi

    if [ ! -d "$outdir_t" ]; then
      echo "=== Rep $rep: $fixture TTD === $(date)"
      PYTHONPATH=src .venv/bin/python scripts/test_pipeline.py \
          --responses tests/fixtures/experts/${fixture}/all_responses.yaml \
          --question tests/fixtures/experts/${fixture}/question.yaml \
          --output "$outdir_t" \
          --method diffusion \
          --force-restart 2>&1 | tail -3
    fi
  done
done

echo "=== BATCH COMPLETE === $(date)"
