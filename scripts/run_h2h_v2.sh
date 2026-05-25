#!/bin/bash
set -e
cd "$(cd "$(dirname "$0")/.." && pwd)"
export CONSENSUS_MODEL=google/gemini-3-flash-preview

run_one() {
  local fixture=$1 strat=$2 method=$3 extra=$4
  local dir="artefacts/h2h_v2_${fixture}_${strat}"
  if [ -f "$dir/synthesis.yaml" ]; then
    echo "SKIP $dir (exists)"
    return
  fi
  echo "=== Running $fixture / $strat ==="
  .venv/bin/python3 scripts/test_pipeline.py \
    -r "tests/fixtures/experts/${fixture}/all_responses.yaml" \
    -q "tests/fixtures/experts/${fixture}/question.yaml" \
    -o "$dir" \
    -m "$method" $extra
  echo "=== Done $fixture / $strat ==="
}

for fixture in autonomous_weapons_q1 ai_education_q1 deep_sea_mining_q1 geoengineering_q1 antibiotic_resistance_q1; do
  run_one "$fixture" committee_nograph committee "--no-graph"
  run_one "$fixture" committee_graph committee ""
  run_one "$fixture" ttd diffusion ""
done

echo "ALL COMPLETE"
