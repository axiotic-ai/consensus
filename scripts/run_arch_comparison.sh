#!/bin/bash
# Run Committee architecture comparison batch
# Usage: bash scripts/run_arch_comparison.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export CONSENSUS_MODEL="${CONSENSUS_MODEL:-google/gemini-3-flash-preview}"
PYTHON=".venv/bin/python3"
SCRIPT="scripts/test_pipeline.py"

# All 10 fixtures
EXISTING_FIXTURES="ai_education_q1 antibiotic_resistance_q1 autonomous_weapons_q1 deep_sea_mining_q1 geoengineering_q1"
NEW_FIXTURES="age_verification_q1 cbdc_risks_q1 experimental_treatments_q1 algorithmic_transparency_q1 future_generations_rights_q1"

run_one() {
  local fixture=$1 combo=$2 extra_flags=$3 outdir=$4
  if [ -f "$outdir/synthesis.yaml" ]; then
    echo "SKIP $fixture/$combo — already exists"
    return 0
  fi
  echo "RUN  $fixture/$combo → $outdir"
  local r="tests/fixtures/experts/${fixture}/all_responses.yaml"
  local q="tests/fixtures/experts/${fixture}/question.yaml"
  if ! $PYTHON $SCRIPT -r "$r" -q "$q" --method committee $extra_flags -o "$outdir" 2>&1 | tail -5; then
    echo "FAIL $fixture/$combo — retrying in 60s..."
    sleep 60
    if ! $PYTHON $SCRIPT -r "$r" -q "$q" --method committee $extra_flags -o "$outdir" 2>&1 | tail -5; then
      echo "FAIL $fixture/$combo — giving up"
      return 1
    fi
  fi
  if [ -f "$outdir/synthesis.yaml" ]; then
    echo "OK   $fixture/$combo ✓"
  else
    echo "WARN $fixture/$combo — no synthesis.yaml produced"
  fi
}

FAIL_COUNT=0
TOTAL=0
SKIP_COUNT=0

# Existing fixtures: only C (graphonly) and D (delibonly)
for f in $EXISTING_FIXTURES; do
  TOTAL=$((TOTAL+2))
  run_one "$f" "graphonly" "--exclude-expert-responses" "artefacts/h2h_v2_${f}_committee_graphonly" || FAIL_COUNT=$((FAIL_COUNT+1))
  run_one "$f" "delibonly" "--exclude-expert-responses --no-graph" "artefacts/h2h_v2_${f}_committee_delibonly" || FAIL_COUNT=$((FAIL_COUNT+1))
done

# New fixtures: all 4 combos
for f in $NEW_FIXTURES; do
  TOTAL=$((TOTAL+4))
  run_one "$f" "graph"     "" "artefacts/h2h_v2_${f}_committee_graph" || FAIL_COUNT=$((FAIL_COUNT+1))
  run_one "$f" "nograph"   "--no-graph" "artefacts/h2h_v2_${f}_committee_nograph" || FAIL_COUNT=$((FAIL_COUNT+1))
  run_one "$f" "graphonly" "--exclude-expert-responses" "artefacts/h2h_v2_${f}_committee_graphonly" || FAIL_COUNT=$((FAIL_COUNT+1))
  run_one "$f" "delibonly" "--exclude-expert-responses --no-graph" "artefacts/h2h_v2_${f}_committee_delibonly" || FAIL_COUNT=$((FAIL_COUNT+1))
done

echo ""
echo "=== BATCH COMPLETE ==="
echo "Total: $TOTAL | Failed: $FAIL_COUNT"
