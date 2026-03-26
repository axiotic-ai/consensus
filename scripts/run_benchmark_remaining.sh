#!/bin/bash
set -euo pipefail
cd /Users/samj/axiotic/consensus
export CONSENSUS_MODEL=google/gemini-3-flash-preview

RESULTS="/Users/samj/axiotic/consensus/artefacts/benchmark_remaining.log"
> "$RESULTS"

# Remaining TTD runs
for fixture in nuclear_fusion predictive_policing universal_basic_income; do
  OUT="artefacts/bench_${fixture}_ttd"
  if [ -f "$OUT/synthesis.yaml" ]; then
    echo "SKIP TTD $fixture — already done" | tee -a "$RESULTS"
    continue
  fi
  echo "=== TTD $fixture started $(date) ===" | tee -a "$RESULTS"
  START=$(date +%s)
  .venv/bin/python3 scripts/test_pipeline.py \
    -r "tests/fixtures/experts/${fixture}_adversarial_q1/all_responses.yaml" \
    -q "tests/fixtures/experts/${fixture}_adversarial_q1/question.yaml" \
    -o "$OUT" -m diffusion 2>&1 | tee -a "$RESULTS" || echo "FAILED TTD $fixture" | tee -a "$RESULTS"
  END=$(date +%s)
  echo "TTD $fixture: $((END-START))s" | tee -a "$RESULTS"
  echo "" | tee -a "$RESULTS"
done

# Gemini Pro committee runs
export CONSENSUS_MODEL=google/gemini-3-flash-preview
for fixture in neurotechnology_regulation deep_sea_mining predictive_policing; do
  OUT="artefacts/bench_${fixture}_committee_pro"
  if [ -f "$OUT/synthesis.yaml" ]; then
    echo "SKIP Pro $fixture — already done" | tee -a "$RESULTS"
    continue
  fi
  echo "=== Pro Committee $fixture started $(date) ===" | tee -a "$RESULTS"
  START=$(date +%s)
  .venv/bin/python3 scripts/test_pipeline.py \
    -r "tests/fixtures/experts/${fixture}_adversarial_q1/all_responses.yaml" \
    -q "tests/fixtures/experts/${fixture}_adversarial_q1/question.yaml" \
    -o "$OUT" -m committee 2>&1 | tee -a "$RESULTS" || echo "FAILED Pro $fixture" | tee -a "$RESULTS"
  END=$(date +%s)
  echo "Pro Committee $fixture: $((END-START))s" | tee -a "$RESULTS"
  echo "" | tee -a "$RESULTS"
done

echo "=== ALL DONE $(date) ===" | tee -a "$RESULTS"
