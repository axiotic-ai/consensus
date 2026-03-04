#!/bin/bash
set -euo pipefail
cd /Users/samj/axiotic/consensus
export CONSENSUS_MODEL=google/gemini-3-flash-preview

RESULTS="/Users/samj/axiotic/consensus/artefacts/benchmark_phase2.log"
> "$RESULTS"

# H1 rerun post-intervention (1/K baseline, both strategies, 3 fixtures)
for fixture in deep_sea_mining predictive_policing gain_of_function; do
  for method in committee diffusion; do
    strat=$([ "$method" = "diffusion" ] && echo "ttd" || echo "committee")
    OUT="artefacts/h1post_${fixture}_1k_${strat}"
    if [ -f "$OUT/synthesis.yaml" ]; then
      echo "SKIP H1post $fixture $strat — already done" | tee -a "$RESULTS"
      continue
    fi
    echo "=== H1post $fixture $strat started $(date) ===" | tee -a "$RESULTS"
    START=$(date +%s)
    .venv/bin/python3 scripts/test_pipeline.py \
      -r "tests/fixtures/experts/${fixture}_adversarial_q1/all_responses.yaml" \
      -q "tests/fixtures/experts/${fixture}_adversarial_q1/question.yaml" \
      -o "$OUT" -m "$method" 2>&1 | tee -a "$RESULTS" || echo "FAILED H1post $fixture $strat" | tee -a "$RESULTS"
    END=$(date +%s)
    echo "H1post $fixture $strat: $((END-START))s" | tee -a "$RESULTS"
    echo "" | tee -a "$RESULTS"
  done
done

echo "=== ALL DONE $(date) ===" | tee -a "$RESULTS"
