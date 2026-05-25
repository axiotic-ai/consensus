#!/bin/bash
set -e
cd "$(cd "$(dirname "$0")/.." && pwd)"
export CONSENSUS_MODEL=google/gemini-3-flash-preview

FIXTURES="autonomous_weapons_q1 ai_education_q1 deep_sea_mining_q1 geoengineering_q1 antibiotic_resistance_q1"

LOGFILE=artefacts/stoch_batch.log
mkdir -p artefacts
echo "=== Stochasticity batch started: $(date) ===" > "$LOGFILE"

for rep in 1 2 3; do
  for fixture in $FIXTURES; do
    echo "=== Rep $rep: $fixture committee (no graph) === $(date)" | tee -a "$LOGFILE"
    PYTHONPATH=src .venv/bin/python scripts/test_pipeline.py \
        --responses tests/fixtures/experts/${fixture}/all_responses.yaml \
        --question tests/fixtures/experts/${fixture}/question.yaml \
        --output artefacts/stoch_r${rep}_${fixture}_committee \
        --method committee \
        --no-graph \
        --force-restart 2>&1 | tail -5 | tee -a "$LOGFILE"

    echo "=== Rep $rep: $fixture TTD === $(date)" | tee -a "$LOGFILE"
    PYTHONPATH=src .venv/bin/python scripts/test_pipeline.py \
        --responses tests/fixtures/experts/${fixture}/all_responses.yaml \
        --question tests/fixtures/experts/${fixture}/question.yaml \
        --output artefacts/stoch_r${rep}_${fixture}_ttd \
        --method diffusion \
        --force-restart 2>&1 | tail -5 | tee -a "$LOGFILE"
  done
done

echo "=== Stochasticity batch complete: $(date) ===" | tee -a "$LOGFILE"
