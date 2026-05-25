#!/bin/bash
set -e
cd "$(cd "$(dirname "$0")/.." && pwd)"
export CONSENSUS_MODEL=google/gemini-3-flash-preview

FIXTURES="autonomous_weapons_q1 ai_education_q1 deep_sea_mining_q1 geoengineering_q1 antibiotic_resistance_q1"

for fixture in $FIXTURES; do
    echo "=== $fixture committee (no graph) ==="
    PYTHONPATH=src .venv/bin/python scripts/test_pipeline.py \
        --responses tests/fixtures/experts/${fixture}/all_responses.yaml \
        --question tests/fixtures/experts/${fixture}/question.yaml \
        --output artefacts/h2h_v5_${fixture}_committee \
        --method committee \
        --no-graph \
        --force-restart 2>&1 | tail -5
    
    echo "=== $fixture committee+graph ==="
    PYTHONPATH=src .venv/bin/python scripts/test_pipeline.py \
        --responses tests/fixtures/experts/${fixture}/all_responses.yaml \
        --question tests/fixtures/experts/${fixture}/question.yaml \
        --output artefacts/h2h_v5_${fixture}_committee_graph \
        --method committee \
        --force-restart 2>&1 | tail -5
done

echo "=== ALL DONE ==="
