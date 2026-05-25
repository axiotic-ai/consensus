#!/bin/bash
# H2H v6: committee_graph with gap cycle + coverage gate vs v5 baseline
# Compare against existing h2h_v5 results (committee_graph = old graph extraction)
set -e
cd "$(cd "$(dirname "$0")/.." && pwd)"
export CONSENSUS_MODEL=google/gemini-3-flash-preview

FIXTURES="autonomous_weapons_q1 ai_education_q1 deep_sea_mining_q1 geoengineering_q1 antibiotic_resistance_q1"

for fixture in $FIXTURES; do
    echo "=== $fixture committee+graph (v6 — gap cycle) ==="
    PYTHONPATH=src .venv/bin/python scripts/test_pipeline.py \
        --responses tests/fixtures/experts/${fixture}/all_responses.yaml \
        --question tests/fixtures/experts/${fixture}/question.yaml \
        --output artefacts/h2h_v6_${fixture}_committee_graph \
        --method committee \
        --force-restart 2>&1 | tail -10
    echo ""
done

echo "=== BATCH COMPLETE ==="
echo ""
echo "Now run coverage analysis and ELO eval:"
echo "  PYTHONPATH=src .venv/bin/python scripts/claim_survival.py  # update for v6 dirs"
echo "  python3 scripts/elo_eval.py artefacts/h2h_v5_*_committee_graph artefacts/h2h_v6_*_committee_graph"
