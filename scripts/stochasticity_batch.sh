#!/bin/bash
# Stochasticity batch: 5 fixtures × 2 strategies × 3 repeats = 30 runs
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"

export CONSENSUS_MODEL=google/gemini-3-flash-preview
PYTHON=".venv/bin/python3"
SCRIPT="scripts/test_pipeline.py"

FIXTURES=(deep_sea_mining_q1 geoengineering_q1 antibiotic_resistance_q1 ai_education_q1 autonomous_weapons_q1)
REPS=(1 2 3)

DONE=0
FAIL=0
SKIP=0

run_one() {
    local fixture=$1 strategy=$2 repeat=$3 extra_flags="${4:-}"
    local outdir="artefacts/stoch_r${repeat}_${fixture}_${strategy}"
    
    if [ -f "$outdir/synthesis.yaml" ]; then
        echo "$(date '+%H:%M:%S') SKIP: $outdir"
        SKIP=$((SKIP+1))
        return 0
    fi
    
    local method_args
    if [ "$strategy" = "committee" ]; then
        method_args="--method committee --no-graph"
    else
        method_args="--method diffusion"
    fi
    
    local resp="tests/fixtures/experts/${fixture}/all_responses.yaml"
    local quest="tests/fixtures/experts/${fixture}/question.yaml"
    
    echo "$(date '+%H:%M:%S') RUN: $outdir"
    if PYTHONPATH=src $PYTHON $SCRIPT -r "$resp" -q "$quest" -o "$outdir" $method_args $extra_flags 2>&1 | tail -5; then
        if [ -f "$outdir/synthesis.yaml" ]; then
            echo "$(date '+%H:%M:%S') OK: $outdir"
            DONE=$((DONE+1))
            return 0
        fi
    fi
    
    echo "$(date '+%H:%M:%S') FAIL (retry in 60s): $outdir"
    sleep 60
    if PYTHONPATH=src $PYTHON $SCRIPT -r "$resp" -q "$quest" -o "$outdir" $method_args --force-restart 2>&1 | tail -5; then
        if [ -f "$outdir/synthesis.yaml" ]; then
            echo "$(date '+%H:%M:%S') OK (retry): $outdir"
            DONE=$((DONE+1))
            return 0
        fi
    fi
    
    echo "$(date '+%H:%M:%S') FAILED: $outdir"
    FAIL=$((FAIL+1))
    return 0  # don't abort batch
}

COUNT=0
# Run all TODO items
for fixture in "${FIXTURES[@]}"; do
    for strategy in committee ttd; do
        for repeat in "${REPS[@]}"; do
            COUNT=$((COUNT+1))
            outdir="artefacts/stoch_r${repeat}_${fixture}_${strategy}"
            
            # Special case: antibiotic_resistance_q1 ttd r1 has stale checkpoints
            extra=""
            if [ "$fixture" = "antibiotic_resistance_q1" ] && [ "$strategy" = "ttd" ] && [ "$repeat" = "1" ]; then
                extra="--force-restart"
            fi
            
            echo "=== [$COUNT/30] ==="
            run_one "$fixture" "$strategy" "$repeat" "$extra"
        done
    done
done

echo ""
echo "$(date '+%H:%M:%S') BATCH COMPLETE — done=$DONE skip=$SKIP fail=$FAIL"
