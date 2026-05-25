#!/bin/bash
set -e
cd "$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH=src
export CONSENSUS_MODEL=google/gemini-3-flash-preview

run_one() {
    local rep=$1 fixture=$2 strategy=$3 method_args=$4
    local outdir="artefacts/stoch_r${rep}_${fixture}_${strategy}"
    
    if [ -f "${outdir}/synthesis.yaml" ]; then
        echo "SKIP: ${outdir} already has synthesis.yaml"
        return 0
    fi
    
    echo "=== Running: r${rep} ${fixture} ${strategy} === $(date)"
    rm -rf "${outdir}"
    
    if .venv/bin/python3 scripts/test_pipeline.py \
        --responses "tests/fixtures/experts/${fixture}/all_responses.yaml" \
        --question "tests/fixtures/experts/${fixture}/question.yaml" \
        --output "${outdir}" \
        ${method_args} 2>&1; then
        if [ -f "${outdir}/synthesis.yaml" ]; then
            echo "OK: ${outdir}/synthesis.yaml created"
        else
            echo "WARN: run completed but no synthesis.yaml in ${outdir}"
        fi
    else
        echo "FAIL: retrying in 60s..."
        sleep 60
        rm -rf "${outdir}"
        .venv/bin/python3 scripts/test_pipeline.py \
            --responses "tests/fixtures/experts/${fixture}/all_responses.yaml" \
            --question "tests/fixtures/experts/${fixture}/question.yaml" \
            --output "${outdir}" \
            ${method_args} 2>&1
    fi
}

run_one 1 antibiotic_resistance_q1 ttd "--method diffusion"
run_one 2 ai_education_q1 committee "--method committee --no-graph"
run_one 2 ai_education_q1 ttd "--method diffusion"
run_one 2 antibiotic_resistance_q1 committee "--method committee --no-graph"
run_one 2 antibiotic_resistance_q1 ttd "--method diffusion"
run_one 3 ai_education_q1 committee "--method committee --no-graph"
run_one 3 ai_education_q1 ttd "--method diffusion"
run_one 3 antibiotic_resistance_q1 committee "--method committee --no-graph"
run_one 3 antibiotic_resistance_q1 ttd "--method diffusion"
run_one 3 autonomous_weapons_q1 committee "--method committee --no-graph"
run_one 3 autonomous_weapons_q1 ttd "--method diffusion"

echo "=== ALL DONE ==="
