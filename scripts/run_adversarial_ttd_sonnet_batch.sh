#!/bin/bash
set -euo pipefail

cd /Users/samj/axiotic/consensus
export CONSENSUS_MODEL="anthropic/claude-sonnet-4"

FIXTURES=(
  nuclear_fusion
  gain_of_function
  autonomous_weapons
  geoengineering
  universal_basic_income
  neurotechnology_regulation
  pandemic_preparedness
  biodiversity_loss
)

RESULTS_FILE="/Users/samj/axiotic/consensus/artefacts/sonnet_batch3_results.log"
> "$RESULTS_FILE"

for fixture in "${FIXTURES[@]}"; do
  echo "=== Starting $fixture at $(date) ===" | tee -a "$RESULTS_FILE"
  START=$(date +%s)
  
  OUTPUT_DIR="artefacts/adversarial_${fixture}_ttd"
  FINAL_DIR="artefacts/adversarial_${fixture}_ttd_sonnet"
  
  # Skip if already done
  if [ -d "$FINAL_DIR" ] && [ -f "$FINAL_DIR/synthesis.yaml" ]; then
    echo "SKIP $fixture - already exists" | tee -a "$RESULTS_FILE"
    continue
  fi
  
  # Clean previous non-sonnet output if exists
  rm -rf "$OUTPUT_DIR"
  
  if .venv/bin/python3 scripts/test_pipeline.py \
    --responses "tests/fixtures/experts/${fixture}_adversarial_q1/all_responses.yaml" \
    --question "tests/fixtures/experts/${fixture}_adversarial_q1/question.yaml" \
    --output "$OUTPUT_DIR" \
    --method diffusion 2>&1 | tee -a "$RESULTS_FILE"; then
    
    END=$(date +%s)
    ELAPSED=$((END - START))
    echo "SUCCESS $fixture in ${ELAPSED}s" | tee -a "$RESULTS_FILE"
    
    # Rename to sonnet
    mv "$OUTPUT_DIR" "$FINAL_DIR"
  else
    END=$(date +%s)
    ELAPSED=$((END - START))
    echo "FAILED $fixture in ${ELAPSED}s" | tee -a "$RESULTS_FILE"
  fi
  
  echo "" | tee -a "$RESULTS_FILE"
done

echo "=== Batch complete at $(date) ===" | tee -a "$RESULTS_FILE"
