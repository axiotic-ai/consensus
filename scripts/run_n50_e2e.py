#!/usr/bin/env python3
"""E2E test for N=50 expert fixture with committee_graph strategy.

Runs: committee strategy with two_pass=True, extract_graph=True, max_claims_per_agent=25.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from consensus import configure_logging
from consensus.config import EmbeddingConfig, LLMConfig, OutputConfig, SamplingConfig
from consensus.domain.models import PipelineResult, VerificationSummary
from consensus.llm.openrouter import OpenRouterClient
from consensus.llm.cost_tracker import CostTracker
from consensus.summarise.strategies import CommitteeStrategy
from consensus.summarise.pipeline import PipelineContext

configure_logging()
logger = logging.getLogger(__name__)


@dataclass
class ProseResponse:
    expert_id: str
    question_id: str
    response: str


def load_prose_responses(path: Path) -> list[ProseResponse]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return [
        ProseResponse(
            expert_id=item["expert_id"],
            question_id=item["question_id"],
            response=item["response"],
        )
        for item in data
    ]


def load_question(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def check_expert_coverage(synthesis, responses) -> float:
    """Check what fraction of experts are cited in synthesis claims."""
    all_expert_ids = {r.expert_id for r in responses}
    cited_ids = set()
    for claim in synthesis.claims:
        for src in claim.sources:
            cited_ids.add(src.source_id)
    return len(cited_ids & all_expert_ids) / len(all_expert_ids) if all_expert_ids else 0.0


async def main():
    fixture_dir = Path("tests/fixtures/experts/policy_governance_50exp_q1")
    output_dir = Path("artefacts/n50_e2e_test")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    responses = load_prose_responses(fixture_dir / "all_responses.yaml")
    question = load_question(fixture_dir / "question.yaml")
    
    logger.info("Loaded %d responses for question: %s", len(responses), question["question_id"])

    # Init LLM
    config = LLMConfig.from_env()
    client = OpenRouterClient(config)
    cost_tracker = CostTracker(model_name=config.model)

    # Create CommitteeStrategy directly (bypassing pipeline to set two_pass + max_claims)
    strategy = CommitteeStrategy(
        llm_client=client,
        prompts_dir=Path("prompts/diffusion/v1"),
        artefacts_dir=output_dir,
        num_agents=5,
        max_claims_per_agent=25,
        cost_tracker=cost_tracker,
        n_runs=1,
        merge_best=False,
        extract_graph=True,
        two_pass=True,
    )

    context = PipelineContext(
        study_id="n50_e2e",
        round_id="1",
        question_id=question["question_id"],
        question_text=question["question"],
        code_version="n50_e2e_test",
    )

    # Run
    t0 = time.time()
    try:
        result: PipelineResult = await strategy.run(context, responses)
    except Exception as e:
        logger.exception("Pipeline FAILED: %s", e)
        # Save error details
        with open(output_dir / "error.txt", "w") as f:
            import traceback
            f.write(traceback.format_exc())
        return 1
    wall_time = time.time() - t0

    # Save outputs
    from scripts.test_pipeline import save_yaml as save_yaml_full, _dataclass_to_dict
    save_yaml_full(result.graph, output_dir / "graph.yaml")
    save_yaml_full(result.synthesis, output_dir / "synthesis.yaml")

    # Validation checks
    synth = result.synthesis
    graph = result.graph
    vs = result.verification_summary

    coverage = check_expert_coverage(synth, responses)
    num_claims = len(synth.claims)
    num_minority = len(synth.minority_reports)

    # Check finish_reason truncation from cost tracker
    cost_data = cost_tracker.summary() if hasattr(cost_tracker, 'summary') else {}

    validation = {
        "pipeline_completed": True,
        "wall_time_seconds": round(wall_time, 1),
        "num_experts": len(responses),
        "num_claims": num_claims,
        "claims_gte_10": num_claims >= 10,
        "coverage": round(coverage, 4),
        "coverage_eq_1": coverage == 1.0,
        "num_minority_reports": num_minority,
        "has_minority_reports": num_minority > 0,
        "graph_nodes": len(graph.nodes) if graph else 0,
        "graph_edges": len(graph.edges) if graph else 0,
        "verification_summary": {
            "total_quotes": vs.total_quotes if vs else 0,
            "verified_count": vs.verified_count if vs else 0,
            "near_match_count": vs.near_match_count if vs else 0,
            "failed_count": vs.failed_count if vs else 0,
            "absent_count": vs.absent_count if vs else 0,
            "verification_rate": round(vs.verification_rate, 4) if vs else 0,
            "failed_count_eq_0": (vs.failed_count == 0) if vs else False,
        } if vs else "NO_VERIFICATION_SUMMARY",
        "agreement_levels": {},
        "cost_summary": cost_data,
        "model": config.model,
    }

    # Agreement level consistency
    for claim in synth.claims:
        level = claim.agreement_level
        validation["agreement_levels"][level] = validation["agreement_levels"].get(level, 0) + 1

    # Save validation
    with open(output_dir / "validation.json", "w") as f:
        json.dump(validation, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 60)
    print("N=50 E2E VALIDATION RESULTS")
    print("=" * 60)
    for k, v in validation.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"    {kk}: {vv}")
        else:
            print(f"  {k}: {v}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
