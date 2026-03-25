#!/usr/bin/env python3
"""E2E test: TTDR pipeline at N=50 with graph-based draft (B1 fix).

Uses TTDConfig.trial_config(seed=42) which gives:
  n_initial_drafts=3, n_denoise_steps=2, seed=42, use_graph_draft=True
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# Load .env
env_path = Path(__file__).resolve().parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip()

# Set model if not already set
if "CONSENSUS_MODEL" not in os.environ:
    os.environ["CONSENSUS_MODEL"] = "google/gemini-2.5-flash"

from consensus import configure_logging
from consensus.config import EmbeddingConfig, LLMConfig, OutputConfig
from consensus.diffusion.runner import TTDConfig
from consensus.domain.models import PipelineResult
from consensus.llm.openrouter import OpenRouterClient
from consensus.summarise.pipeline import SynthesisPipeline, PipelineContext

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


async def main():
    fixture_dir = Path("tests/fixtures/experts/policy_governance_50exp_q1")
    output_dir = Path("artefacts/n50_ttdr_graph_draft_e2e")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    responses = load_prose_responses(fixture_dir / "all_responses.yaml")
    with open(fixture_dir / "question.yaml") as f:
        question = yaml.safe_load(f)

    logger.info("Loaded %d responses for question: %s", len(responses), question["question_id"])

    # Config
    config = LLMConfig.from_env()
    client = OpenRouterClient(config)

    # TTDConfig.trial_config(seed=42) — this is the key config
    ttd_config = TTDConfig.trial_config(seed=42)
    logger.info(
        "TTD config: n_initial_drafts=%d, n_denoise_steps=%d, seed=%s, use_graph_draft=%s",
        ttd_config.n_initial_drafts, ttd_config.n_denoise_steps,
        ttd_config.seed, ttd_config.use_graph_draft,
    )

    # Embedding config (optional)
    embedding_config = None
    try:
        embedding_config = EmbeddingConfig.from_env()
        if not embedding_config.jina_api_key:
            embedding_config = None
    except Exception:
        pass

    # Pipeline: diffusion method
    pipeline = SynthesisPipeline(
        llm_client=client,
        llm_config=config,
        output_config=OutputConfig(artefacts_dir=str(output_dir)),
        ttd_config=ttd_config,
        embedding_config=embedding_config,
        method="diffusion",
    )

    context = PipelineContext(
        study_id="n50_ttdr_e2e",
        round_id="1",
        question_id=question["question_id"],
        question_text=question["question"],
        code_version="feat/mobius-experiment",
        force_restart=True,
    )

    # Run
    t0 = time.time()
    stage_times = {}
    result = None
    error_info = None

    try:
        result = await pipeline.run_full(context, responses)
    except Exception as e:
        error_info = traceback.format_exc()
        logger.exception("Pipeline FAILED: %s", e)
        with open(output_dir / "error.txt", "w") as f:
            f.write(error_info)

    wall_time = time.time() - t0

    # Collect results
    output = {
        "wall_time_seconds": round(wall_time, 1),
        "model": config.model,
        "ttd_config": {
            "n_initial_drafts": ttd_config.n_initial_drafts,
            "n_denoise_steps": ttd_config.n_denoise_steps,
            "seed": ttd_config.seed,
            "use_graph_draft": ttd_config.use_graph_draft,
            "max_stage_seconds": ttd_config.max_stage_seconds,
            "max_llm_calls": ttd_config.max_llm_calls,
            "randomize_sampling": ttd_config.randomize_sampling,
            "incremental_resolve": ttd_config.incremental_resolve,
            "fitness_final_only": ttd_config.fitness_final_only,
        },
        "num_experts": len(responses),
        "error": error_info,
    }

    if result:
        synth = result.synthesis
        graph = result.graph
        cost = result.cost_summary
        vs = result.verification_summary
        ps = result.provenance_summary

        output.update({
            "graph": {
                "nodes": len(graph.nodes) if graph else 0,
                "edges": len(graph.edges) if graph else 0,
                "claim_nodes": sum(1 for n in graph.nodes if n.node_type == "claim") if graph else 0,
                "evidence_nodes": sum(1 for n in graph.nodes if n.node_type == "evidence_quote") if graph else 0,
            },
            "synthesis": {
                "num_claims": len(synth.claims),
                "agreement_levels": {},
                "num_agreements": len(synth.areas_of_agreement),
                "num_disagreements": len(synth.areas_of_disagreement),
                "num_uncertainties": len(synth.uncertainties),
                "num_minority_reports": len(synth.minority_reports),
                "narrative_length": len(synth.narrative) if synth.narrative else 0,
                "narrative_statements": len(synth.narrative_statements) if synth.narrative_statements else 0,
            },
            "cost_summary": cost,
            "verification_summary": {
                "total_quotes": vs.total_quotes if vs else 0,
                "verified": vs.verified_count if vs else 0,
                "near_match": vs.near_match_count if vs else 0,
                "failed": vs.failed_count if vs else 0,
                "absent": vs.absent_count if vs else 0,
            } if vs else None,
            "provenance_summary": {
                "total_statements": ps.total_statements if ps else 0,
                "cited_count": ps.cited_count if ps else 0,
                "uncited_count": ps.uncited_count if ps else 0,
                "invalid_citations": ps.invalid_citations if ps else [],
            } if ps else None,
        })

        # Agreement levels
        for claim in synth.claims:
            level = claim.agreement_level
            output["synthesis"]["agreement_levels"][level] = \
                output["synthesis"]["agreement_levels"].get(level, 0) + 1

        # Expert coverage
        all_expert_ids = {r.expert_id for r in responses}
        cited_ids = set()
        for claim in synth.claims:
            for src in claim.sources:
                cited_ids.add(src.source_id)
        coverage = len(cited_ids & all_expert_ids) / len(all_expert_ids)
        output["expert_coverage"] = round(coverage, 4)
        output["experts_cited"] = len(cited_ids & all_expert_ids)
        output["experts_missing"] = sorted(all_expert_ids - cited_ids)

        # Save artefacts
        try:
            from scripts.test_pipeline import save_yaml as save_yaml_full
            save_yaml_full(graph, output_dir / "graph.yaml")
            save_yaml_full(synth, output_dir / "synthesis.yaml")
        except Exception as e:
            logger.warning("Could not save YAML artefacts: %s", e)

        # Save narrative
        if synth.narrative:
            with open(output_dir / "narrative.md", "w") as f:
                f.write(synth.narrative)

    # Save results
    with open(output_dir / "results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 70)
    print("N=50 TTDR E2E RESULTS (graph-based draft)")
    print("=" * 70)
    print(json.dumps(output, indent=2, default=str))
    print("=" * 70)

    return 0 if result else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
