#!/usr/bin/env python3
"""Few-shot ablation: run committee pipeline with no-fewshot aggregator template.

Monkey-patches the template path so the pipeline uses aggregator_no_fewshot.mustache.
Runs 3 topics × 1 rep, saves results for comparison with baseline.
"""
import asyncio
import logging
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import yaml
from consensus import configure_logging
from consensus.config import EmbeddingConfig, LLMConfig, OutputConfig
from consensus.diffusion.runner import TTDConfig
from consensus.llm.openrouter import OpenRouterClient
from consensus.summarise.pipeline import SynthesisPipeline, PipelineContext

configure_logging()
logger = logging.getLogger(__name__)

TOPICS = ["autonomous_weapons_q1", "ai_education_q1", "deep_sea_mining_q1"]
FIXTURES = Path("tests/fixtures/experts")
OUTPUT_BASE = Path("artefacts/ablation_no_fewshot")


from dataclasses import dataclass

@dataclass
class ProseResponse:
    expert_id: str
    question_id: str
    response: str

@dataclass
class QuestionContext:
    question_id: str
    question_text: str

def load_responses(path: Path):
    with open(path) as f:
        data = yaml.safe_load(f)
    return [ProseResponse(expert_id=d["expert_id"], question_id=d["question_id"], response=d["response"]) for d in data]

def load_question(path: Path):
    with open(path) as f:
        data = yaml.safe_load(f)
    return QuestionContext(question_id=data["question_id"], question_text=data["question"])


def count_synthesis_stats(synth):
    n_claims = len(synth.claims)
    n_mr = len(synth.minority_reports)
    ca_counts = [len(c.counterarguments) for c in synth.claims]
    avg_ca = sum(ca_counts) / len(ca_counts) if ca_counts else 0
    return n_claims, n_mr, avg_ca


async def run_topic(topic: str, client, config):
    fixture_dir = FIXTURES / topic
    responses = load_responses(fixture_dir / "all_responses.yaml")
    question = load_question(fixture_dir / "question.yaml")
    outdir = OUTPUT_BASE / topic

    pipeline = SynthesisPipeline(
        llm_client=client,
        llm_config=config,
        output_config=OutputConfig(artefacts_dir=str(outdir)),
        ttd_config=TTDConfig(),
        embedding_config=None,
        method="committee",
        committee_n_runs=1,  # single run, not best-of-N
        committee_merge=False,
        extract_graph=False,
        exclude_expert_responses=False,
    )

    context = PipelineContext(
        study_id="ablation_no_fewshot",
        round_id="1",
        question_id=question.question_id,
        question_text=question.question_text,
        code_version="fewshot_ablation",
        force_restart=True,
    )

    result = await pipeline.run_full(context, responses)
    return result.synthesis


async def main():
    config = LLMConfig.from_env()
    client = OpenRouterClient(config)

    # Monkey-patch: swap aggregator template in RoundOrchestrator
    from consensus.summarise.committee.orchestrator import RoundOrchestrator
    orig_orch_init = RoundOrchestrator.__init__

    def patched_orch_init(self, *args, **kwargs):
        orig_orch_init(self, *args, **kwargs)
        # Replace the aggregator renderer with no-fewshot version
        from consensus.summarise.prompts import PromptRenderer
        committee_dir = Path("prompts/committee")
        self._renderer_agg = PromptRenderer(
            committee_dir / "aggregator_no_fewshot.mustache",
            partials_dir=committee_dir,
        )
        logger.info("ABLATION: Swapped aggregator template to no-fewshot version")

    RoundOrchestrator.__init__ = patched_orch_init

    results = {}
    for topic in TOPICS:
        print(f"\n{'='*60}")
        print(f"TOPIC: {topic}")
        print(f"{'='*60}")
        try:
            synth = await run_topic(topic, client, config)
            n_claims, n_mr, avg_ca = count_synthesis_stats(synth)
            results[topic] = {"claims": n_claims, "minority_reports": n_mr, "avg_counterargs": round(avg_ca, 1)}
            print(f"  Claims: {n_claims}, Minority Reports: {n_mr}, Avg Counterargs: {avg_ca:.1f}")

            # Save synthesis
            outdir = OUTPUT_BASE / topic
            outdir.mkdir(parents=True, exist_ok=True)
            # Save synthesis as yaml
            sys.path.insert(0, str(Path(__file__).parent))
            from test_pipeline import save_yaml
            save_yaml(synth, outdir / "synthesis.yaml")
        except Exception as e:
            logger.exception(f"Failed for {topic}: {e}")
            results[topic] = {"error": str(e)}

    # Print summary
    print(f"\n{'='*60}")
    print("ABLATION RESULTS: No Few-Shot Example")
    print(f"{'='*60}")

    # Baseline from stochasticity runs
    baselines = {
        "autonomous_weapons_q1": {"claims": [6, 6, 5], "topic": "autonomous_weapons"},
        "ai_education_q1": {"claims": [6, 6, 6], "topic": "ai_education"},
        "deep_sea_mining_q1": {"claims": [5, 5, 7], "topic": "deep_sea_mining"},
    }

    for topic in TOPICS:
        bl = baselines[topic]
        bl_avg = sum(bl["claims"]) / len(bl["claims"])
        r = results.get(topic, {})
        if "error" in r:
            print(f"\n{topic}: ERROR - {r['error']}")
        else:
            print(f"\n{topic}:")
            print(f"  Baseline claims (3 runs): {bl['claims']} (avg {bl_avg:.1f})")
            print(f"  No-fewshot claims: {r['claims']}")
            print(f"  Minority reports: {r['minority_reports']}")
            print(f"  Avg counterargs/claim: {r['avg_counterargs']}")

    # Save summary
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_BASE / "summary.yaml", "w") as f:
        yaml.dump({"baselines": baselines, "ablation": results}, f, default_flow_style=False)


if __name__ == "__main__":
    asyncio.run(main())
