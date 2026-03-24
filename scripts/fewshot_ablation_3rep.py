#!/usr/bin/env python3
"""Few-shot ablation: 3 reps per topic."""
import asyncio
import logging
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import yaml
from consensus import configure_logging
from consensus.config import LLMConfig, OutputConfig
from consensus.diffusion.runner import TTDConfig
from consensus.llm.openrouter import OpenRouterClient
from consensus.summarise.pipeline import SynthesisPipeline, PipelineContext

configure_logging()
logger = logging.getLogger(__name__)

TOPICS = ["autonomous_weapons_q1", "ai_education_q1", "deep_sea_mining_q1"]
FIXTURES = Path("tests/fixtures/experts")
OUTPUT_BASE = Path("artefacts/ablation_no_fewshot_3rep")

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

async def run_topic(topic, rep, client, config):
    fixture_dir = FIXTURES / topic
    responses = load_responses(fixture_dir / "all_responses.yaml")
    question = load_question(fixture_dir / "question.yaml")
    outdir = OUTPUT_BASE / topic / f"r{rep}"

    pipeline = SynthesisPipeline(
        llm_client=client,
        llm_config=config,
        output_config=OutputConfig(artefacts_dir=str(outdir)),
        ttd_config=TTDConfig(),
        embedding_config=None,
        method="committee",
        committee_n_runs=1,
        committee_merge=False,
        extract_graph=False,
        exclude_expert_responses=False,
    )

    context = PipelineContext(
        study_id=f"ablation_no_fewshot_3rep_r{rep}",
        round_id="1",
        question_id=question.question_id,
        question_text=question.question_text,
        code_version="fewshot_ablation_3rep",
        force_restart=True,
    )

    result = await pipeline.run_full(context, responses)
    return result.synthesis

async def main():
    config = LLMConfig.from_env()
    client = OpenRouterClient(config)

    # Monkey-patch
    from consensus.summarise.committee.orchestrator import RoundOrchestrator
    orig_orch_init = RoundOrchestrator.__init__

    def patched_orch_init(self, *args, **kwargs):
        orig_orch_init(self, *args, **kwargs)
        from consensus.summarise.prompts import PromptRenderer
        committee_dir = Path("prompts/committee")
        self._renderer_agg = PromptRenderer(
            committee_dir / "aggregator_no_fewshot.mustache",
            partials_dir=committee_dir,
        )
        logger.info("ABLATION: Swapped aggregator template to no-fewshot version")

    RoundOrchestrator.__init__ = patched_orch_init

    all_results = {}
    for topic in TOPICS:
        all_results[topic] = []
        for rep in range(1, 4):
            print(f"\n{'='*60}")
            print(f"TOPIC: {topic} | REP: {rep}")
            print(f"{'='*60}")
            try:
                synth = await run_topic(topic, rep, client, config)
                n_claims, n_mr, avg_ca = count_synthesis_stats(synth)
                all_results[topic].append({
                    "rep": rep, "claims": n_claims, 
                    "minority_reports": n_mr, "avg_counterargs": round(avg_ca, 1)
                })
                print(f"  Claims: {n_claims}, MR: {n_mr}, Avg CA: {avg_ca:.1f}")
            except Exception as e:
                logger.exception(f"Failed {topic} r{rep}: {e}")
                all_results[topic].append({"rep": rep, "error": str(e)})

    # Save
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_BASE / "summary.yaml", "w") as f:
        yaml.dump(all_results, f, default_flow_style=False)

    # Print summary
    print(f"\n{'='*60}")
    print("3-REP ABLATION SUMMARY")
    print(f"{'='*60}")
    for topic in TOPICS:
        runs = all_results[topic]
        claims = [r["claims"] for r in runs if "claims" in r]
        if claims:
            import statistics
            mean = statistics.mean(claims)
            sd = statistics.stdev(claims) if len(claims) > 1 else 0
            print(f"\n{topic}: claims={claims}, mean={mean:.1f}, sd={sd:.1f}")

if __name__ == "__main__":
    asyncio.run(main())
