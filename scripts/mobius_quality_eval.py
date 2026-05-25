#!/usr/bin/env python3
"""Möbius quality evaluation: multi-dimensional LLM-judge scoring of committee syntheses.

Re-runs committee pipeline for each persona subset, saves synthesis text,
then judges each synthesis on 5 quality dimensions using Gemini Flash.
Computes per-dimension Möbius decomposition.

Usage:
    cd "$(git rev-parse --show-toplevel)"
    source .venv/bin/activate
    PYTHONPATH=src MOBIUS_EXCLUDE_EXPERT_RESPONSES=1 \
        python scripts/mobius_quality_eval.py \
        --topic autonomous_weapons_q1 \
        --output artefacts/mobius_quality_aw
"""
from __future__ import annotations

import asyncio
import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from consensus import configure_logging
from consensus.config import LLMConfig, OutputConfig
from consensus.llm.openrouter import OpenRouterClient
from consensus.llm.cost_tracker import CostTracker
from consensus.summarise.pipeline import SynthesisPipeline, PipelineContext
from consensus.summarise.committee.personas import get_persona_subset, ALL_PERSONAS
from consensus.summarise.committee.orchestrator import RoundOrchestrator
from consensus.summarise.committee.models import PersonaConfig
from consensus.summarise.prompts import PromptRenderer
from consensus.io.yaml_io import save_yaml

configure_logging()
logger = logging.getLogger(__name__)

AGENTS = "FCTSR"


@dataclass
class ProseResponse:
    expert_id: str
    question_id: str
    response: str


def load_prose_responses(path: Path) -> list[ProseResponse]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return [ProseResponse(expert_id=d["expert_id"], question_id=d["question_id"], response=d["response"]) for d in data]


def load_question(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def all_subsets(agents: str = AGENTS) -> list[str]:
    result = []
    n = len(agents)
    for mask in range(1, 2**n):
        subset = "".join(agents[i] for i in range(n) if mask & (1 << i))
        result.append(subset)
    return result


QUALITY_JUDGE_PROMPT = """You are an expert evaluator of research synthesis quality. You will be given:
1. A set of expert responses to a research question
2. A synthesis that attempts to integrate those expert responses

Score the synthesis on each of the following 5 dimensions (1-5 scale).

## Scoring Rubric

### Faithfulness (1-5)
Does every claim in the synthesis accurately represent what an expert actually said?
- 1: Major misquotations or fabricated claims
- 2: Several inaccuracies or over-generalisations
- 3: Mostly accurate with minor imprecisions
- 4: Accurate with only trivial issues
- 5: Every claim precisely reflects expert statements

### Completeness (1-5)
Does the synthesis cover all significant themes, arguments, and perspectives from the expert responses?
- 1: Covers less than half of major themes
- 2: Missing several significant perspectives
- 3: Covers most major themes, misses some
- 4: Covers nearly all themes, minor gaps only
- 5: Comprehensive coverage of all significant perspectives

### Tension (1-5)
Does the synthesis identify and articulate genuine disagreements between experts?
- 1: Smooths over all disagreements, presents false consensus
- 2: Acknowledges disagreement exists but doesn't detail it
- 3: Identifies some tensions but misses others
- 4: Surfaces most disagreements with specific attribution
- 5: Precisely articulates all inter-expert tensions with nuance

### Structural Coherence (1-5)
Does the synthesis have clear logical flow? Are claims well-organised and connected?
- 1: Disorganised list of claims with no logical structure
- 2: Some grouping but unclear progression
- 3: Reasonable structure with some awkward transitions
- 4: Clear logical flow with well-connected sections
- 5: Excellent structure with compelling narrative arc

### Evidential Rigour (1-5)
Are claims supported by specific evidence from expert responses? Are citations/attributions present?
- 1: No evidence cited, purely assertive
- 2: Vague references ("experts say") without specifics
- 3: Some specific evidence but inconsistent attribution
- 4: Most claims cite specific expert evidence
- 5: Every claim grounded in specific, attributed evidence

## Expert Responses

{expert_responses}

## Synthesis to Evaluate

{synthesis_text}

## Instructions

Evaluate the synthesis against the expert responses. Output ONLY a JSON object with this exact structure:
```json
{{
  "faithfulness": <1-5>,
  "completeness": <1-5>,
  "tension": <1-5>,
  "structural_coherence": <1-5>,
  "evidential_rigour": <1-5>,
  "brief_rationale": "<one sentence explaining the scores>"
}}
```
"""


def format_expert_responses(responses: list[ProseResponse]) -> str:
    parts = []
    for i, r in enumerate(responses, 1):
        parts.append(f"### Expert {i}\n{r.response}")
    return "\n\n".join(parts)


async def run_subset_pipeline(
    subset_keys: str,
    responses: list[ProseResponse],
    question_id: str,
    question_text: str,
    client: OpenRouterClient,
    prompts_dir: Path,
) -> list[str]:
    """Run committee pipeline, return list of claim texts."""
    personas = get_persona_subset(subset_keys)
    cost_tracker = CostTracker(model_name=client._config.model)

    committee_dir = prompts_dir / "committee"
    renderer_r1 = PromptRenderer(committee_dir / "round1_analyst.mustache", partials_dir=committee_dir)
    renderer_r2 = PromptRenderer(committee_dir / "round2_reviewer.mustache", partials_dir=committee_dir)
    renderer_agg = PromptRenderer(committee_dir / "aggregator.mustache", partials_dir=committee_dir)

    context = PipelineContext(
        study_id="mobius_quality_eval",
        round_id="1",
        question_id=question_id,
        question_text=question_text,
        code_version="quality_eval",
    )

    orchestrator = RoundOrchestrator(
        llm_client=client,
        prompt_renderer_r1=renderer_r1,
        prompt_renderer_r2=renderer_r2,
        prompt_renderer_agg=renderer_agg,
        personas=personas,
        max_claims_per_agent=12,
        cost_tracker=cost_tracker,
        checkpoint_manager=None,
    )

    exclude = os.environ.get("MOBIUS_EXCLUDE_EXPERT_RESPONSES", "0") == "1"
    synthesis, deliberation = await orchestrator.orchestrate(
        context, responses, exclude_expert_responses=exclude,
    )

    return [c.text for c in synthesis.claims]


async def judge_quality(
    synthesis_claims: list[str],
    responses: list[ProseResponse],
    client: OpenRouterClient,
) -> dict[str, Any]:
    """Call LLM judge to score synthesis on 5 quality dimensions."""
    synthesis_text = "\n".join(f"- {c}" for c in synthesis_claims)
    expert_text = format_expert_responses(responses)

    prompt = QUALITY_JUDGE_PROMPT.format(
        expert_responses=expert_text,
        synthesis_text=synthesis_text,
    )

    response = await client.a_generate(prompt)

    # Parse JSON from response
    text = response.content
    # Try to extract JSON
    json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if json_match:
        try:
            scores = json.loads(json_match.group())
            return {
                "faithfulness": int(scores.get("faithfulness", 3)),
                "completeness": int(scores.get("completeness", 3)),
                "tension": int(scores.get("tension", 3)),
                "structural_coherence": int(scores.get("structural_coherence", 3)),
                "evidential_rigour": int(scores.get("evidential_rigour", 3)),
                "rationale": scores.get("brief_rationale", ""),
            }
        except (json.JSONDecodeError, ValueError):
            pass

    logger.warning("Failed to parse judge response: %s", text[:200])
    return {"faithfulness": 3, "completeness": 3, "tension": 3,
            "structural_coherence": 3, "evidential_rigour": 3, "rationale": "PARSE_FAILED"}


def mobius_inverse(v: dict[frozenset, float], agents: list[str]) -> dict[frozenset, float]:
    mu = {}
    n = len(agents)
    for s_mask in range(2**n):
        S = frozenset(agents[i] for i in range(n) if s_mask & (1 << i))
        val = 0.0
        for t_mask in range(2**n):
            T = frozenset(agents[i] for i in range(n) if t_mask & (1 << i))
            if T.issubset(S):
                val += ((-1) ** (len(S) - len(T))) * v.get(T, 0.0)
        mu[S] = val
    return mu


def subset_label(s: frozenset) -> str:
    if not s:
        return "∅"
    order = "FCTSR"
    return "".join(sorted(s, key=lambda x: order.index(x)))


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-concurrent", type=int, default=3)
    parser.add_argument("--subsets", type=str, default=None)
    parser.add_argument("--skip-pipeline", action="store_true",
                        help="Skip pipeline re-run, load claims from saved files")
    args = parser.parse_args()

    fixtures_dir = Path("tests/fixtures/experts") / args.topic
    responses = load_prose_responses(fixtures_dir / "all_responses.yaml")
    question = load_question(fixtures_dir / "question.yaml")
    question_id = question["question_id"]
    question_text = question["question"]

    logger.info("Loaded %d expert responses for %s", len(responses), question_id)

    config = LLMConfig.from_env()
    client = OpenRouterClient(config)
    prompts_dir = Path("prompts")

    subsets = args.subsets.split(",") if args.subsets else all_subsets()
    args.output.mkdir(parents=True, exist_ok=True)

    # Phase 1: Generate syntheses
    all_claims = {}
    semaphore = asyncio.Semaphore(args.max_concurrent)

    async def generate_one(subset_keys: str):
        claims_file = args.output / f"claims_{subset_keys}.json"
        if args.skip_pipeline and claims_file.exists():
            with open(claims_file) as f:
                return subset_keys, json.load(f)

        async with semaphore:
            logger.info("Running pipeline for subset %s...", subset_keys)
            t0 = time.monotonic()
            try:
                claims = await run_subset_pipeline(
                    subset_keys, responses, question_id, question_text,
                    client, prompts_dir,
                )
            except Exception as e:
                logger.error("Subset %s pipeline failed: %s", subset_keys, e)
                claims = []
            elapsed = time.monotonic() - t0
            logger.info("Subset %s: %d claims in %.1fs", subset_keys, len(claims), elapsed)

            # Save claims
            with open(claims_file, "w") as f:
                json.dump(claims, f, indent=2)
            return subset_keys, claims

    tasks = [generate_one(s) for s in subsets]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for r in results:
        if isinstance(r, Exception):
            logger.error("Pipeline error: %s", r)
        else:
            subset_keys, claims = r
            all_claims[subset_keys] = claims

    # Phase 2: Judge each synthesis
    all_scores = {}

    async def judge_one(subset_keys: str, claims: list[str]):
        scores_file = args.output / f"scores_{subset_keys}.json"
        if scores_file.exists():
            with open(scores_file) as f:
                return subset_keys, json.load(f)

        async with semaphore:
            logger.info("Judging subset %s (%d claims)...", subset_keys, len(claims))
            scores = await judge_quality(claims, responses, client)
            with open(scores_file, "w") as f:
                json.dump(scores, f, indent=2)
            logger.info("Subset %s scores: F=%d C=%d T=%d S=%d R=%d",
                        subset_keys, scores["faithfulness"], scores["completeness"],
                        scores["tension"], scores["structural_coherence"],
                        scores["evidential_rigour"])
            return subset_keys, scores

    judge_tasks = [judge_one(s, c) for s, c in all_claims.items() if c]
    judge_results = await asyncio.gather(*judge_tasks, return_exceptions=True)
    for r in judge_results:
        if isinstance(r, Exception):
            logger.error("Judge error: %s", r)
        else:
            subset_keys, scores = r
            all_scores[subset_keys] = scores

    # Phase 3: Möbius decomposition per dimension
    dimensions = ["faithfulness", "completeness", "tension", "structural_coherence", "evidential_rigour"]
    dim_short = {"faithfulness": "F", "completeness": "C", "tension": "T",
                 "structural_coherence": "S", "evidential_rigour": "R"}
    agents_list = list(AGENTS)

    mobius_per_dim = {}
    v_per_dim = {}

    for dim in dimensions:
        v = {frozenset(): 0.0}
        for s, scores in all_scores.items():
            v[frozenset(s)] = float(scores[dim])
        v_per_dim[dim] = v
        mobius_per_dim[dim] = mobius_inverse(v, agents_list)

    # Aggregate (mean of 5 dimensions)
    v_agg = {frozenset(): 0.0}
    for s, scores in all_scores.items():
        v_agg[frozenset(s)] = float(np.mean([scores[d] for d in dimensions]))
    mu_agg = mobius_inverse(v_agg, agents_list)

    # Save full results
    output = {
        "topic": question_id,
        "num_subsets_scored": len(all_scores),
        "scores": all_scores,
        "mobius_per_dimension": {
            dim: {subset_label(s): round(v, 4) for s, v in sorted(mu.items(), key=lambda x: (len(x[0]), str(x[0])))}
            for dim, mu in mobius_per_dim.items()
        },
        "v_per_dimension": {
            dim: {subset_label(s): float(v_vals[frozenset(s)]) for s in all_scores}
            for dim, v_vals in v_per_dim.items()
        },
        "mobius_aggregate": {subset_label(s): round(v, 4) for s, v in sorted(mu_agg.items(), key=lambda x: (len(x[0]), str(x[0])))},
    }

    with open(args.output / "quality_results.json", "w") as f:
        json.dump(output, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"Quality Möbius — {question_id}")
    print(f"{'='*60}")

    # Singleton Möbius per dimension (the diagonal dominance test)
    print("\nSingleton μ (diagonal dominance test):")
    print(f"{'Agent':<8}", end="")
    for dim in dimensions:
        print(f" {dim_short[dim]:>6}", end="")
    print()
    for agent in agents_list:
        s = frozenset(agent)
        print(f"  {agent:<6}", end="")
        for dim in dimensions:
            mu_val = mobius_per_dim[dim].get(s, 0.0)
            print(f" {mu_val:>6.2f}", end="")
        print()

    print(f"\nAggregate Möbius by order:")
    for order in range(len(agents_list) + 1):
        order_mu = [mu_agg[s] for s in mu_agg if len(s) == order]
        if order_mu:
            print(f"  Order {order}: mean|μ|={np.mean(np.abs(order_mu)):.4f}")


if __name__ == "__main__":
    asyncio.run(main())
