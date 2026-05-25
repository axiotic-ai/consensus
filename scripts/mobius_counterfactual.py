#!/usr/bin/env python3
"""Möbius counterfactual: synthesis quality as a function of committee composition.

For each non-empty subset of {F,C,T,S,R}, runs the committee pipeline and
measures synthesis quality via reconstruction score (embedding similarity
between synthesis claims and expert input). Then Möbius-decomposes on quality.

Usage:
    PYTHONPATH=src python scripts/mobius_counterfactual.py \
        --topic autonomous_weapons_q1 \
        --output artefacts/mobius_counterfactual_aw
"""
from __future__ import annotations

import asyncio
import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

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
from consensus.io.checkpoints import CheckpointManager

configure_logging()
logger = logging.getLogger(__name__)

AGENTS = "FCTSR"
JINA_API_KEY = os.environ.get("JINA_API_KEY")
if not JINA_API_KEY:
    sys.exit("JINA_API_KEY is not set. Export your Jina API key before running this script.")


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
    """All non-empty subsets of agent keys, as strings."""
    result = []
    n = len(agents)
    for mask in range(1, 2**n):
        subset = "".join(agents[i] for i in range(n) if mask & (1 << i))
        result.append(subset)
    return result


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed via Jina v3."""
    import httpx
    if not texts:
        return np.zeros((0, 1024))
    # Batch in chunks of 128
    all_embs = []
    for i in range(0, len(texts), 128):
        batch = texts[i:i+128]
        resp = httpx.post(
            "https://api.jina.ai/v1/embeddings",
            headers={"Authorization": f"Bearer {JINA_API_KEY}", "Content-Type": "application/json"},
            json={"model": "jina-embeddings-v3", "input": batch, "task": "text-matching"},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        embs = np.array([d["embedding"] for d in sorted(data, key=lambda x: x["index"])])
        all_embs.append(embs)
    return np.vstack(all_embs)


def reconstruction_score(expert_embs: np.ndarray, synthesis_embs: np.ndarray) -> float:
    """Mean max-cosine-similarity from expert sentences to synthesis claims.
    
    For each expert embedding, find the most similar synthesis claim.
    Average across all expert embeddings. This measures how well the
    synthesis 'covers' the expert input.
    """
    if len(synthesis_embs) == 0:
        return 0.0
    # Normalise
    e_norm = expert_embs / (np.linalg.norm(expert_embs, axis=1, keepdims=True) + 1e-10)
    s_norm = synthesis_embs / (np.linalg.norm(synthesis_embs, axis=1, keepdims=True) + 1e-10)
    # sim[i,j] = cosine(expert_i, synthesis_j)
    sim = e_norm @ s_norm.T
    # For each expert sentence, max similarity to any synthesis claim
    max_sim = sim.max(axis=1)
    return float(np.mean(max_sim))


def reverse_reconstruction_score(expert_embs: np.ndarray, synthesis_embs: np.ndarray) -> float:
    """Mean max-cosine-similarity from synthesis claims back to experts.
    
    Measures precision: is everything in the synthesis grounded in experts?
    """
    if len(synthesis_embs) == 0 or len(expert_embs) == 0:
        return 0.0
    e_norm = expert_embs / (np.linalg.norm(expert_embs, axis=1, keepdims=True) + 1e-10)
    s_norm = synthesis_embs / (np.linalg.norm(synthesis_embs, axis=1, keepdims=True) + 1e-10)
    sim = s_norm @ e_norm.T
    max_sim = sim.max(axis=1)
    return float(np.mean(max_sim))


def mobius_inverse(v: dict[frozenset, float], agents: list[str]) -> dict[frozenset, float]:
    """Möbius inverse: μ(S) = Σ_{T⊆S} (-1)^{|S|-|T|} v(T)."""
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
    return "{" + ",".join(sorted(s, key=lambda x: order.index(x))) + "}"


async def run_subset(
    subset_keys: str,
    responses: list[ProseResponse],
    question_id: str,
    question_text: str,
    output_dir: Path,
    client: OpenRouterClient,
    prompts_dir: Path,
) -> dict[str, Any]:
    """Run committee pipeline for a single persona subset."""
    subset_dir = output_dir / f"subset_{subset_keys}"
    subset_dir.mkdir(parents=True, exist_ok=True)

    personas = get_persona_subset(subset_keys)
    
    cost_tracker = CostTracker(model_name=client._config.model)
    
    # Find committee template dir
    committee_dir = prompts_dir / "committee"
    renderer_r1 = PromptRenderer(committee_dir / "round1_analyst.mustache", partials_dir=committee_dir)
    renderer_r2 = PromptRenderer(committee_dir / "round2_reviewer.mustache", partials_dir=committee_dir)
    renderer_agg = PromptRenderer(committee_dir / "aggregator.mustache", partials_dir=committee_dir)

    from consensus.summarise.pipeline import PipelineContext
    context = PipelineContext(
        study_id="mobius_counterfactual",
        round_id="1",
        question_id=question_id,
        question_text=question_text,
        code_version="counterfactual_experiment",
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

    t0 = time.monotonic()
    exclude = os.environ.get("MOBIUS_EXCLUDE_EXPERT_RESPONSES", "0") == "1"
    synthesis, deliberation = await orchestrator.orchestrate(
        context, responses, exclude_expert_responses=exclude,
    )
    elapsed = time.monotonic() - t0

    # Save synthesis
    try:
        save_yaml(synthesis, subset_dir / "synthesis.yaml")
    except Exception as e:
        logger.warning("Could not save synthesis.yaml for %s: %s", subset_keys, e)

    # Extract claim texts
    claim_texts = [c.text for c in synthesis.claims]
    
    # Save metadata
    meta = {
        "subset": subset_keys,
        "personas": [p.name for p in personas],
        "num_claims": len(claim_texts),
        "elapsed_s": round(elapsed, 1),
        "cost": cost_tracker.estimated_cost_usd(),
    }
    with open(subset_dir / "metadata.yaml", "w") as f:
        yaml.dump(meta, f)

    logger.info("Subset %s: %d claims, %.1fs, $%.4f", subset_keys, len(claim_texts), elapsed, cost_tracker.estimated_cost_usd())

    return {
        "subset": subset_keys,
        "claim_texts": claim_texts,
        "num_claims": len(claim_texts),
        "elapsed_s": round(elapsed, 1),
        "cost": cost_tracker.estimated_cost_usd(),
    }


def extract_expert_sentences(responses: list[ProseResponse]) -> list[str]:
    """Split expert responses into sentences for embedding."""
    import re
    sentences = []
    for r in responses:
        # Split on sentence boundaries
        sents = re.split(r'(?<=[.!?])\s+', r.response)
        sentences.extend(s.strip() for s in sents if len(s.strip()) > 20)
    return sentences


async def main():
    parser = argparse.ArgumentParser(description="Möbius counterfactual experiment")
    parser.add_argument("--topic", required=True, help="Topic directory name under tests/fixtures/experts/")
    parser.add_argument("--output", required=True, type=Path, help="Output directory")
    parser.add_argument("--subsets", type=str, default=None, help="Comma-separated subset keys to run (default: all 31)")
    parser.add_argument("--max-concurrent", type=int, default=3, help="Max concurrent subset runs")
    args = parser.parse_args()

    # Load data
    fixtures_dir = Path("tests/fixtures/experts") / args.topic
    responses = load_prose_responses(fixtures_dir / "all_responses.yaml")
    question = load_question(fixtures_dir / "question.yaml")
    
    question_id = question["question_id"]
    question_text = question["question"]
    
    logger.info("Loaded %d expert responses for %s", len(responses), question_id)

    # Init LLM client
    config = LLMConfig.from_env()
    client = OpenRouterClient(config)
    
    # Find prompts dir
    prompts_dir = Path("prompts")

    # Determine subsets to run
    if args.subsets:
        subsets = args.subsets.split(",")
    else:
        subsets = all_subsets()
    
    logger.info("Running %d subsets", len(subsets))
    args.output.mkdir(parents=True, exist_ok=True)

    # Run subsets with concurrency limit
    semaphore = asyncio.Semaphore(args.max_concurrent)
    results = {}

    async def run_with_limit(subset_keys: str):
        async with semaphore:
            return await run_subset(
                subset_keys, responses, question_id, question_text,
                args.output, client, prompts_dir,
            )

    tasks = [run_with_limit(s) for s in subsets]
    completed = await asyncio.gather(*tasks, return_exceptions=True)
    
    for subset_keys, result in zip(subsets, completed):
        if isinstance(result, Exception):
            logger.error("Subset %s failed: %s", subset_keys, result)
            results[subset_keys] = {"subset": subset_keys, "error": str(result), "claim_texts": []}
        else:
            results[subset_keys] = result

    # --- Compute reconstruction scores ---
    logger.info("Embedding expert sentences...")
    expert_sentences = extract_expert_sentences(responses)
    logger.info("Expert sentences: %d", len(expert_sentences))
    expert_embs = embed_texts(expert_sentences)

    # Embed all synthesis claims
    all_claim_texts = []
    claim_offsets = {}
    offset = 0
    for s in subsets:
        r = results.get(s, {})
        texts = r.get("claim_texts", [])
        claim_offsets[s] = (offset, offset + len(texts))
        all_claim_texts.extend(texts)
        offset += len(texts)
    
    logger.info("Embedding %d synthesis claims...", len(all_claim_texts))
    if all_claim_texts:
        all_claim_embs = embed_texts(all_claim_texts)
    else:
        all_claim_embs = np.zeros((0, 1024))

    # Compute v(S) = reconstruction score for each subset
    v_recon = {frozenset(): 0.0}
    v_reverse = {frozenset(): 0.0}
    v_f1 = {frozenset(): 0.0}
    
    for s in subsets:
        start, end = claim_offsets[s]
        s_embs = all_claim_embs[start:end]
        fs = frozenset(s)
        
        recon = reconstruction_score(expert_embs, s_embs)
        rev = reverse_reconstruction_score(expert_embs, s_embs)
        f1 = 2 * recon * rev / (recon + rev) if (recon + rev) > 0 else 0.0
        
        v_recon[fs] = recon
        v_reverse[fs] = rev
        v_f1[fs] = f1
        
        results[s]["reconstruction"] = round(recon, 6)
        results[s]["reverse_reconstruction"] = round(rev, 6)
        results[s]["f1"] = round(f1, 6)

    # --- Möbius decomposition ---
    agents_list = list(AGENTS)
    mu_recon = mobius_inverse(v_recon, agents_list)
    mu_f1 = mobius_inverse(v_f1, agents_list)

    # --- Save results ---
    output_data = {
        "topic": question_id,
        "num_experts": len(responses),
        "num_expert_sentences": len(expert_sentences),
        "subsets": {s: {k: v for k, v in r.items() if k != "claim_texts"} for s, r in results.items()},
        "v_reconstruction": {subset_label(s): round(v, 6) for s, v in sorted(v_recon.items(), key=lambda x: (len(x[0]), str(x[0])))},
        "v_f1": {subset_label(s): round(v, 6) for s, v in sorted(v_f1.items(), key=lambda x: (len(x[0]), str(x[0])))},
        "mu_reconstruction": {subset_label(s): round(v, 6) for s, v in sorted(mu_recon.items(), key=lambda x: (len(x[0]), str(x[0])))},
        "mu_f1": {subset_label(s): round(v, 6) for s, v in sorted(mu_f1.items(), key=lambda x: (len(x[0]), str(x[0])))},
    }

    # Summary by order
    summary_by_order = {}
    for order in range(len(agents_list) + 1):
        order_mu = [mu_recon[s] for s in mu_recon if len(s) == order]
        if order_mu:
            summary_by_order[f"order_{order}"] = {
                "count": len(order_mu),
                "mean_abs": round(float(np.mean(np.abs(order_mu))), 6),
                "max_abs": round(float(max(np.abs(order_mu))), 6),
                "mean": round(float(np.mean(order_mu)), 6),
            }
    output_data["summary_by_order"] = summary_by_order

    with open(args.output / "mobius_results.json", "w") as f:
        json.dump(output_data, f, indent=2)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Möbius Counterfactual — {question_id}")
    print(f"{'='*60}")
    print(f"\nReconstruction score by order:")
    for order in range(len(agents_list) + 1):
        if f"order_{order}" in summary_by_order:
            s = summary_by_order[f"order_{order}"]
            print(f"  Order {order}: mean|μ|={s['mean_abs']:.6f}, max|μ|={s['max_abs']:.6f}, mean μ={s['mean']:.6f}")
    
    print(f"\nKey subset scores:")
    for s in sorted(v_recon.keys(), key=lambda x: (len(x), str(x))):
        if len(s) in (0, 1, 2, 3, 5):
            print(f"  v({subset_label(s)}) = {v_recon[s]:.4f}  (recon)  μ={mu_recon[s]:.6f}")

    print(f"\nTotal cost: ${sum(r.get('cost', 0) for r in results.values()):.4f}")


if __name__ == "__main__":
    asyncio.run(main())
