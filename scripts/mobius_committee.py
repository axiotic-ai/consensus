#!/usr/bin/env python3
"""Möbius interaction decomposition on K=5 committee agents."""

import os
import sys
import yaml
import json
import numpy as np
import httpx
from pathlib import Path
from itertools import combinations
from collections import defaultdict

JINA_API_KEY = os.environ.get("JINA_API_KEY")
if not JINA_API_KEY:
    sys.exit("JINA_API_KEY is not set. Export your Jina API key before running this script.")
PERSONAS = ["faithfulness", "completeness", "tension", "structure", "rigour"]
SHORT = {"faithfulness": "F", "completeness": "C", "tension": "T", "structure": "S", "rigour": "R"}
K = 5

RUNS = [
    "artefacts/mobius_committee_aw",
    "artefacts/mobius_committee_ai_education",
    "artefacts/mobius_committee_deep_sea_mining",
    "artefacts/mobius_committee_geoengineering",
    "artefacts/mobius_committee_gain_of_function",
]


def load_r1_claims(run_dir: str) -> dict[str, list[str]]:
    """Load R1 claim texts per persona."""
    claims = {}
    for persona in PERSONAS:
        path = Path(run_dir) / "committee_personas" / f"r1_{persona}.yaml"
        with open(path) as f:
            data = yaml.safe_load(f)
        claims[persona] = [c["text"] for c in data["claims"]]
    return claims


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed via Jina v3."""
    if not texts:
        return np.zeros((0, 1024))
    resp = httpx.post(
        "https://api.jina.ai/v1/embeddings",
        headers={"Authorization": f"Bearer {JINA_API_KEY}", "Content-Type": "application/json"},
        json={"model": "jina-embeddings-v3", "input": texts, "task": "text-matching"},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()["data"]
    return np.array([d["embedding"] for d in sorted(data, key=lambda x: x["index"])])


def semantic_volume(embeddings: np.ndarray) -> float:
    """Log-determinant of Gram matrix as semantic volume measure."""
    if len(embeddings) == 0:
        return 0.0
    if len(embeddings) == 1:
        return 0.0  # single point has no volume
    # Gram matrix
    G = embeddings @ embeddings.T
    # Regularise slightly for numerical stability
    G += np.eye(len(G)) * 1e-6
    sign, logdet = np.linalg.slogdet(G)
    if sign <= 0:
        return 0.0
    return logdet


def mean_pairwise_distance(embeddings: np.ndarray) -> float:
    """Mean pairwise cosine distance."""
    if len(embeddings) < 2:
        return 0.0
    # Normalise
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = embeddings / (norms + 1e-10)
    sim = normed @ normed.T
    n = len(sim)
    # Extract upper triangle
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    distances = 1.0 - sim[mask]
    return float(np.mean(distances))


def mobius_inverse(v: dict[frozenset, float], agents: list[str]) -> dict[frozenset, float]:
    """Compute Möbius inverse: μ(S) = Σ_{T⊆S} (-1)^{|S|-|T|} v(T)."""
    mu = {}
    all_subsets = []
    n = len(agents)
    for mask in range(2**n):
        subset = frozenset(agents[i] for i in range(n) if mask & (1 << i))
        all_subsets.append(subset)

    for S in all_subsets:
        val = 0.0
        for T_mask in range(2**n):
            T = frozenset(agents[i] for i in range(n) if T_mask & (1 << i))
            if T.issubset(S):
                sign = (-1) ** (len(S) - len(T))
                val += sign * v.get(T, 0.0)
        mu[S] = val
    return mu


def subset_label(s: frozenset) -> str:
    if not s:
        return "∅"
    return "{" + ",".join(sorted(SHORT[p] for p in s)) + "}"


def run_decomposition(run_dir: str, all_embeddings: dict[str, np.ndarray]):
    """Compute v(S) and μ(S) for all 32 subsets."""
    # v(S) = semantic volume of union of claims from agents in S
    v = {}
    for mask in range(2**K):
        subset = frozenset(PERSONAS[i] for i in range(K) if mask & (1 << i))
        if not subset:
            v[subset] = 0.0
            continue
        embs = np.vstack([all_embeddings[p] for p in subset])
        v[subset] = semantic_volume(embs)
    
    mu = mobius_inverse(v, PERSONAS)
    return v, mu


def main():
    results = {}
    
    for run_dir in RUNS:
        run_name = Path(run_dir).name
        print(f"\n=== {run_name} ===")
        
        # Load claims
        claims = load_r1_claims(run_dir)
        total = sum(len(c) for c in claims.values())
        print(f"Total claims: {total}")
        for p in PERSONAS:
            print(f"  {SHORT[p]}: {len(claims[p])}")
        
        # Embed all claims per persona
        all_texts = []
        persona_indices = {}
        offset = 0
        for p in PERSONAS:
            persona_indices[p] = (offset, offset + len(claims[p]))
            all_texts.extend(claims[p])
            offset += len(claims[p])
        
        print(f"Embedding {len(all_texts)} claims...")
        all_embs = embed_texts(all_texts)
        
        per_persona_embs = {}
        for p in PERSONAS:
            start, end = persona_indices[p]
            per_persona_embs[p] = all_embs[start:end]
        
        v, mu = run_decomposition(run_dir, per_persona_embs)
        
        # Also compute mean pairwise distance version
        v_dist = {}
        for mask in range(2**K):
            subset = frozenset(PERSONAS[i] for i in range(K) if mask & (1 << i))
            if not subset:
                v_dist[subset] = 0.0
                continue
            embs = np.vstack([per_persona_embs[p] for p in subset])
            v_dist[subset] = mean_pairwise_distance(embs)
        mu_dist = mobius_inverse(v_dist, PERSONAS)
        
        # Summarise by order
        print("\nLog-det utility:")
        for order in range(K+1):
            subsets_at_order = [s for s in mu if len(s) == order]
            vals = [mu[s] for s in subsets_at_order]
            if vals:
                mean_abs = np.mean(np.abs(vals))
                print(f"  Order {order}: mean|μ|={mean_abs:.4f}, max|μ|={max(np.abs(vals)):.4f}")
        
        print("\nMean-distance utility:")
        for order in range(K+1):
            subsets_at_order = [s for s in mu_dist if len(s) == order]
            vals = [mu_dist[s] for s in subsets_at_order]
            if vals:
                mean_abs = np.mean(np.abs(vals))
                print(f"  Order {order}: mean|μ|={mean_abs:.6f}, max|μ|={max(np.abs(vals)):.6f}")
        
        results[run_name] = {
            "claims": {SHORT[p]: len(claims[p]) for p in PERSONAS},
            "v_logdet": {subset_label(s): round(v, 4) for s, v in sorted(v.items(), key=lambda x: (len(x[0]), str(x[0])))},
            "mu_logdet": {subset_label(s): round(mu[s], 4) for s in sorted(mu.keys(), key=lambda x: (len(x), str(x)))},
            "mu_dist": {subset_label(s): round(mu_dist[s], 6) for s in sorted(mu_dist.keys(), key=lambda x: (len(x), str(x)))},
        }
        
        # Print specific interesting subsets
        print(f"\nKey Möbius terms (log-det):")
        for s in sorted(mu.keys(), key=lambda x: (len(x), str(x))):
            if len(s) >= 3 and abs(mu[s]) > 0.1:
                print(f"  μ({subset_label(s)}) = {mu[s]:.4f}")
        
        # FCT triple
        fct = frozenset(["faithfulness", "completeness", "tension"])
        print(f"\n  μ({{F,C,T}}) = {mu[fct]:.4f}  (log-det)")
        print(f"  μ({{F,C,T}}) = {mu_dist[fct]:.6f}  (mean-dist)")
    
    # Save full results
    output = Path("artefacts/mobius_committee_results.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
