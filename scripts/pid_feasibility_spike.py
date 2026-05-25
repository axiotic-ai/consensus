#!/usr/bin/env python3
"""PID feasibility spike: proxy synergy/redundancy from Delphi synthesis runs."""

import os
import yaml
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REPO = Path(__file__).resolve().parent.parent
ARTEFACTS = REPO / "artefacts"
FIXTURES = REPO / "tests" / "fixtures" / "experts"
OUTPUT_DIR = Path(os.environ.get("CONSENSUS_OUTPUT_DIR", REPO / "artefacts" / "weaves" / "delphi-as-delphi"))
TOPICS = ["autonomous_weapons", "deep_sea_mining", "geoengineering"]
STRATEGIES = ["committee", "committee_graph", "ttd"]

def load_synthesis(topic, strategy):
    d = ARTEFACTS / f"bench_{topic}_{strategy}" / "synthesis.yaml"
    if not d.exists():
        return None
    with open(d) as f:
        return yaml.safe_load(f)

def load_experts(topic):
    d = FIXTURES / f"{topic}_q1" / "all_responses.yaml"
    if not d.exists():
        return None
    with open(d) as f:
        return yaml.safe_load(f)

def compute_proxies(synthesis, expert_responses):
    claims = synthesis.get("claims", [])
    if not claims:
        return None
    
    # Get expert texts
    expert_texts = {e["expert_id"]: e["response"] for e in expert_responses}
    K = len(expert_texts)
    
    # Source attribution
    redundancy_claims = 0
    unique_claims = 0
    claim_texts = []
    source_counts = []
    
    for c in claims:
        sources = c.get("sources", [])
        unique_sources = set(s["source_id"] for s in sources)
        n = len(unique_sources)
        source_counts.append(n)
        if n >= K / 2:
            redundancy_claims += 1
        if n == 1:
            unique_claims += 1
        claim_texts.append(c.get("text", ""))
    
    N = len(claims)
    redundancy_frac = redundancy_claims / N
    unique_frac = unique_claims / N
    
    # Synergy proxy via TF-IDF
    all_texts = claim_texts + list(expert_texts.values())
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf = vectorizer.fit_transform(all_texts)
    
    claim_vecs = tfidf[:N]
    expert_vecs = tfidf[N:]
    
    sims = cosine_similarity(claim_vecs, expert_vecs)  # N x K
    max_sims = sims.max(axis=1)  # max similarity to any single expert
    
    # Synergy = claims with LOW max similarity (not paraphrasable from single expert)
    synergy_threshold = np.median(max_sims)  # use median as adaptive threshold
    synergy_frac = np.mean(max_sims < synergy_threshold)
    # Better: use mean(1 - max_sim) as continuous synergy measure
    synergy_continuous = np.mean(1 - max_sims)
    
    return {
        "n_claims": N,
        "K": K,
        "redundancy": redundancy_frac,
        "unique": unique_frac,
        "synergy": synergy_continuous,
        "syn_x_red": synergy_continuous * redundancy_frac,
        "mean_sources": np.mean(source_counts),
        "mean_max_sim": np.mean(max_sims),
    }

def main():
    results = []
    for topic in TOPICS:
        experts = load_experts(topic)
        if not experts:
            print(f"No experts for {topic}")
            continue
        for strategy in STRATEGIES:
            syn = load_synthesis(topic, strategy)
            if not syn:
                print(f"No synthesis for {topic}/{strategy}")
                continue
            r = compute_proxies(syn, experts)
            if r:
                r["topic"] = topic
                r["strategy"] = strategy
                results.append(r)
    
    # Print table
    header = f"{'Topic':<22} {'Strategy':<16} {'Claims':>6} {'Red':>6} {'Uniq':>6} {'Syn':>6} {'S×R':>6} {'MeanSrc':>8} {'MaxSim':>7}"
    sep = "-" * len(header)
    lines = [header, sep]
    print(header)
    print(sep)
    for r in results:
        line = f"{r['topic']:<22} {r['strategy']:<16} {r['n_claims']:>6} {r['redundancy']:>6.3f} {r['unique']:>6.3f} {r['synergy']:>6.3f} {r['syn_x_red']:>6.3f} {r['mean_sources']:>8.2f} {r['mean_max_sim']:>7.3f}"
        print(line)
        lines.append(line)
    
    # Write markdown report
    out = OUTPUT_DIR / "pid-feasibility-spike.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    
    md = ["# PID Feasibility Spike — Proxy Synergy & Redundancy", ""]
    md.append("**Method**: Source-attribution redundancy + TF-IDF cosine synergy proxy.")
    md.append(f"**Fixtures**: {', '.join(TOPICS)}")
    md.append(f"**Strategies**: {', '.join(STRATEGIES)}")
    md.append("")
    md.append("## Metrics")
    md.append("- **Red** = fraction of claims sourced from ≥K/2 experts (redundancy)")
    md.append("- **Uniq** = fraction of claims from exactly 1 expert")
    md.append("- **Syn** = mean(1 − max cosine similarity to any single expert response) via TF-IDF")
    md.append("- **S×R** = Synergy × Redundancy product")
    md.append("- **MeanSrc** = average number of unique source experts per claim")
    md.append("- **MaxSim** = mean max cosine similarity to single expert (lower = more synergistic)")
    md.append("")
    md.append("## Results")
    md.append("```")
    md.extend(lines)
    md.append("```")
    md.append("")
    
    # Analysis
    md.append("## Analysis")
    md.append("")
    
    # Per-topic comparison
    for topic in TOPICS:
        topic_results = [r for r in results if r["topic"] == topic]
        if len(topic_results) < 2:
            continue
        md.append(f"### {topic.replace('_', ' ').title()}")
        for r in sorted(topic_results, key=lambda x: x["syn_x_red"], reverse=True):
            md.append(f"- **{r['strategy']}**: S×R={r['syn_x_red']:.3f} (syn={r['synergy']:.3f}, red={r['redundancy']:.3f})")
        md.append("")
    
    md.append("## Interpretation")
    md.append("")
    md.append("### Does the proxy differentiate strategies?")
    
    # Check if TTD consistently differs
    ttd_sxr = [r["syn_x_red"] for r in results if r["strategy"] == "ttd"]
    com_sxr = [r["syn_x_red"] for r in results if r["strategy"] == "committee"]
    if ttd_sxr and com_sxr:
        md.append(f"- TTD mean S×R: {np.mean(ttd_sxr):.3f}")
        md.append(f"- Committee mean S×R: {np.mean(com_sxr):.3f}")
        if np.mean(ttd_sxr) > np.mean(com_sxr):
            md.append("- **TTD shows higher synergy×redundancy** — consistent with factored deliberation hypothesis.")
        else:
            md.append("- **Committee shows higher or equal S×R** — proxy may not capture the theorised effect, or the effect is absent.")
    
    md.append("")
    md.append("### Proxy validity concerns")
    md.append("1. TF-IDF cosine is a crude embedding — sentence-transformers would be better.")
    md.append("2. Source attribution depends on synthesis model's citation behaviour, not ground truth.")
    md.append("3. Single-instance measures (no variance estimates).")
    md.append("4. Redundancy proxy conflates agreement with source-counting artefacts (duplicate citations).")
    md.append("")
    md.append("### Next steps")
    md.append("- Re-run with sentence-transformers for synergy proxy.")
    md.append("- Deduplicate sources before counting (some claims have repeated source_ids).")
    md.append("- Add more fixtures (all 10 topics × 3 strategies = 30 data points).")
    md.append("- Bootstrap confidence intervals by claim subsampling.")
    md.append("- Compare with adversarial runs (same experts, different synthesis prompts).")
    
    out.write_text("\n".join(md))
    print(f"\nReport written to {out}")

if __name__ == "__main__":
    main()
