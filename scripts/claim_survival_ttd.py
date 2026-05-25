#!/usr/bin/env python3
"""Claim survival analysis for TTD runs: graph nodes → synthesis claims.
Compares TTD vs committee pipelines head-to-head using Jina embeddings."""

import math, os, re, sys, time
from pathlib import Path
import yaml, requests

REPO = Path(__file__).resolve().parent.parent
ARTEFACTS = REPO / "artefacts"
OUTPUT_DIR = Path(os.environ.get("CONSENSUS_OUTPUT_DIR", REPO / "artefacts" / "weaves" / "delphi-as-delphi"))
OUTPUT_MD = OUTPUT_DIR / "claim-survival-ttd.md"
JINA_URL = "https://api.jina.ai/v1/embeddings"
JINA_KEY = os.environ.get("JINA_API_KEY")
if not JINA_KEY:
    sys.exit("JINA_API_KEY is not set. Export your Jina API key before running this script.")
EMBED_DEDUP_THRESH = 0.85
EMBED_MATCH_THRESH = 0.75

def cosine_sim(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    return dot / (na * nb) if na and nb else 0.0

def get_embeddings(texts):
    all_embs = []
    for i in range(0, len(texts), 128):
        batch = texts[i:i+128]
        for attempt in range(3):
            try:
                r = requests.post(JINA_URL, json={"model": "jina-embeddings-v3", "input": batch},
                                  headers={"Authorization": f"Bearer {JINA_KEY}",
                                           "Content-Type": "application/json"}, timeout=60)
                r.raise_for_status()
                data = sorted(r.json()["data"], key=lambda x: x["index"])
                all_embs.extend([d["embedding"] for d in data])
                break
            except Exception as e:
                if attempt == 2:
                    print(f"  WARNING: Jina failed: {e}", file=sys.stderr)
                    all_embs.extend([[] for _ in batch])
                else:
                    time.sleep(2 ** attempt)
    return all_embs

def load_graph_nodes(dir_path):
    """Load graph.yaml nodes as input claims."""
    try:
        with open(dir_path / "graph.yaml") as f:
            data = yaml.safe_load(f)
        if not data or "nodes" not in data: return []
        return [{"id": n.get("node_id", ""), "text": n.get("text", ""),
                 "sources": n.get("sources", [])}
                for n in data["nodes"] if n.get("text") and n.get("node_type", "claim") == "claim"]
    except Exception as e:
        print(f"  WARNING: graph.yaml load failed: {e}", file=sys.stderr)
        return []

def load_synthesis_claims(dir_path):
    try:
        with open(dir_path / "synthesis.yaml") as f:
            data = yaml.safe_load(f)
        if not data or "claims" not in data: return []
        return [{"id": c.get("claim_id", ""), "text": c.get("text", ""),
                 "sources": [s.get("source_id", "") for s in c.get("sources", [])]}
                for c in data["claims"] if c.get("text")]
    except Exception as e:
        print(f"  WARNING: synthesis.yaml load failed: {e}", file=sys.stderr)
        return []

def dedup_embedding(claims, embeddings):
    unique = []
    for i in range(len(claims)):
        if not embeddings[i]: unique.append(i); continue
        dup = False
        for j in unique:
            if not embeddings[j]: continue
            if cosine_sim(embeddings[i], embeddings[j]) >= EMBED_DEDUP_THRESH:
                dup = True; break
        if not dup: unique.append(i)
    return unique

def process_dir(dir_path):
    name = dir_path.name
    nodes = load_graph_nodes(dir_path)
    synth = load_synthesis_claims(dir_path)
    if not nodes or not synth:
        print(f"  {name}: skipped (nodes={len(nodes)}, synth={len(synth)})")
        return None

    all_texts = [c["text"] for c in nodes] + [c["text"] for c in synth]
    print(f"  {name}: {len(nodes)} nodes, {len(synth)} synth, embedding {len(all_texts)} texts...")
    embs = get_embeddings(all_texts)
    node_embs = embs[:len(nodes)]
    synth_embs = embs[len(nodes):]

    unique_idx = dedup_embedding(nodes, node_embs)
    n_unique = len(unique_idx)

    orphans = 0
    for idx in unique_idx:
        if not node_embs[idx]: orphans += 1; continue
        best = max((cosine_sim(node_embs[idx], se) for se in synth_embs if se), default=0)
        if best < EMBED_MATCH_THRESH:
            orphans += 1

    coverage = 1 - orphans / max(n_unique, 1)
    print(f"    unique={n_unique}, orphans={orphans}, coverage={coverage:.1%}")
    return {"name": name, "raw": len(nodes), "synth": len(synth),
            "unique": n_unique, "orphans": orphans, "coverage": coverage}

def parse_dir_key(name):
    """Extract (prefix, topic) for matching TTD↔committee. E.g.:
    stoch_r1_ai_education_q1_ttd → ('stoch_r1_ai_education_q1', 'ttd')
    stoch_r1_ai_education_q1_committee → ('stoch_r1_ai_education_q1', 'committee')
    """
    if name.endswith("_ttd"):
        return name[:-4], "ttd"
    elif "_committee" in name:
        base = name.split("_committee")[0]
        return base, "committee"
    return name, "unknown"

def find_ttd_dirs():
    dirs = []
    for d in sorted(ARTEFACTS.iterdir()):
        if not d.is_dir(): continue
        if not re.search(r'(h2h_v2|stoch_r\d).*_ttd$', d.name): continue
        if (d / "graph.yaml").exists() and (d / "synthesis.yaml").exists():
            dirs.append(d)
    return dirs

def find_committee_counterparts(ttd_results):
    """Find committee dirs that match TTD dirs by prefix."""
    pairs = []
    for r in ttd_results:
        prefix, _ = parse_dir_key(r["name"])
        # For committee, try exact match first, then _committee_graph variant
        for suffix in ["_committee", "_committee_graph"]:
            cdir = ARTEFACTS / (prefix + suffix)
            if cdir.exists() and (cdir / "committee_personas").exists():
                pairs.append((r, prefix, cdir))
                break
    return pairs

def main():
    # Phase 1: Process all TTD dirs
    ttd_dirs = find_ttd_dirs()
    print(f"Found {len(ttd_dirs)} qualifying TTD directories\n")

    ttd_results = []
    for d in ttd_dirs:
        r = process_dir(d)
        if r: ttd_results.append(r)

    if not ttd_results:
        print("No TTD results."); return

    # Phase 2: Load committee results from existing report
    # Parse the per-directory table from the existing committee report
    committee_data = {}
    try:
        with open(OUTPUT_DIR / "kvasir-claim-survival.md") as f:
            content = f.read()
        for line in content.split("\n"):
            if line.startswith("| ") and not line.startswith("| Dir") and not line.startswith("|--"):
                parts = [p.strip() for p in line.split("|")[1:-1]]
                if len(parts) >= 9:
                    name = parts[0]
                    try:
                        committee_data[name] = {
                            "raw": int(parts[1]), "synth": int(parts[2]),
                            "unique": int(parts[4]),  # emb unique
                            "orphans": int(parts[6]),  # emb orphans
                            "coverage": int(parts[8].replace("%","")) / 100
                        }
                    except (ValueError, IndexError):
                        pass
    except Exception as e:
        print(f"WARNING: Could not load committee report: {e}", file=sys.stderr)

    # Phase 3: Build head-to-head matches
    h2h = []
    for r in ttd_results:
        prefix, _ = parse_dir_key(r["name"])
        # Look for committee counterpart in parsed data
        for cname, cdata in committee_data.items():
            cprefix, ctype = parse_dir_key(cname)
            # For stoch: exact prefix match
            # For h2h_v2: match prefix to _committee_graph variant
            if cprefix == prefix or cname.startswith(prefix + "_committee"):
                h2h.append({"prefix": prefix, "ttd": r, "committee_name": cname, "committee": cdata})
                break

    # Phase 4: Write report
    write_report(ttd_results, h2h, committee_data)

def write_report(ttd_results, h2h, committee_data):
    OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)

    avg_cov = sum(r["coverage"] for r in ttd_results) / len(ttd_results)
    total_raw = sum(r["raw"] for r in ttd_results)
    total_synth = sum(r["synth"] for r in ttd_results)
    total_unique = sum(r["unique"] for r in ttd_results)
    total_orphans = sum(r["orphans"] for r in ttd_results)

    lines = [
        f"<!-- provenance: author=kvasir, session=kvasir:delphi-as-delphi:claim-survival-ttd, "
        f"ts={time.strftime('%Y-%m-%dT%H:%M:%S%z')}, source=external-derived -->",
        "# Claim Survival Analysis: TTD (Graph → Synthesis)", "",
        "Measures which graph-extracted claims survive into final synthesis using Jina embedding similarity.",
        "Companion to the committee-based analysis in `kvasir-claim-survival.md`.", "",
        f"**TTD directories analysed**: {len(ttd_results)}  ",
        f"**Thresholds**: Embedding dedup={EMBED_DEDUP_THRESH}, match={EMBED_MATCH_THRESH}", "",
        "## Aggregate Statistics (TTD)", "",
        "| Metric | Value |", "|--------|-------|",
        f"| Total graph nodes (claims) | {total_raw} |",
        f"| Total synthesis claims | {total_synth} |",
        f"| Compression ratio | {total_raw/max(total_synth,1):.1f}× |",
        f"| Unique nodes (embedding dedup) | {total_unique} |",
        f"| Embedding orphans | {total_orphans} ({total_orphans/max(total_unique,1):.1%}) |",
        f"| **Mean embedding coverage** | **{avg_cov:.1%}** |", "",
    ]

    # Head-to-head comparison
    if h2h:
        h2h_ttd_avg = sum(m["ttd"]["coverage"] for m in h2h) / len(h2h)
        h2h_com_avg = sum(m["committee"]["coverage"] for m in h2h) / len(h2h)
        lines += [
            "## Head-to-Head: TTD vs Committee", "",
            f"**Matched pairs**: {len(h2h)}  ",
            f"**Mean TTD coverage**: {h2h_ttd_avg:.1%}  ",
            f"**Mean committee coverage**: {h2h_com_avg:.1%}  ",
            f"**Delta (TTD − committee)**: {(h2h_ttd_avg - h2h_com_avg):+.1%}", "",
            "| Topic | TTD Nodes | TTD Synth | TTD Cov | Com R1 | Com Synth | Com Cov | Δ |",
            "|-------|-----------|-----------|---------|--------|-----------|---------|---|",
        ]
        for m in sorted(h2h, key=lambda x: x["prefix"]):
            t, c = m["ttd"], m["committee"]
            delta = t["coverage"] - c["coverage"]
            lines.append(
                f"| {m['prefix'][:40]} | {t['raw']} | {t['synth']} | {t['coverage']:.0%} "
                f"| {c['raw']} | {c['synth']} | {c['coverage']:.0%} | {delta:+.0%} |"
            )
        lines.append("")

    # Per-directory detail
    lines += [
        "## Per-Directory Summary (TTD)", "",
        "| Directory | Nodes | Synth | Unique | Orphans | Coverage |",
        "|-----------|-------|-------|--------|---------|----------|",
    ]
    for r in ttd_results:
        lines.append(f"| {r['name'][:50]} | {r['raw']} | {r['synth']} | {r['unique']} "
                     f"| {r['orphans']} | {r['coverage']:.0%} |")
    lines.append("")

    # Interpretation
    lines += [
        "## Interpretation", "",
        "The TTD pipeline extracts claims as graph nodes from expert texts, then synthesises them. "
        "This analysis measures what fraction of extracted graph nodes find a semantic match (≥0.75 cosine "
        "similarity) in the final synthesis.", "",
        "Compared to the committee pipeline (which uses R1 persona claims as input), TTD's graph-based "
        "extraction may produce different claim granularity and coverage patterns.", "",
        f"Committee baseline (from prior analysis): **24.3% mean embedding coverage** across 44 dirs.  ",
        f"TTD result: **{avg_cov:.1%} mean embedding coverage** across {len(ttd_results)} dirs.", "",
    ]
    if h2h:
        h2h_ttd_avg = sum(m["ttd"]["coverage"] for m in h2h) / len(h2h)
        h2h_com_avg = sum(m["committee"]["coverage"] for m in h2h) / len(h2h)
        lines += [
            f"On matched topic pairs ({len(h2h)} pairs), TTD achieves {h2h_ttd_avg:.1%} vs "
            f"committee's {h2h_com_avg:.1%} — a {(h2h_ttd_avg - h2h_com_avg):+.1%} difference.", "",
        ]

    with open(OUTPUT_MD, "w") as f:
        f.write("\n".join(lines))
    print(f"\nReport written to {OUTPUT_MD}")

if __name__ == "__main__":
    main()
