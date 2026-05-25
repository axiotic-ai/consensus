#!/usr/bin/env python3
"""Claim survival analysis: measures R1→synthesis claim coverage using Jaccard and Jina embeddings."""

import glob, json, math, os, re, sys, time
from collections import defaultdict
from pathlib import Path

import yaml
import requests

REPO = Path(__file__).resolve().parent.parent
ARTEFACTS = REPO / "artefacts"
OUTPUT_DIR = Path(os.environ.get("CONSENSUS_OUTPUT_DIR", REPO / "artefacts" / "weaves" / "delphi-as-delphi"))
OUTPUT_MD = OUTPUT_DIR / "claim-survival.md"
JINA_URL = "https://api.jina.ai/v1/embeddings"
JINA_KEY = os.environ.get("JINA_API_KEY")
if not JINA_KEY:
    sys.exit("JINA_API_KEY is not set. Export your Jina API key before running this script.")
JACCARD_DEDUP_THRESH = 0.6
EMBED_DEDUP_THRESH = 0.85
JACCARD_MATCH_THRESH = 0.3   # lower for cross-type matching (R1 vs synthesis are differently worded)
EMBED_MATCH_THRESH = 0.75

def jaccard(a: str, b: str) -> float:
    sa, sb = set(a.lower().split()), set(b.lower().split())
    if not sa or not sb: return 0.0
    return len(sa & sb) / len(sa | sb)

def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    if na == 0 or nb == 0: return 0.0
    return dot / (na * nb)

def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Get Jina embeddings, batching if needed."""
    all_embs = []
    for i in range(0, len(texts), 128):
        batch = texts[i:i+128]
        for attempt in range(3):
            try:
                r = requests.post(JINA_URL, json={"model": "jina-embeddings-v3", "input": batch},
                                  headers={"Authorization": f"Bearer {JINA_KEY}", "Content-Type": "application/json"},
                                  timeout=60)
                r.raise_for_status()
                data = r.json()["data"]
                data.sort(key=lambda x: x["index"])
                all_embs.extend([d["embedding"] for d in data])
                break
            except Exception as e:
                if attempt == 2:
                    print(f"  WARNING: Jina API failed after 3 attempts: {e}", file=sys.stderr)
                    all_embs.extend([[] for _ in batch])
                else:
                    time.sleep(2 ** attempt)
    return all_embs

def load_r1_claims(dir_path: Path) -> list[dict]:
    """Load all R1 claims from r1_*.yaml files."""
    claims = []
    for f in sorted(glob.glob(str(dir_path / "committee_personas" / "r1_*.yaml"))):
        try:
            with open(f) as fh:
                data = yaml.safe_load(fh)
            if not data or "claims" not in data: continue
            for c in data["claims"]:
                text = c.get("text", "")
                if not text: continue
                sources = set()
                for ev in c.get("evidence", []):
                    sid = ev.get("source_id", "")
                    if sid: sources.add(sid)
                claims.append({"id": c.get("id", ""), "text": text, "sources": sources,
                               "agent": c.get("agent", os.path.basename(f).replace("r1_","").replace(".yaml",""))})
        except Exception as e:
            print(f"  WARNING: Failed to load {f}: {e}", file=sys.stderr)
    return claims

def load_synthesis_claims(dir_path: Path) -> list[dict]:
    """Load synthesis claims from synthesis.yaml."""
    synth_path = dir_path / "synthesis.yaml"
    try:
        with open(synth_path) as f:
            data = yaml.safe_load(f)
        if not data: return []
        # Direct YAML claims
        if "claims" in data and isinstance(data["claims"], list):
            return [{"id": c.get("claim_id", c.get("id", "")), "text": c.get("text", ""),
                      "sources": {s.get("source_id","") for s in c.get("sources",[])} }
                    for c in data["claims"] if c.get("text")]
        # Fallback: XML inside YAML string
        raw = str(data)
        texts = re.findall(r'<text>(.*?)</text>', raw, re.DOTALL)
        if texts:
            return [{"id": f"X{i}", "text": t.strip(), "sources": set()} for i, t in enumerate(texts)]
    except Exception as e:
        print(f"  WARNING: Failed to load {synth_path}: {e}", file=sys.stderr)
    return []

def dedup_jaccard(claims: list[dict]) -> list[int]:
    """Return indices of unique claims by Jaccard."""
    unique = []
    for i, c in enumerate(claims):
        dup = False
        for j in unique:
            if jaccard(c["text"], claims[j]["text"]) >= JACCARD_DEDUP_THRESH:
                dup = True; break
        if not dup: unique.append(i)
    return unique

def dedup_embedding(claims: list[dict], embeddings: list[list[float]]) -> list[int]:
    """Return indices of unique claims by embedding similarity."""
    unique = []
    for i, c in enumerate(claims):
        if not embeddings[i]: unique.append(i); continue
        dup = False
        for j in unique:
            if not embeddings[j]: continue
            if cosine_sim(embeddings[i], embeddings[j]) >= EMBED_DEDUP_THRESH:
                dup = True; break
        if not dup: unique.append(i)
    return unique

def best_match_jaccard(claim_text: str, synth_claims: list[dict]) -> tuple[int, float]:
    best_idx, best_score = -1, 0.0
    for i, sc in enumerate(synth_claims):
        s = jaccard(claim_text, sc["text"])
        if s > best_score: best_score = s; best_idx = i
    return best_idx, best_score

def best_match_embed(claim_emb: list[float], synth_embs: list[list[float]]) -> tuple[int, float]:
    best_idx, best_score = -1, 0.0
    if not claim_emb: return -1, 0.0
    for i, se in enumerate(synth_embs):
        if not se: continue
        s = cosine_sim(claim_emb, se)
        if s > best_score: best_score = s; best_idx = i
    return best_idx, best_score

def find_qualifying_dirs() -> list[Path]:
    dirs = []
    for d in sorted(ARTEFACTS.iterdir()):
        if not d.is_dir(): continue
        r1 = glob.glob(str(d / "committee_personas" / "r1_*.yaml"))
        if r1 and (d / "synthesis.yaml").exists():
            dirs.append(d)
    return dirs

def process_directory(dir_path: Path) -> dict:
    name = dir_path.name
    print(f"\n{'='*60}\n{name}\n{'='*60}")

    r1_claims = load_r1_claims(dir_path)
    synth_claims = load_synthesis_claims(dir_path)

    if not r1_claims:
        print("  No R1 claims found, skipping."); return None
    if not synth_claims:
        print("  No synthesis claims found, skipping."); return None

    print(f"  Raw R1 claims: {len(r1_claims)}, Synthesis claims: {len(synth_claims)}")

    # Get embeddings for all texts in one batch
    all_texts = [c["text"] for c in r1_claims] + [c["text"] for c in synth_claims]
    print(f"  Fetching {len(all_texts)} embeddings...")
    all_embs = get_embeddings(all_texts)
    r1_embs = all_embs[:len(r1_claims)]
    synth_embs = all_embs[len(r1_claims):]

    # Dedup
    jac_unique = dedup_jaccard(r1_claims)
    emb_unique = dedup_embedding(r1_claims, r1_embs)
    print(f"  Unique R1 (Jaccard): {len(jac_unique)}, Unique R1 (Embedding): {len(emb_unique)}")

    # Match each unique R1 claim to best synthesis claim
    results = {"name": name, "raw_r1": len(r1_claims), "synth": len(synth_claims),
               "jac_unique": len(jac_unique), "emb_unique": len(emb_unique),
               "jac_orphans": [], "emb_orphans": [], "jac_only_orphans": [], "emb_only_orphans": [],
               "both_orphans": [], "neither_orphans": []}

    # Jaccard matching
    jac_orphan_set = set()
    for idx in jac_unique:
        c = r1_claims[idx]
        best_i, best_s = best_match_jaccard(c["text"], synth_claims)
        if best_s < JACCARD_MATCH_THRESH:
            jac_orphan_set.add(idx)
            results["jac_orphans"].append({"claim": c, "best_score": best_s,
                "best_match": synth_claims[best_i]["text"] if best_i >= 0 else ""})

    # Embedding matching
    emb_orphan_set = set()
    for idx in emb_unique:
        c = r1_claims[idx]
        best_i, best_s = best_match_embed(r1_embs[idx], synth_embs)
        if best_s < EMBED_MATCH_THRESH:
            emb_orphan_set.add(idx)
            results["emb_orphans"].append({"claim": c, "best_score": best_s,
                "best_match": synth_claims[best_i]["text"] if best_i >= 0 else ""})

    # Disagreements: use indices present in both unique sets
    common_indices = set(jac_unique) & set(emb_unique)
    for idx in common_indices:
        in_jac = idx in jac_orphan_set
        in_emb = idx in emb_orphan_set
        c = r1_claims[idx]
        if in_jac and not in_emb:
            _, js = best_match_jaccard(c["text"], synth_claims)
            _, es = best_match_embed(r1_embs[idx], synth_embs)
            results["jac_only_orphans"].append({"claim": c, "jac_score": js, "emb_score": es})
        elif in_emb and not in_jac:
            _, js = best_match_jaccard(c["text"], synth_claims)
            _, es = best_match_embed(r1_embs[idx], synth_embs)
            results["emb_only_orphans"].append({"claim": c, "jac_score": js, "emb_score": es})

    jac_cov = 1 - len(results["jac_orphans"]) / max(len(jac_unique), 1)
    emb_cov = 1 - len(results["emb_orphans"]) / max(len(emb_unique), 1)
    results["jac_coverage"] = jac_cov
    results["emb_coverage"] = emb_cov

    print(f"  Jaccard orphans: {len(results['jac_orphans'])}/{len(jac_unique)} "
          f"(coverage: {jac_cov:.1%})")
    print(f"  Embedding orphans: {len(results['emb_orphans'])}/{len(emb_unique)} "
          f"(coverage: {emb_cov:.1%})")
    print(f"  Disagreements — Jaccard-only orphans: {len(results['jac_only_orphans'])}, "
          f"Embedding-only orphans: {len(results['emb_only_orphans'])}")

    # Print orphan details
    if results["jac_only_orphans"]:
        print(f"\n  --- Jaccard-only orphans (embedding says matched) ---")
        for o in results["jac_only_orphans"][:3]:
            print(f"    [{o['claim']['id']}] jac={o['jac_score']:.3f} emb={o['emb_score']:.3f}")
            print(f"      {o['claim']['text'][:120]}...")

    if results["emb_only_orphans"]:
        print(f"\n  --- Embedding-only orphans (Jaccard says matched) ---")
        for o in results["emb_only_orphans"][:3]:
            print(f"    [{o['claim']['id']}] jac={o['jac_score']:.3f} emb={o['emb_score']:.3f}")
            print(f"      {o['claim']['text'][:120]}...")

    return results

def write_report(all_results: list[dict]):
    OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "<!-- provenance: author=kvasir, session=kvasir:delphi-as-delphi:claim-survival, "
        f"ts={time.strftime('%Y-%m-%dT%H:%M:%S%z')}, source=external-derived -->",
        "# Claim Survival Analysis: R1 → Synthesis", "",
        "Compares Jaccard (lexical baseline) vs Jina embeddings (semantic) for measuring "
        "which expert R1 claims survive into final synthesis.", "",
        f"**Directories analysed**: {len(all_results)}  ",
        f"**Thresholds**: Jaccard dedup={JACCARD_DEDUP_THRESH}, match={JACCARD_MATCH_THRESH} | "
        f"Embedding dedup={EMBED_DEDUP_THRESH}, match={EMBED_MATCH_THRESH}", "",
        "## Aggregate Statistics", ""
    ]

    total_raw = sum(r["raw_r1"] for r in all_results)
    total_synth = sum(r["synth"] for r in all_results)
    total_jac_unique = sum(r["jac_unique"] for r in all_results)
    total_emb_unique = sum(r["emb_unique"] for r in all_results)
    total_jac_orph = sum(len(r["jac_orphans"]) for r in all_results)
    total_emb_orph = sum(len(r["emb_orphans"]) for r in all_results)
    total_jac_only = sum(len(r["jac_only_orphans"]) for r in all_results)
    total_emb_only = sum(len(r["emb_only_orphans"]) for r in all_results)
    avg_jac_cov = sum(r["jac_coverage"] for r in all_results) / len(all_results)
    avg_emb_cov = sum(r["emb_coverage"] for r in all_results) / len(all_results)

    lines += [
        "| Metric | Value |", "|--------|-------|",
        f"| Total raw R1 claims | {total_raw} |",
        f"| Total synthesis claims | {total_synth} |",
        f"| Compression ratio (raw R1 / synth) | {total_raw/max(total_synth,1):.1f}× |",
        f"| Unique R1 (Jaccard dedup) | {total_jac_unique} |",
        f"| Unique R1 (Embedding dedup) | {total_emb_unique} |",
        f"| Jaccard orphans | {total_jac_orph} ({total_jac_orph/max(total_jac_unique,1):.1%}) |",
        f"| Embedding orphans | {total_emb_orph} ({total_emb_orph/max(total_emb_unique,1):.1%}) |",
        f"| Mean Jaccard coverage | {avg_jac_cov:.1%} |",
        f"| Mean Embedding coverage | {avg_emb_cov:.1%} |",
        f"| Jaccard-only orphans (disagreements) | {total_jac_only} |",
        f"| Embedding-only orphans (disagreements) | {total_emb_only} |",
        ""
    ]

    lines += ["## Per-Directory Summary", "",
              "| Directory | Raw R1 | Synth | Jac Uniq | Emb Uniq | Jac Orph | Emb Orph | Jac Cov | Emb Cov |",
              "|-----------|--------|-------|----------|----------|----------|----------|---------|---------|"]
    for r in all_results:
        lines.append(f"| {r['name'][:45]} | {r['raw_r1']} | {r['synth']} | {r['jac_unique']} | "
                     f"{r['emb_unique']} | {len(r['jac_orphans'])} | {len(r['emb_orphans'])} | "
                     f"{r['jac_coverage']:.0%} | {r['emb_coverage']:.0%} |")
    lines.append("")

    # Disagreement analysis
    lines += ["## Method Disagreements", "",
              "Cases where Jaccard and embedding methods disagree on orphan status.", ""]

    all_jac_only = [(r["name"], o) for r in all_results for o in r["jac_only_orphans"]]
    all_emb_only = [(r["name"], o) for r in all_results for o in r["emb_only_orphans"]]

    if all_jac_only:
        lines += [f"### Jaccard-only orphans ({len(all_jac_only)} total)", "",
                  "These claims have low Jaccard match but high embedding match — "
                  "meaning semantic meaning survived but wording changed significantly.", ""]
        for name, o in all_jac_only[:10]:
            lines.append(f"- **[{o['claim']['id']}]** ({name[:30]}) jac={o['jac_score']:.3f} emb={o['emb_score']:.3f}")
            lines.append(f"  > {o['claim']['text'][:150]}")
            lines.append("")

    if all_emb_only:
        lines += [f"### Embedding-only orphans ({len(all_emb_only)} total)", "",
                  "These claims match lexically but the model considers them semantically different.", ""]
        for name, o in all_emb_only[:10]:
            lines.append(f"- **[{o['claim']['id']}]** ({name[:30]}) jac={o['jac_score']:.3f} emb={o['emb_score']:.3f}")
            lines.append(f"  > {o['claim']['text'][:150]}")
            lines.append("")

    # Top orphans by embedding
    lines += ["## Notable Embedding Orphans (top 15 by lowest match score)", ""]
    all_emb_orphans = [(r["name"], o) for r in all_results for o in r["emb_orphans"]]
    all_emb_orphans.sort(key=lambda x: x[1]["best_score"])
    for name, o in all_emb_orphans[:15]:
        c = o["claim"]
        lines.append(f"- **[{c['id']}]** score={o['best_score']:.3f} sources={','.join(sorted(c['sources']))}")
        lines.append(f"  > {c['text'][:200]}")
        lines.append(f"  > *Best match*: {o['best_match'][:150]}")
        lines.append(f"  > *Dir*: {name}")
        lines.append("")

    lines += ["## Interpretation", "",
              "Jaccard is a lexical baseline: it flags orphans when word overlap is low, even if the semantic "
              "content was absorbed. Embedding similarity captures paraphrasing but may miss genuine "
              "information loss when synthesis uses similar language to make a different point.", "",
              "The **disagreement cases** are the most informative: Jaccard-only orphans reveal claims whose "
              "*meaning* survived but whose *words* didn't (healthy paraphrasing). Embedding-only orphans "
              "reveal claims that *look* similar but are semantically distinct (potential false reassurance "
              "from lexical matching).", ""]

    with open(OUTPUT_MD, "w") as f:
        f.write("\n".join(lines))
    print(f"\nReport written to {OUTPUT_MD}")

def main():
    dirs = find_qualifying_dirs()
    print(f"Found {len(dirs)} qualifying directories")

    all_results = []
    for d in dirs:
        result = process_directory(d)
        if result:
            all_results.append(result)

    if not all_results:
        print("No results to report."); return

    print(f"\n{'='*60}\nAGGREGATE\n{'='*60}")
    total_raw = sum(r["raw_r1"] for r in all_results)
    total_synth = sum(r["synth"] for r in all_results)
    avg_jac = sum(r["jac_coverage"] for r in all_results) / len(all_results)
    avg_emb = sum(r["emb_coverage"] for r in all_results) / len(all_results)
    print(f"  Dirs: {len(all_results)}, Total R1: {total_raw}, Total synth: {total_synth}")
    print(f"  Mean Jaccard coverage: {avg_jac:.1%}, Mean Embedding coverage: {avg_emb:.1%}")

    write_report(all_results)

if __name__ == "__main__":
    main()
