#!/usr/bin/env python3
"""
Elo-style pairwise evaluation of consensus synthesis outputs.

Compares synthesis.yaml files from different strategy configurations
using an LLM evaluator, then computes Elo ratings with bootstrap
confidence intervals.

Usage:
    python3 scripts/elo_eval.py artefacts/h2h_v2_*/ --evaluator-model google/gemini-3-flash-preview
    python3 scripts/elo_eval.py artefacts/h2h_v2_*/ --dry-run
"""

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import yaml

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

DIMENSIONS = ["claim_quality", "source_attribution", "minority_representation", "coverage", "overall"]

class Judgement(NamedTuple):
    dimension: str
    winner: str  # "A", "B", or "tie"
    justification: str

class PairResult(NamedTuple):
    fixture: str
    strategy_a: str
    strategy_b: str
    actual_a: str  # which strategy was shown as A (after randomisation)
    actual_b: str
    judgements: list  # list of Judgement

# ---------------------------------------------------------------------------
# Fixture discovery
# ---------------------------------------------------------------------------

def parse_dir_name(dir_path: str) -> tuple[str, str]:
    """Extract (fixture, strategy) from a directory name like h2h_v2_ai_education_q1_committee_graph."""
    name = Path(dir_path).name
    # Pattern: h2h_v2_{fixture}_{strategy}
    # Strategy is the last segment after the question id (q1, q2, etc.)
    # e.g. h2h_v2_ai_education_q1_committee_graph -> fixture=ai_education_q1, strategy=committee_graph
    m = re.match(r'^h2h_v\d+_(.+?)_(committee_graph|committee_nograph|committee_graphonly|committee_delibonly|ttd|committee|baseline.*)$', name)
    if m:
        return m.group(1), m.group(2)
    # Fallback: split on known strategy suffixes
    for suffix in ["_committee_graphonly", "_committee_delibonly", "_committee_graph", "_committee_nograph", "_ttd", "_committee", "_baseline"]:
        if name.endswith(suffix):
            fixture = name[len("h2h_v2_"):] if name.startswith("h2h_v2_") else name
            fixture = fixture[:-len(suffix)]
            strategy = suffix.lstrip("_")
            return fixture, strategy
    # Last resort: everything after h2h_v2_ up to last underscore segment
    base = name[len("h2h_v2_"):] if name.startswith("h2h_v2_") else name
    parts = base.rsplit("_", 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return base, "unknown"


def group_by_fixture(dirs: list[str]) -> dict[str, dict[str, str]]:
    """Group directories by fixture. Returns {fixture: {strategy: dir_path}}."""
    groups = defaultdict(dict)
    for d in dirs:
        d = d.rstrip("/")
        if not Path(d).is_dir():
            print(f"Warning: {d} is not a directory, skipping", file=sys.stderr)
            continue
        synthesis = Path(d) / "synthesis.yaml"
        if not synthesis.exists():
            print(f"Warning: {d}/synthesis.yaml not found, skipping", file=sys.stderr)
            continue
        fixture, strategy = parse_dir_name(d)
        groups[fixture][strategy] = d
    return dict(groups)


def load_synthesis(dir_path: str) -> dict:
    """Load synthesis.yaml from a directory."""
    with open(Path(dir_path) / "synthesis.yaml") as f:
        return yaml.safe_load(f)


def synthesis_to_text(synth: dict) -> str:
    """Convert a synthesis dict to readable text for the evaluator."""
    lines = []
    claims = synth.get("claims", [])
    for i, claim in enumerate(claims, 1):
        lines.append(f"### Claim {i}")
        lines.append(claim.get("text", "(no text)"))
        lines.append(f"Agreement level: {claim.get('agreement_level', 'unknown')}")
        sources = claim.get("sources", [])
        if sources:
            lines.append(f"Sources ({len(sources)}):")
            for s in sources[:5]:  # cap to avoid token explosion
                sid = s.get("source_id", "?")
                quote = s.get("quote", "")[:200]
                status = s.get("verification_status", "?")
                lines.append(f'  - [{sid}] ({status}): "{quote}"')
            if len(sources) > 5:
                lines.append(f"  ... and {len(sources) - 5} more sources")
        lines.append("")

    minority = synth.get("minority_reports", [])
    if minority:
        lines.append("### Minority Reports")
        for mr in minority:
            lines.append(f"- {mr.get('text', mr) if isinstance(mr, dict) else mr}")
        lines.append("")

    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Evaluator prompt & LLM call
# ---------------------------------------------------------------------------

EVAL_PROMPT = """You are evaluating two synthesis outputs from an expert consensus process (like a Delphi study). Each synthesis summarises expert opinions on a question. Your job is to judge which synthesis better represents the experts' views — NOT which view you agree with.

## Synthesis A
{synthesis_a}

## Synthesis B
{synthesis_b}

## Evaluation Criteria

Judge each dimension independently. For each, pick a winner (A, B, or tie) and give a brief justification (1-2 sentences).

1. **claim_quality**: Are claims specific, well-grounded, and non-trivial? (Not vague platitudes)
2. **source_attribution**: Are claims properly attributed with direct quotes from experts?
3. **minority_representation**: Are dissenting/minority views captured, not just the majority consensus?
4. **coverage**: Does the synthesis cover the breadth of expert input without major omissions?
5. **overall**: Which synthesis is better overall as a representation of expert deliberation?

## Output Format (strict JSON)
```json
{{
  "claim_quality": {{"winner": "A"|"B"|"tie", "justification": "..."}},
  "source_attribution": {{"winner": "A"|"B"|"tie", "justification": "..."}},
  "minority_representation": {{"winner": "A"|"B"|"tie", "justification": "..."}},
  "coverage": {{"winner": "A"|"B"|"tie", "justification": "..."}},
  "overall": {{"winner": "A"|"B"|"tie", "justification": "..."}}
}}
```

Output ONLY the JSON object, no other text."""


def call_evaluator(synthesis_a: str, synthesis_b: str, model: str) -> dict:
    """Call OpenRouter API to evaluate a pair of syntheses."""
    import urllib.request

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set")

    prompt = EVAL_PROMPT.format(synthesis_a=synthesis_a, synthesis_b=synthesis_b)

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 1024,
    }).encode()

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/axiotic/consensus",
        },
    )

    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())

    content = data["choices"][0]["message"]["content"]
    # Strip markdown code fences if present
    content = re.sub(r'^```(?:json)?\s*', '', content.strip())
    content = re.sub(r'\s*```$', '', content.strip())
    return json.loads(content)


def parse_eval_response(response: dict) -> list[Judgement]:
    """Parse evaluator JSON response into Judgement list."""
    judgements = []
    for dim in DIMENSIONS:
        entry = response.get(dim, {})
        winner = entry.get("winner", "tie").upper()
        if winner not in ("A", "B", "TIE"):
            winner = "TIE"
        judgements.append(Judgement(
            dimension=dim,
            winner=winner if winner != "TIE" else "tie",
            justification=entry.get("justification", ""),
        ))
    return judgements

# ---------------------------------------------------------------------------
# Elo computation
# ---------------------------------------------------------------------------

def elo_update(ra: float, rb: float, outcome: str, k: float = 32.0) -> tuple[float, float]:
    """Standard Elo update. outcome: 'A', 'B', or 'tie'."""
    ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
    eb = 1.0 - ea
    if outcome == "A":
        sa, sb = 1.0, 0.0
    elif outcome == "B":
        sa, sb = 0.0, 1.0
    else:
        sa, sb = 0.5, 0.5
    return ra + k * (sa - ea), rb + k * (sb - eb)


def compute_elo(results: list[PairResult], dimension: str = "overall") -> dict[str, float]:
    """Compute Elo ratings from pairwise results for a given dimension."""
    ratings = defaultdict(lambda: 1500.0)
    for r in results:
        j = next((j for j in r.judgements if j.dimension == dimension), None)
        if not j:
            continue
        # Map back from A/B to actual strategies
        if j.winner == "A":
            winner_strategy = r.actual_a
        elif j.winner == "B":
            winner_strategy = r.actual_b
        else:
            winner_strategy = "tie"

        ra, rb = ratings[r.actual_a], ratings[r.actual_b]
        if winner_strategy == r.actual_a:
            outcome = "A"
        elif winner_strategy == r.actual_b:
            outcome = "B"
        else:
            outcome = "tie"
        ratings[r.actual_a], ratings[r.actual_b] = elo_update(ra, rb, outcome)
    return dict(ratings)


def bootstrap_confidence(results: list[PairResult], dimension: str = "overall",
                         n_bootstrap: int = 1000) -> dict[str, tuple[float, float, float]]:
    """Bootstrap confidence intervals for Elo ratings. Returns {strategy: (lo, mean, hi)}."""
    all_ratings = defaultdict(list)
    for _ in range(n_bootstrap):
        sample = random.choices(results, k=len(results))
        ratings = compute_elo(sample, dimension)
        for s, r in ratings.items():
            all_ratings[s].append(r)

    ci = {}
    for s, rs in all_ratings.items():
        rs.sort()
        lo = rs[int(0.025 * len(rs))]
        hi = rs[int(0.975 * len(rs))]
        mean = sum(rs) / len(rs)
        ci[s] = (lo, mean, hi)
    return ci

# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_leaderboard(ci: dict[str, tuple[float, float, float]]):
    """Print leaderboard to stdout."""
    ranked = sorted(ci.items(), key=lambda x: -x[1][1])
    print(f"\n{'Strategy':<30} {'Elo':>8} {'95% CI':>20}")
    print("-" * 62)
    for strategy, (lo, mean, hi) in ranked:
        print(f"{strategy:<30} {mean:>8.1f} [{lo:>7.1f} — {hi:>7.1f}]")
    print()


def write_report(results: list[PairResult], all_ci: dict[str, dict], output_dir: Path):
    """Write detailed markdown report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y-%m-%d")
    path = output_dir / f"elo_eval_{date_str}.md"

    lines = [f"# Elo Evaluation Report — {date_str}\n"]

    # Overall leaderboard
    lines.append("## Overall Leaderboard\n")
    ci = all_ci.get("overall", {})
    ranked = sorted(ci.items(), key=lambda x: -x[1][1])
    lines.append(f"| {'Strategy':<30} | {'Elo':>8} | {'95% CI':>20} |")
    lines.append(f"|{'-'*32}|{'-'*10}|{'-'*22}|")
    for strategy, (lo, mean, hi) in ranked:
        lines.append(f"| {strategy:<30} | {mean:>8.1f} | [{lo:>7.1f} — {hi:>7.1f}] |")
    lines.append("")

    # Per-dimension breakdown
    lines.append("## Per-Dimension Ratings\n")
    for dim in DIMENSIONS:
        if dim == "overall":
            continue
        ci = all_ci.get(dim, {})
        if not ci:
            continue
        ranked = sorted(ci.items(), key=lambda x: -x[1][1])
        lines.append(f"### {dim.replace('_', ' ').title()}\n")
        lines.append(f"| {'Strategy':<30} | {'Elo':>8} | {'95% CI':>20} |")
        lines.append(f"|{'-'*32}|{'-'*10}|{'-'*22}|")
        for strategy, (lo, mean, hi) in ranked:
            lines.append(f"| {strategy:<30} | {mean:>8.1f} | [{lo:>7.1f} — {hi:>7.1f}] |")
        lines.append("")

    # Per-fixture pairwise results
    lines.append("## Pairwise Results by Fixture\n")
    by_fixture = defaultdict(list)
    for r in results:
        by_fixture[r.fixture].append(r)

    for fixture, fixture_results in sorted(by_fixture.items()):
        lines.append(f"### {fixture}\n")
        for r in fixture_results:
            lines.append(f"**{r.actual_a}** vs **{r.actual_b}**\n")
            for j in r.judgements:
                winner_name = r.actual_a if j.winner == "A" else (r.actual_b if j.winner == "B" else "tie")
                lines.append(f"- {j.dimension}: **{winner_name}** — {j.justification}")
            lines.append("")

    path.write_text("\n".join(lines))
    print(f"Report written to {path}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Elo pairwise evaluation of synthesis outputs")
    parser.add_argument("dirs", nargs="+", help="Directories containing synthesis.yaml")
    parser.add_argument("--evaluator-model", default="google/gemini-3-flash-preview",
                        help="OpenRouter model for evaluation")
    parser.add_argument("--dry-run", action="store_true", help="Load and parse only, no LLM calls")
    parser.add_argument("--output-dir", default="experiments", help="Output directory for reports")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--k-factor", type=float, default=32.0, help="Elo K-factor")
    parser.add_argument("--bootstrap-n", type=int, default=1000, help="Bootstrap iterations")
    args = parser.parse_args()

    random.seed(args.seed)

    # Discover and group
    groups = group_by_fixture(args.dirs)
    if not groups:
        print("No valid synthesis directories found.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(groups)} fixture(s):")
    total_pairs = 0
    for fixture, strategies in sorted(groups.items()):
        n_pairs = len(list(combinations(strategies.keys(), 2)))
        total_pairs += n_pairs
        print(f"  {fixture}: {list(strategies.keys())} ({n_pairs} pairs)")

    if args.dry_run:
        print(f"\n--- Dry run: loading syntheses ---\n")
        for fixture, strategies in sorted(groups.items()):
            for strategy, dir_path in sorted(strategies.items()):
                synth = load_synthesis(dir_path)
                n_claims = len(synth.get("claims", []))
                n_minority = len(synth.get("minority_reports", []))
                total_sources = sum(len(c.get("sources", [])) for c in synth.get("claims", []))
                print(f"  {fixture}/{strategy}: {n_claims} claims, {total_sources} sources, {n_minority} minority reports")
        print(f"\nTotal pairwise comparisons: {total_pairs}")
        print("Dry run complete. Use without --dry-run to run evaluation.")
        return

    # Run pairwise evaluations
    results = []
    for fixture, strategies in sorted(groups.items()):
        strategy_names = sorted(strategies.keys())
        for sa, sb in combinations(strategy_names, 2):
            # Randomise presentation order
            if random.random() < 0.5:
                shown_a, shown_b = sa, sb
            else:
                shown_a, shown_b = sb, sa

            print(f"Evaluating {fixture}: {shown_a} vs {shown_b}...", end=" ", flush=True)

            synth_a = load_synthesis(strategies[shown_a])
            synth_b = load_synthesis(strategies[shown_b])
            text_a = synthesis_to_text(synth_a)
            text_b = synthesis_to_text(synth_b)

            try:
                response = call_evaluator(text_a, text_b, args.evaluator_model)
                judgements = parse_eval_response(response)
            except Exception as e:
                print(f"ERROR: {e}")
                continue

            overall = next((j for j in judgements if j.dimension == "overall"), None)
            if overall:
                winner_name = shown_a if overall.winner == "A" else (shown_b if overall.winner == "B" else "tie")
                print(f"→ {winner_name}")
            else:
                print("→ (no overall judgement)")

            results.append(PairResult(
                fixture=fixture,
                strategy_a=sa,
                strategy_b=sb,
                actual_a=shown_a,
                actual_b=shown_b,
                judgements=judgements,
            ))

    if not results:
        print("No results collected.", file=sys.stderr)
        sys.exit(1)

    # Compute Elo for each dimension
    all_ci = {}
    for dim in DIMENSIONS:
        all_ci[dim] = bootstrap_confidence(results, dim, args.bootstrap_n)

    # Print overall leaderboard
    print_leaderboard(all_ci["overall"])

    # Write report
    write_report(results, all_ci, Path(args.output_dir))


if __name__ == "__main__":
    main()
