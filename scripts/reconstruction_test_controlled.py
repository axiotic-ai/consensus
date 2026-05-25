#!/usr/bin/env python3
"""Claim-count-controlled reconstruction test.

Samples 6 claims from TTD synthesis (matching Committee output size)
and runs reconstruction. 3 random samples per fixture for variance.
"""

import json
import os
import sys
import random
import re
import time
import urllib.request
import urllib.error
from pathlib import Path
import yaml

REPO = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO / "tests" / "fixtures" / "experts"
ARTEFACTS_DIR = REPO / "artefacts"

FIXTURES = [
    "autonomous_weapons",
    "deep_sea_mining",
    "geoengineering",
    "ai_education",
    "antibiotic_resistance",
]

SAMPLE_SIZE = 6
REPLICATES = 3
SEEDS = [42, 137, 256]

MODEL = "google/gemini-3-flash-preview"
API_URL = "https://openrouter.ai/api/v1/chat/completions"
API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not API_KEY:
    sys.exit("OPENROUTER_API_KEY is not set. Export your OpenRouter API key before running this script.")


def llm_call(prompt: str) -> str:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 1000,
    }).encode()
    req = urllib.request.Request(
        API_URL, data=body,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://axiotic.com",
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
                return data["choices"][0]["message"]["content"]
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                raise


def parse_json_response(text: str) -> dict:
    m = re.search(r'\{[^{}]*"fidelity"[^{}]*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    return {"claim_ids": [], "fidelity": "PARSE_ERROR", "explanation": text[:200]}


def run_fixture_sample(fixture: str, seed: int) -> dict:
    responses_path = FIXTURES_DIR / f"{fixture}_q1" / "all_responses.yaml"
    synthesis_path = ARTEFACTS_DIR / f"h2h_v2_{fixture}_q1_ttd" / "synthesis.yaml"

    with open(responses_path) as f:
        responses = yaml.safe_load(f)
    with open(synthesis_path) as f:
        synthesis = yaml.safe_load(f)

    claims = synthesis.get("claims", [])
    rng = random.Random(seed)
    sampled = rng.sample(claims, min(SAMPLE_SIZE, len(claims)))
    sampled_ids = [c["claim_id"] for c in sampled]

    synthesis_excerpt = yaml.dump({"claims": sampled}, default_flow_style=False, width=120)

    results = []
    for expert in responses:
        expert_id = expert["expert_id"]
        response_text = expert["response"]

        prompt = f"""You are an expert who contributed to a panel discussion. Here is what you originally said:

<your_response>
{response_text}
</your_response>

Here is the final synthesis produced from all panel contributions:

<synthesis>
{synthesis_excerpt}
</synthesis>

Questions:
1. Can you identify where your position appears in the synthesis? Quote the specific claim(s) that reflect your view.
2. Is your position accurately represented, or has it been distorted/compressed?
3. Rate your representation fidelity: FAITHFUL / PARTIAL / DISTORTED / ABSENT

Respond in JSON: {{"claim_ids": [...], "fidelity": "FAITHFUL|PARTIAL|DISTORTED|ABSENT", "explanation": "..."}}"""

        print(f"  {fixture}/seed={seed}/{expert_id}...", end=" ", flush=True)
        raw = llm_call(prompt)
        parsed = parse_json_response(raw)
        parsed["expert_id"] = expert_id
        results.append(parsed)
        print(parsed.get("fidelity", "?"))
        time.sleep(0.3)

    counts = {"FAITHFUL": 0, "PARTIAL": 0, "DISTORTED": 0, "ABSENT": 0, "PARSE_ERROR": 0}
    for r in results:
        f = r.get("fidelity", "PARSE_ERROR")
        counts[f] = counts.get(f, 0) + 1

    return {
        "seed": seed,
        "sampled_claim_ids": sampled_ids,
        "experts": results,
        "summary": counts,
        "total": len(results),
    }


def main():
    if not API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set")
        return

    all_results = {}
    for fixture in FIXTURES:
        print(f"\n=== {fixture} ===")
        all_results[fixture] = {"replicates": []}
        for i, seed in enumerate(SEEDS):
            print(f"\n--- Replicate {i+1} (seed={seed}) ---")
            result = run_fixture_sample(fixture, seed)
            all_results[fixture]["replicates"].append(result)

    # Aggregate
    print("\n\n=== AGGREGATE RESULTS ===")
    grand_total = {"FAITHFUL": 0, "PARTIAL": 0, "DISTORTED": 0, "ABSENT": 0, "PARSE_ERROR": 0}
    for fixture, data in all_results.items():
        fixture_totals = {"FAITHFUL": 0, "PARTIAL": 0, "DISTORTED": 0, "ABSENT": 0}
        fixture_n = 0
        for rep in data["replicates"]:
            for k in fixture_totals:
                fixture_totals[k] += rep["summary"].get(k, 0)
            fixture_n += rep["total"]
        rates = {k: f"{v}/{fixture_n} ({100*v/fixture_n:.0f}%)" for k, v in fixture_totals.items()}
        print(f"  {fixture}: F={rates['FAITHFUL']} P={rates['PARTIAL']} D={rates['DISTORTED']} A={rates['ABSENT']}")
        for k in grand_total:
            grand_total[k] += fixture_totals.get(k, 0)
        data["aggregate"] = fixture_totals
        data["aggregate_n"] = fixture_n

    total_n = sum(d["aggregate_n"] for d in all_results.values())
    print(f"\n  GRAND TOTAL (N={total_n}):")
    for k, v in grand_total.items():
        if v > 0:
            print(f"    {k}: {v}/{total_n} ({100*v/total_n:.1f}%)")

    out_path = ARTEFACTS_DIR / "reconstruction_test_controlled_results.yaml"
    with open(out_path, "w") as f:
        yaml.dump(all_results, f, default_flow_style=False, width=120)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
