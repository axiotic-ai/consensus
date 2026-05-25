#!/usr/bin/env python3
"""Reconstruction test: can each expert recognise their position in the synthesis?"""

import json
import os
import sys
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
    "autonomous_weapons", "biodiversity_loss", "deep_sea_mining",
    "gain_of_function", "geoengineering", "neurotechnology_regulation",
    "nuclear_fusion", "pandemic_preparedness", "predictive_policing",
    "universal_basic_income",
]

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
        API_URL,
        data=body,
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
    # Try to extract JSON from response
    m = re.search(r'\{[^{}]*"fidelity"[^{}]*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    # More lenient: find any JSON block
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # Last resort
    return {"claim_ids": [], "fidelity": "PARSE_ERROR", "explanation": text[:200]}

def run_fixture(fixture: str) -> dict:
    responses_path = FIXTURES_DIR / f"{fixture}_adversarial_q1" / "all_responses.yaml"
    synthesis_path = ARTEFACTS_DIR / f"bench_{fixture}_committee_graph" / "synthesis.yaml"

    if not responses_path.exists():
        return {"error": f"Missing {responses_path}"}
    if not synthesis_path.exists():
        return {"error": f"Missing {synthesis_path}"}

    with open(responses_path) as f:
        responses = yaml.safe_load(f)
    with open(synthesis_path) as f:
        synthesis_raw = f.read()
    
    # Extract just claims and minority_reports for prompt
    synthesis = yaml.safe_load(synthesis_raw)
    synthesis_excerpt = yaml.dump({
        "claims": synthesis.get("claims", []),
        "minority_reports": synthesis.get("minority_reports", []),
    }, default_flow_style=False, width=120)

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
1. Can you identify where your position appears in the synthesis? Quote the specific claim(s) or minority report(s) that reflect your view.
2. Is your position accurately represented, or has it been distorted/compressed?
3. Rate your representation fidelity: FAITHFUL / PARTIAL / DISTORTED / ABSENT

Respond in JSON: {{"claim_ids": [...], "fidelity": "FAITHFUL|PARTIAL|DISTORTED|ABSENT", "explanation": "..."}}"""

        print(f"  {fixture}/{expert_id}...", end=" ", flush=True)
        raw = llm_call(prompt)
        parsed = parse_json_response(raw)
        parsed["expert_id"] = expert_id
        results.append(parsed)
        print(parsed.get("fidelity", "?"))
        time.sleep(0.3)  # rate limit courtesy

    # Aggregate
    counts = {"FAITHFUL": 0, "PARTIAL": 0, "DISTORTED": 0, "ABSENT": 0, "PARSE_ERROR": 0}
    for r in results:
        f = r.get("fidelity", "PARSE_ERROR")
        if f in counts:
            counts[f] += 1
        else:
            counts["PARSE_ERROR"] += 1

    return {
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
        all_results[fixture] = run_fixture(fixture)

    # Save results
    out_path = ARTEFACTS_DIR / "reconstruction_test_results.yaml"
    with open(out_path, "w") as f:
        yaml.dump(all_results, f, default_flow_style=False, width=120)
    print(f"\nResults saved to {out_path}")

    # Print summary
    print("\n=== SUMMARY ===")
    totals = {"FAITHFUL": 0, "PARTIAL": 0, "DISTORTED": 0, "ABSENT": 0, "PARSE_ERROR": 0}
    for fixture, data in all_results.items():
        if "error" in data:
            print(f"  {fixture}: ERROR - {data['error']}")
            continue
        s = data["summary"]
        print(f"  {fixture}: F={s['FAITHFUL']} P={s['PARTIAL']} D={s['DISTORTED']} A={s['ABSENT']}")
        for k in totals:
            totals[k] += s.get(k, 0)
    print(f"\n  TOTAL: F={totals['FAITHFUL']} P={totals['PARTIAL']} D={totals['DISTORTED']} A={totals['ABSENT']} E={totals['PARSE_ERROR']}")

if __name__ == "__main__":
    main()
