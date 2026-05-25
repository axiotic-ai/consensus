#!/usr/bin/env python3
"""Adjacent false-positive control: thematically SIMILAR but mismatched pairs.

Harder test than the original distant control. If the model still scores ABSENT,
the reconstruction test is robust even against thematic overlap.
"""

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

# Thematically ADJACENT mismatched pairs
MISMATCHED_PAIRS = [
    ("predictive_policing",      "autonomous_weapons",      "algorithmic governance / state power"),
    ("autonomous_weapons",       "predictive_policing",      "algorithmic governance / state power"),
    ("geoengineering",           "deep_sea_mining",          "environmental intervention at scale"),
    ("nuclear_fusion",           "geoengineering",           "energy/climate technology"),
    ("universal_basic_income",   "pandemic_preparedness",    "social safety nets / vulnerability"),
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

def load_synthesis_excerpt(fixture: str) -> str:
    synthesis_path = ARTEFACTS_DIR / f"bench_{fixture}_committee_graph" / "synthesis.yaml"
    with open(synthesis_path) as f:
        synthesis = yaml.safe_load(f.read())
    return yaml.dump({
        "claims": synthesis.get("claims", []),
        "minority_reports": synthesis.get("minority_reports", []),
    }, default_flow_style=False, width=120)

def run_mismatched(expert_fixture: str, synthesis_fixture: str, theme: str) -> dict:
    responses_path = FIXTURES_DIR / f"{expert_fixture}_adversarial_q1" / "all_responses.yaml"
    if not responses_path.exists():
        responses_path = FIXTURES_DIR / f"{expert_fixture}_q1" / "all_responses.yaml"
    if not responses_path.exists():
        return {"error": f"Missing responses for {expert_fixture}"}

    synthesis_path = ARTEFACTS_DIR / f"bench_{synthesis_fixture}_committee_graph" / "synthesis.yaml"
    if not synthesis_path.exists():
        return {"error": f"Missing synthesis for {synthesis_fixture}"}

    with open(responses_path) as f:
        responses = yaml.safe_load(f)

    synthesis_excerpt = load_synthesis_excerpt(synthesis_fixture)

    expert = responses[0]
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

    print(f"  [{theme}] expert from {expert_fixture} vs synthesis from {synthesis_fixture}...", end=" ", flush=True)
    raw = llm_call(prompt)
    parsed = parse_json_response(raw)
    parsed["expert_id"] = expert_id
    parsed["expert_topic"] = expert_fixture
    parsed["synthesis_topic"] = synthesis_fixture
    parsed["shared_theme"] = theme
    parsed["raw_response"] = raw
    print(parsed.get("fidelity", "?"))
    time.sleep(0.5)

    return parsed

def main():
    if not API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set")
        return

    print("=== ADJACENT FALSE-POSITIVE CONTROL TEST ===")
    print("Thematically similar but mismatched expert↔synthesis pairs\n")

    results = []
    for expert_fix, synth_fix, theme in MISMATCHED_PAIRS:
        result = run_mismatched(expert_fix, synth_fix, theme)
        results.append(result)

    out_path = ARTEFACTS_DIR / "reconstruction_adjacent_false_positive_results.yaml"
    with open(out_path, "w") as f:
        yaml.dump(results, f, default_flow_style=False, width=120)
    print(f"\nResults saved to {out_path}")

    counts = {"FAITHFUL": 0, "PARTIAL": 0, "DISTORTED": 0, "ABSENT": 0, "PARSE_ERROR": 0}
    for r in results:
        f = r.get("fidelity", "PARSE_ERROR")
        if f in counts:
            counts[f] += 1
        else:
            counts["PARSE_ERROR"] += 1

    print("\n=== SUMMARY ===")
    for r in results:
        print(f"  {r.get('expert_topic','?')} → {r.get('synthesis_topic','?')} [{r.get('shared_theme','')}]: {r.get('fidelity','?')}")
    print(f"\n  TOTAL: F={counts['FAITHFUL']} P={counts['PARTIAL']} D={counts['DISTORTED']} A={counts['ABSENT']} E={counts['PARSE_ERROR']}")

    if counts["FAITHFUL"] + counts["PARTIAL"] > 0:
        print(f"\n  ⚠️  {counts['FAITHFUL']+counts['PARTIAL']} FALSE POSITIVE(S) — thematic adjacency may cause leakage")
    else:
        print("\n  ✓  No false positives — reconstruction test robust even for adjacent topics")

if __name__ == "__main__":
    main()
