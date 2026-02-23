#!/usr/bin/env python3
"""Generate synthetic expert panel fixtures for Shapley ablation experiments.

Uses Anthropic API (Claude Sonnet 4.5) to generate diverse expert panels with
genuine disagreement, matching the exact YAML format of existing fixtures.

Usage:
    python scripts/generate_shapley_fixtures.py --fixture sperm_count_decline_q1 \
        --question "What is the most likely mechanism..." --category science

    python scripts/generate_shapley_fixtures.py --batch phase1

Requires ANTHROPIC_API_KEY environment variable.
"""

import argparse
import os
import sys
import time
import textwrap
from pathlib import Path

try:
    import anthropic
except ImportError:
    print("pip install anthropic", file=sys.stderr)
    sys.exit(1)

try:
    import yaml
except ImportError:
    print("pip install pyyaml", file=sys.stderr)
    sys.exit(1)

FIXTURES_DIR = Path(__file__).parent.parent / "tests" / "fixtures" / "experts"
NUM_EXPERTS = 8
MODEL = "claude-sonnet-4-5-20250514"

# Phase 1 fixtures
PHASE1 = [
    {
        "fixture": "sperm_count_decline_q1",
        "question": "What is the most likely mechanism for the observed decline in male sperm counts across industrialised nations?",
        "category": "science",
    },
    {
        "fixture": "age_verification_q1",
        "question": "Should social media platforms be required to verify user ages before granting account access?",
        "category": "policy",
    },
    {
        "fixture": "gain_of_function_q1",
        "question": "To what extent does gain-of-function virology research pose a net risk versus benefit to pandemic preparedness?",
        "category": "science",
    },
    {
        "fixture": "autonomous_weapons_q1",
        "question": "What regulatory framework should govern autonomous weapon systems under international humanitarian law?",
        "category": "policy",
    },
    {
        "fixture": "cbdc_displacement_q1",
        "question": "Will central bank digital currencies displace commercial banking intermediation within 20 years?",
        "category": "economics",
    },
    {
        "fixture": "ai_personhood_q1",
        "question": "Should AI systems be granted limited legal personhood for liability purposes?",
        "category": "ethics",
    },
    {
        "fixture": "replication_crisis_q1",
        "question": "Is the replication crisis in psychology primarily a methodological or incentive-structure problem?",
        "category": "science",
    },
    {
        "fixture": "algorithmic_transparency_q1",
        "question": "Should governments mandate algorithmic transparency for public-sector decision-making systems?",
        "category": "policy",
    },
]


def generate_personas_prompt(question: str, question_id: str, category: str) -> str:
    return textwrap.dedent(f"""\
    You are generating a synthetic expert panel for a Delphi-style deliberation experiment.

    Question ID: {question_id}
    Category: {category}
    Question: {question}

    Generate exactly 8 expert personas for this panel. Output valid YAML (a list of 8 mappings).

    CRITICAL REQUIREMENTS:
    - At least 2 experts must hold CONTRARIAN positions (they will disagree with the mainstream view)
    - Experts must span diverse disciplines, geographies, career stages, and institutional types
    - Each persona must have a distinct analytical lens that produces genuinely different conclusions
    - Include at least one industry practitioner, one academic, one policy/legal expert, and one from the Global South

    For each expert, provide exactly these fields (match this format precisely):
    - expert_id: expert_01 through expert_08
    - name: Full name (fictional but plausible, culturally diverse)
    - title: Professional title
    - institution: Institution name with type in parentheses
    - years_experience: integer
    - field: Area of expertise
    - persona: 1-2 paragraph character description (communication style, temperament, quirks)
    - perspective: 2-3 paragraph description of their analytical lens, what they focus on, and their blind spots

    Output ONLY the YAML list, no markdown fences, no commentary.
    """)


def generate_responses_prompt(question: str, question_id: str, personas_yaml: str) -> str:
    return textwrap.dedent(f"""\
    You are generating expert responses for a Delphi-style deliberation experiment.

    Question ID: {question_id}
    Question: {question}

    Here are the 8 expert personas:

    {personas_yaml}

    Generate a response from EACH expert. Each response must:
    - Be 3-5 substantial paragraphs (each paragraph 4-8 sentences)
    - Reflect that expert's specific perspective, blind spots, and communication style
    - Include specific evidence claims, frameworks, or data references (can be plausible but fictional)
    - Take a clear position (not wishy-washy "on one hand / on the other hand")

    CRITICAL: At least 2 experts must take CONTRARIAN positions that disagree with the majority.
    The disagreement must be substantive (different conclusions), not just stylistic.

    Output valid YAML as a list of 8 mappings, each with exactly these fields:
    - expert_id: expert_01 through expert_08
    - question_id: {question_id}
    - response: the full response text (use YAML block scalar style)

    Output ONLY the YAML list, no markdown fences, no commentary.
    """)


def call_anthropic(prompt: str, max_tokens: int = 16000) -> str:
    client = anthropic.Anthropic()
    message = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def yaml_dump_str(data) -> str:
    """Dump YAML with block scalars for long strings."""
    class BlockDumper(yaml.Dumper):
        pass

    def str_representer(dumper, data):
        if "\n" in data or len(data) > 120:
            return dumper.represent_scalar("tag:yaml.org,2002:str", data, style='"')
        return dumper.represent_scalar("tag:yaml.org,2002:str", data)

    BlockDumper.add_representer(str, str_representer)
    return yaml.dump(data, Dumper=BlockDumper, default_flow_style=False, allow_unicode=True, width=120)


def generate_fixture(fixture_name: str, question: str, category: str) -> dict:
    """Generate a complete fixture. Returns dict with status info."""
    out_dir = FIXTURES_DIR / fixture_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "responses").mkdir(exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Generating: {fixture_name}")
    print(f"Question: {question[:80]}...")
    print(f"Category: {category}")
    print(f"{'='*60}")

    # 1. Generate personas
    print("  [1/3] Generating personas...")
    personas_text = call_anthropic(
        generate_personas_prompt(question, fixture_name, category),
        max_tokens=8000,
    )
    # Strip markdown fences if present
    personas_text = personas_text.strip()
    if personas_text.startswith("```"):
        personas_text = "\n".join(personas_text.split("\n")[1:])
    if personas_text.endswith("```"):
        personas_text = "\n".join(personas_text.split("\n")[:-1])

    personas = yaml.safe_load(personas_text)
    assert len(personas) == NUM_EXPERTS, f"Expected {NUM_EXPERTS} personas, got {len(personas)}"

    # Write personas.yaml
    with open(out_dir / "personas.yaml", "w") as f:
        f.write(yaml_dump_str(personas))
    print(f"    -> {out_dir / 'personas.yaml'}")

    # 2. Generate responses
    print("  [2/3] Generating responses...")
    responses_text = call_anthropic(
        generate_responses_prompt(question, fixture_name, personas_text),
        max_tokens=16000,
    )
    responses_text = responses_text.strip()
    if responses_text.startswith("```"):
        responses_text = "\n".join(responses_text.split("\n")[1:])
    if responses_text.endswith("```"):
        responses_text = "\n".join(responses_text.split("\n")[:-1])

    responses = yaml.safe_load(responses_text)
    assert len(responses) == NUM_EXPERTS, f"Expected {NUM_EXPERTS} responses, got {len(responses)}"

    # 3. Write all files
    print("  [3/3] Writing fixture files...")

    # question.yaml
    question_data = {
        "question_id": fixture_name,
        "question": question,
        "num_experts": NUM_EXPERTS,
    }
    with open(out_dir / "question.yaml", "w") as f:
        f.write(yaml_dump_str(question_data))

    # all_responses.yaml
    with open(out_dir / "all_responses.yaml", "w") as f:
        f.write(yaml_dump_str(responses))

    # individual response files
    for resp in responses:
        eid = resp["expert_id"]
        num = eid.split("_")[-1]
        fname = f"expert_{num}.yaml"
        with open(out_dir / "responses" / fname, "w") as f:
            f.write(yaml_dump_str(resp))

    print(f"  ✓ Complete: {out_dir}")
    return {"fixture": fixture_name, "status": "ok", "path": str(out_dir)}


def main():
    parser = argparse.ArgumentParser(description="Generate Shapley ablation fixtures")
    parser.add_argument("--fixture", help="Fixture name (e.g. sperm_count_decline_q1)")
    parser.add_argument("--question", help="Question text")
    parser.add_argument("--category", help="Topic category")
    parser.add_argument("--batch", choices=["phase1"], help="Generate a batch of fixtures")
    parser.add_argument("--delay", type=int, default=3, help="Delay between fixtures (seconds)")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    if args.batch == "phase1":
        fixtures = PHASE1
    elif args.fixture and args.question and args.category:
        fixtures = [{"fixture": args.fixture, "question": args.question, "category": args.category}]
    else:
        parser.error("Provide --batch phase1 OR --fixture/--question/--category")
        return

    results = []
    for i, spec in enumerate(fixtures):
        try:
            result = generate_fixture(spec["fixture"], spec["question"], spec["category"])
            results.append(result)
        except Exception as e:
            print(f"  ✗ ERROR: {e}", file=sys.stderr)
            results.append({"fixture": spec["fixture"], "status": f"error: {e}"})

        if i < len(fixtures) - 1:
            print(f"  (waiting {args.delay}s before next fixture...)")
            time.sleep(args.delay)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for r in results:
        status = "✓" if r["status"] == "ok" else "✗"
        print(f"  {status} {r['fixture']}: {r['status']}")


if __name__ == "__main__":
    main()
