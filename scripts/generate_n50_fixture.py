#!/usr/bin/env python3
"""Generate N=50 expert fixture with parallel LLM calls (stdlib only)."""

import concurrent.futures
import json
import logging
import os
import random
import re
import ssl
import time
import urllib.request
from pathlib import Path
from typing import Any

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from consensus.config import LLMConfig

API_URL = "https://openrouter.ai/api/v1/chat/completions"
API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not API_KEY:
    sys.exit("OPENROUTER_API_KEY is not set. Export your OpenRouter API key before running this script.")
MODEL = LLMConfig.from_env().model

QUESTION = "Should governments mandate AI impact assessments for all public-sector AI deployments?"
QUESTION_ID = "policy_ai_impact_q1"
NUM_EXPERTS = 50
OUTPUT_DIR = Path("tests/fixtures/experts/policy_governance_50exp_q1")
MAX_WORKERS = 10

MAJOR_ARCANA = [
    "The Fool", "The Magician", "The High Priestess", "The Empress", "The Emperor",
    "The Hierophant", "The Lovers", "The Chariot", "Strength", "The Hermit",
    "Wheel of Fortune", "Justice", "The Hanged Man", "Death", "Temperance",
    "The Devil", "The Tower", "The Star", "The Moon", "The Sun", "Judgement", "The World"
]
MINOR_ARCANA = [
    f"{rank} of {suit}" 
    for suit in ["Wands", "Cups", "Swords", "Pentacles"]
    for rank in ["Ace", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Page", "Knight", "Queen", "King"]
]
ALL_CARDS = MAJOR_ARCANA + MINOR_ARCANA

EXPERTISE_POOLS = [
    # Policy/governance cluster (~15 experts)
    "Public Policy and AI Governance", "Digital Government Strategy", "Regulatory Policy",
    "Public Administration", "Parliamentary Governance", "International AI Policy",
    "Government Procurement", "Public Sector Innovation",
    # Tech cluster (~10 experts)
    "AI/ML Engineering", "Computer Science", "Cybersecurity",
    "Software Systems Architecture", "Data Science", "AI Safety Research",
    # Legal cluster (~8 experts)
    "Constitutional and Administrative Law", "Data Protection Law", "Human Rights Law",
    "Intellectual Property Law", "Regulatory Compliance",
    # Ethics/social cluster (~8 experts)
    "AI Ethics", "Philosophy of Technology", "Social Justice",
    "Disability Rights Advocacy", "Civil Liberties",
    # Economics cluster (~5 experts)
    "Public Finance Economics", "Innovation Economics", "Labour Economics",
    "Behavioural Economics", "Development Economics",
    # Domain experts (~4 experts)
    "Health Policy", "Education Technology", "Environmental Policy",
    "Criminal Justice Reform",
]

# Assign expertise areas to ensure diversity
EXPERT_EXPERTISE = []
rng = random.Random(42)
pool = EXPERTISE_POOLS.copy()
while len(EXPERT_EXPERTISE) < NUM_EXPERTS:
    rng.shuffle(pool)
    EXPERT_EXPERTISE.extend(pool[:NUM_EXPERTS - len(EXPERT_EXPERTISE)])

# Pre-define minority position seeds (experts who will hold minority views)
MINORITY_GROUPS = {
    # Group A: AI assessments are counterproductive/harmful (3-4 experts)
    "anti_mandate": [5, 18, 33, 47],
    # Group B: voluntary industry self-regulation is better (3 experts)
    "self_regulation": [11, 29, 42],
    # Group C: assessments should only apply to high-risk, not all (4 experts)
    "risk_tiered_only": [8, 22, 37, 44],
    # Group D: radical position - ban public-sector AI entirely (2 experts)
    "ban_ai": [15, 40],
}

MINORITY_PROMPTS = {
    "anti_mandate": "You are SKEPTICAL of mandatory AI impact assessments. You believe they create bureaucratic burden, stifle innovation, and give a false sense of security. Mandatory assessments become tick-box exercises. You advocate for alternative approaches.",
    "self_regulation": "You believe INDUSTRY SELF-REGULATION is superior to government mandates. You think the private sector understands AI better and can develop more effective, adaptive assessment frameworks than government bureaucracies.",
    "risk_tiered_only": "You believe assessments should ONLY apply to high-risk AI systems, not ALL public-sector AI. Mandating assessments for every AI deployment is disproportionate, wasteful, and will slow down beneficial low-risk applications.",
    "ban_ai": "You believe public-sector AI should be subject to a MORATORIUM until proper governance frameworks exist. Impact assessments are insufficient — the technology is too immature and the risks to citizens too great for any deployment.",
}


def call_llm(prompt: str, temperature: float = 0.9, max_tokens: int = 4096) -> str:
    """Call OpenRouter API (synchronous)."""
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()
    
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    
    ctx = ssl.create_default_context()
    
    for attempt in range(3):
        try:
            req = urllib.request.Request(API_URL, data=payload, headers=headers)
            with urllib.request.urlopen(req, timeout=180, context=ctx) as resp:
                data = json.loads(resp.read())
                return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 2 ** attempt * 5
                logger.warning("Rate limited, waiting %ds", wait)
                time.sleep(wait)
                continue
            raise
        except Exception as e:
            if attempt < 2:
                logger.warning("Attempt %d failed: %s", attempt + 1, e)
                time.sleep(2 ** attempt)
            else:
                raise
    raise RuntimeError("All retries exhausted")


def parse_yaml_from_response(content: str) -> dict:
    yaml_match = re.search(r"```yaml\s*(.*?)```", content, re.DOTALL)
    if yaml_match:
        yaml_content = yaml_match.group(1)
    else:
        yaml_content = content
    try:
        data = yaml.safe_load(yaml_content)
        if isinstance(data, dict):
            return data
    except yaml.YAMLError:
        pass
    return {}


def draw_three_cards(rng_local: random.Random) -> list[str]:
    cards = rng_local.sample(ALL_CARDS, 3)
    return [f"{c} (reversed)" if rng_local.random() < 0.3 else c for c in cards]


PERSONA_PROMPT = """You are creating a fictional expert persona for a Delphi consultation on: "{question}"

Use these three tarot cards to shape their worldview, concerns, and blind spots:
Cards: {cards}

The expert should have expertise in: {expertise}

Generate a coherent expert profile. Output as YAML with these exact fields:
```yaml
name: "Full name with title"
title: "Professional title"
institution: "Institution name"
years_experience: <int 12-30>
field: "Field of expertise"
formative_experiences:
  - "Experience 1 (2-3 sentences)"
  - "Experience 2 (2-3 sentences)"
  - "Experience 3 (2-3 sentences)"
persona: "2-3 sentences describing personality, communication style, and intellectual quirks"
perspective: "3-5 sentences describing worldview, approach, and blind spots informed by the tarot cards"
```

Make the persona realistic and grounded. Expert {expert_num} of {total}."""

RESPONSE_PROMPT = """You are {name}, {title} at {institution}. {years} years of experience in {field}.

Your personality: {persona}

Your perspective: {perspective}

Your formative experiences:
{experiences}

{minority_instruction}

You are responding to this policy consultation question:
"{question}"

Write a detailed, substantive response of 600-900 words. Write in first person, in your natural voice. Draw on expertise and formative experiences. Be specific with evidence and examples. Address both opportunities and risks. Take a clear position while acknowledging complexity.

Write flowing prose paragraphs only — NO bullet points, NO numbered lists, NO headers, NO markdown formatting. Write as you would in an actual expert consultation submission."""


def generate_persona(expert_num: int) -> dict:
    rng_local = random.Random(42 + expert_num)
    cards = draw_three_cards(rng_local)
    expertise = EXPERT_EXPERTISE[expert_num - 1]
    
    prompt = PERSONA_PROMPT.format(
        question=QUESTION, cards=", ".join(cards), expertise=expertise,
        expert_num=expert_num, total=NUM_EXPERTS,
    )
    
    content = call_llm(prompt, temperature=1.0, max_tokens=2048)
    persona = parse_yaml_from_response(content)
    
    return {
        "expert_id": f"expert_{expert_num:02d}",
        "name": persona.get("name", f"Dr. Expert {expert_num}"),
        "title": persona.get("title", "Senior Researcher"),
        "institution": persona.get("institution", "Research Institute"),
        "years_experience": persona.get("years_experience", 15),
        "field": persona.get("field", expertise),
        "tarot_draw": cards,
        "formative_experiences": persona.get("formative_experiences", ["Extensive research experience"]),
        "persona": persona.get("persona", "A thoughtful researcher."),
        "perspective": persona.get("perspective", "Evidence-based approach to policy."),
    }


def get_minority_instruction(expert_num: int) -> str:
    for group, members in MINORITY_GROUPS.items():
        if expert_num in members:
            return MINORITY_PROMPTS[group]
    return ""


def generate_response(persona: dict) -> dict:
    expert_num = int(persona["expert_id"].split("_")[1])
    experiences = "\n".join(f"- {exp}" for exp in persona.get("formative_experiences", []))
    minority_instruction = get_minority_instruction(expert_num)
    
    prompt = RESPONSE_PROMPT.format(
        name=persona["name"], title=persona["title"],
        institution=persona["institution"], years=persona["years_experience"],
        field=persona["field"], persona=persona.get("persona", ""),
        perspective=persona.get("perspective", ""),
        experiences=experiences, minority_instruction=minority_instruction,
        question=QUESTION,
    )
    
    content = call_llm(prompt, temperature=0.8, max_tokens=4096)
    
    return {
        "expert_id": persona["expert_id"],
        "question_id": QUESTION_ID,
        "response": content.strip(),
    }


def main():
    # Clean output dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Phase 1: Generate personas
    logger.info("Generating %d personas (max %d workers)...", NUM_EXPERTS, MAX_WORKERS)
    t0 = time.time()
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(generate_persona, i + 1): i + 1 for i in range(NUM_EXPERTS)}
        personas = [None] * NUM_EXPERTS
        for future in concurrent.futures.as_completed(futures):
            idx = futures[future] - 1
            try:
                personas[idx] = future.result()
                logger.info("Persona %d/%d done", idx + 1, NUM_EXPERTS)
            except Exception as e:
                logger.error("Persona %d failed: %s", idx + 1, e)
                personas[idx] = {
                    "expert_id": f"expert_{idx+1:02d}",
                    "name": f"Dr. Expert {idx+1}",
                    "title": "Senior Researcher",
                    "institution": "Research Institute",
                    "years_experience": 15,
                    "field": EXPERT_EXPERTISE[idx],
                    "tarot_draw": draw_three_cards(random.Random(42 + idx + 1)),
                    "formative_experiences": ["Research experience"],
                    "persona": "A thoughtful researcher.",
                    "perspective": "Evidence-based approach.",
                }
    
    logger.info("Personas generated in %.1fs", time.time() - t0)
    
    # Save personas
    with open(OUTPUT_DIR / "personas.yaml", "w") as f:
        yaml.dump(personas, f, default_flow_style=False, allow_unicode=True, sort_keys=False, width=100)
    
    with open(OUTPUT_DIR / "question.yaml", "w") as f:
        yaml.dump({"question_id": QUESTION_ID, "question": QUESTION, "num_experts": NUM_EXPERTS},
                   f, default_flow_style=False)
    
    logger.info("Saved personas to %s", OUTPUT_DIR)
    
    # Phase 2: Generate responses
    logger.info("Generating %d responses...", NUM_EXPERTS)
    t1 = time.time()
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(generate_response, p): p["expert_id"] for p in personas}
        responses = []
        for future in concurrent.futures.as_completed(futures):
            eid = futures[future]
            try:
                resp = future.result()
                responses.append(resp)
                logger.info("Response %s done (%d/%d)", eid, len(responses), NUM_EXPERTS)
            except Exception as e:
                logger.error("Response %s failed: %s", eid, e)
                expert_num = int(eid.split("_")[1])
                responses.append({
                    "expert_id": eid,
                    "question_id": QUESTION_ID,
                    "response": f"As an expert in {EXPERT_EXPERTISE[expert_num-1]}, I believe mandatory AI impact assessments represent an important governance mechanism for public-sector AI deployments.",
                })
    
    # Sort by expert_id
    responses.sort(key=lambda r: r["expert_id"])
    
    logger.info("Responses generated in %.1fs", time.time() - t1)
    
    # Save individual responses
    responses_dir = OUTPUT_DIR / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    for resp in responses:
        with open(responses_dir / f"{resp['expert_id']}.yaml", "w") as f:
            yaml.dump(resp, f, default_flow_style=False, allow_unicode=True, sort_keys=False, width=100)
    
    # Save combined
    with open(OUTPUT_DIR / "all_responses.yaml", "w") as f:
        yaml.dump(responses, f, default_flow_style=False, allow_unicode=True, sort_keys=False, width=100)
    
    # Stats
    total_chars = sum(len(r["response"]) for r in responses)
    avg_chars = total_chars / len(responses)
    min_chars = min(len(r["response"]) for r in responses)
    max_chars = max(len(r["response"]) for r in responses)
    logger.info("Response stats: avg=%.0f chars, min=%d, max=%d, total=%.1fKB",
                avg_chars, min_chars, max_chars, total_chars / 1024)
    logger.info("Total time: %.1fs", time.time() - t0)
    
    # Minority position report
    for group, members in MINORITY_GROUPS.items():
        logger.info("Minority group '%s': experts %s", group, [f"expert_{m:02d}" for m in members])


if __name__ == "__main__":
    main()
