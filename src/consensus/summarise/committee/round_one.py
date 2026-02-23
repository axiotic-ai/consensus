"""Committee Round 1: Independent analysis.

Each agent analyses expert responses through its confined quality dimension,
producing structured AgentClaim tuples.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Sequence

from consensus.domain.models import ExpertResponse
from consensus.domain.utils import get_response_text
from consensus.llm.client import LLMClient
from consensus.llm.cost_tracker import CostTracker
from consensus.summarise.committee.models import (
    AgentClaim,
    PersonaConfig,
    dict_to_claim,
)
from consensus.summarise.committee.parsing import extract_json as _extract_json
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import format_expert_responses

logger = logging.getLogger(__name__)

# Protocol-compatible context type
from consensus.summarise.strategies import SynthesisContext

MAX_RETRIES = 1



def _validate_claims(
    claims: list[AgentClaim],
    persona: PersonaConfig,
    max_claims: int,
) -> tuple[AgentClaim, ...]:
    """Validate and cap claims, filtering invalid entries."""
    valid: list[AgentClaim] = []
    for c in claims:
        if not c.text:
            logger.warning("Dropping claim %s with empty text", c.claim_id)
            continue
        if not c.evidence:
            logger.warning("Claim %s has no evidence — keeping with warning", c.claim_id)
        valid.append(c)

    if len(valid) > max_claims:
        logger.warning(
            "Agent %s produced %d claims, capping at %d",
            persona.name, len(valid), max_claims,
        )
        valid = valid[:max_claims]

    return tuple(valid)


async def run_round_one(
    llm_client: LLMClient,
    prompt_renderer: PromptRenderer,
    persona: PersonaConfig,
    context: SynthesisContext,
    responses: Sequence[ExpertResponse],
    max_claims: int,
    cost_tracker: CostTracker,
    thinking_budget: int | None = None,
) -> tuple[AgentClaim, ...]:
    """Run Round 1 for a single agent persona.

    Renders the round1 prompt, calls LLM, parses JSON output into AgentClaim tuples.
    Retries once on parse failure.

    Args:
        llm_client: LLM client for generation.
        prompt_renderer: Renderer for the round1_analyst template.
        persona: The agent's persona configuration.
        context: Synthesis context (study/question info).
        responses: Expert responses to analyse.
        max_claims: Maximum claims per agent.
        cost_tracker: Cost tracking instance.
        thinking_budget: Optional thinking budget tokens.

    Returns:
        Tuple of validated AgentClaim instances.
    """
    # Build template context
    formatted_responses = format_expert_responses(list(responses))
    persona_context = {
        "name": persona.name,
        "role_description": persona.role_description,
        "expertise": persona.expertise,
        "dimension": persona.dimension,
        "negative_constraints": list(persona.negative_constraints),
        "guards": list(persona.guards),
        "initial": persona.initial,
    }

    prompt = prompt_renderer.render(
        question=context.question_text,
        expert_responses=formatted_responses,
        persona=persona_context,
        max_claims=max_claims,
    )

    stage_tag = f"committee_round1_{persona.name}"

    for attempt in range(MAX_RETRIES + 1):
        llm_response = await llm_client.a_generate(prompt)
        cost_tracker.record_call(
            stage=stage_tag,
            input_tokens=llm_response.prompt_tokens or 0,
            output_tokens=llm_response.completion_tokens or 0,
        )

        try:
            parsed = _extract_json(llm_response.content)
            raw_claims = parsed.get("claims", [])
            claims = [dict_to_claim(c, agent=persona.name) for c in raw_claims]
            validated = _validate_claims(claims, persona, max_claims)

            if validated:
                logger.info(
                    "Round 1 %s: %d claims produced",
                    persona.name, len(validated),
                )
                return validated

            logger.warning("Round 1 %s: no valid claims on attempt %d", persona.name, attempt + 1)

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.warning(
                "Round 1 %s: parse failure on attempt %d: %s",
                persona.name, attempt + 1, e,
            )
            if attempt < MAX_RETRIES:
                logger.info("Retrying Round 1 for %s", persona.name)
                continue

    logger.error("Round 1 %s: failed after %d attempts, returning empty", persona.name, MAX_RETRIES + 1)
    return ()
