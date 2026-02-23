"""Committee Round 2: Cross-review.

Each agent reviews other agents' claims from its own dimensional perspective,
producing CrossReviewResult tuples.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Sequence

from consensus.domain.models import ExpertResponse
from consensus.llm.client import LLMClient
from consensus.llm.cost_tracker import CostTracker
from consensus.summarise.committee.models import (
    AgentClaim,
    CrossReviewResult,
    PersonaConfig,
    claims_to_json,
    dict_to_review,
)
from consensus.summarise.committee.parsing import extract_json as _extract_json
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import format_expert_responses
from consensus.summarise.strategies import SynthesisContext

logger = logging.getLogger(__name__)

MAX_RETRIES = 1



async def run_round_two(
    llm_client: LLMClient,
    prompt_renderer: PromptRenderer,
    persona: PersonaConfig,
    own_claims: tuple[AgentClaim, ...],
    other_claims: Sequence[tuple[AgentClaim, ...]],
    context: SynthesisContext,
    responses: Sequence[ExpertResponse],
    cost_tracker: CostTracker,
    thinking_budget: int | None = None,
) -> tuple[CrossReviewResult, ...]:
    """Run Round 2 cross-review for a single agent persona.

    Args:
        llm_client: LLM client for generation.
        prompt_renderer: Renderer for the round2_reviewer template.
        persona: The reviewing agent's persona.
        own_claims: This agent's Round 1 claims.
        other_claims: Sequence of claim tuples from other agents.
        context: Synthesis context.
        responses: Expert responses (for verification).
        cost_tracker: Cost tracking instance.
        thinking_budget: Optional thinking budget tokens.

    Returns:
        Tuple of CrossReviewResult instances.
    """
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

    # Build other agents' claims context
    other_agents_claims = []
    for claim_set in other_claims:
        if claim_set:
            agent_name = claim_set[0].agent
            other_agents_claims.append({
                "agent_name": agent_name,
                "claims_json": claims_to_json(claim_set),
            })

    prompt = prompt_renderer.render(
        question=context.question_text,
        expert_responses=formatted_responses,
        persona=persona_context,
        own_claims=claims_to_json(own_claims),
        other_agents_claims=other_agents_claims,
    )

    stage_tag = f"committee_round2_{persona.name}"

    for attempt in range(MAX_RETRIES + 1):
        llm_response = await llm_client.a_generate(prompt)
        cost_tracker.record_call(
            stage=stage_tag,
            input_tokens=llm_response.prompt_tokens or 0,
            output_tokens=llm_response.completion_tokens or 0,
        )

        try:
            parsed = _extract_json(llm_response.content)
            raw_reviews = parsed.get("reviews", [])
            reviews = tuple(
                dict_to_review(r, reviewer=persona.name) for r in raw_reviews
            )

            if reviews:
                logger.info(
                    "Round 2 %s: %d reviews produced",
                    persona.name, len(reviews),
                )
                return reviews

            logger.warning("Round 2 %s: no reviews on attempt %d", persona.name, attempt + 1)

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.warning(
                "Round 2 %s: parse failure on attempt %d: %s",
                persona.name, attempt + 1, e,
            )
            if attempt < MAX_RETRIES:
                continue

    logger.error("Round 2 %s: failed after %d attempts, returning empty", persona.name, MAX_RETRIES + 1)
    return ()
