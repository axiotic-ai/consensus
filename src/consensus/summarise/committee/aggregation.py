"""Committee Aggregation: weave deliberation record into a Synthesis.

The aggregator receives the full DeliberationRecord and produces a Synthesis
conforming to the domain model. Output is JSON matching the Synthesis schema,
which is then parsed into the frozen dataclass.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Sequence

from consensus.domain.models import (
    Claim,
    ExpertResponse,
    SCHEMA_VERSION,
    SourceReference,
    Synthesis,
)
from consensus.llm.client import LLMClient
from consensus.llm.cost_tracker import CostTracker
from consensus.summarise.committee.models import (
    DeliberationRecord,
    deliberation_to_json,
)
from consensus.summarise.committee.parsing import extract_json as _extract_json
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import format_expert_responses
from consensus.summarise.strategies import SynthesisContext

logger = logging.getLogger(__name__)

MAX_RETRIES = 1


def _parse_synthesis_json(
    data: dict,
    context: SynthesisContext,
    model: str,
    prompt_version: str,
) -> Synthesis:
    """Parse aggregator JSON output into a Synthesis dataclass."""
    claims: list[Claim] = []
    for c in data.get("claims", []):
        sources = tuple(
            SourceReference(
                source_id=s.get("source_id", s.get("expert_id", "unknown")),
                quote=s.get("quote", ""),
                confidence=s.get("confidence"),
            )
            for s in c.get("sources", [])
        )
        claims.append(Claim(
            claim_id=c.get("claim_id", c.get("id", "unknown")),
            text=c.get("text", ""),
            sources=sources,
            agreement_level=c.get("agreement_level", "divided"),
            counterarguments=tuple(c.get("counterarguments", [])),
        ))

    def _to_str_tuple(val) -> tuple[str, ...]:
        if isinstance(val, str):
            return (val,) if val else ()
        if isinstance(val, list):
            return tuple(str(v) for v in val)
        return ()

    return Synthesis(
        schema_version=SCHEMA_VERSION,
        study_id=context.study_id,
        round_id=context.round_id,
        question_id=context.question_id,
        generated_at=datetime.now(timezone.utc),
        model=model,
        prompt_version=prompt_version,
        code_version=context.code_version,
        claims=tuple(claims),
        areas_of_agreement=_to_str_tuple(data.get("areas_of_agreement", [])),
        areas_of_disagreement=_to_str_tuple(data.get("areas_of_disagreement", [])),
        uncertainties=_to_str_tuple(data.get("uncertainties", [])),
        narrative=data.get("narrative", ""),
        narrative_statements=(),
    )


async def run_aggregation(
    llm_client: LLMClient,
    prompt_renderer: PromptRenderer,
    deliberation: DeliberationRecord,
    context: SynthesisContext,
    responses: Sequence[ExpertResponse],
    cost_tracker: CostTracker,
    thinking_budget: int | None = None,
) -> Synthesis:
    """Run the aggregation round to produce a final Synthesis.

    Args:
        llm_client: LLM client for generation.
        prompt_renderer: Renderer for the aggregator template.
        deliberation: Full deliberation record from rounds 1 and 2.
        context: Synthesis context.
        responses: Expert responses.
        cost_tracker: Cost tracking instance.
        thinking_budget: Optional thinking budget tokens.

    Returns:
        Synthesis dataclass.

    Raises:
        ValueError: If aggregation fails after retries.
    """
    formatted_responses = format_expert_responses(list(responses))
    deliberation_json = deliberation_to_json(deliberation)

    prompt = prompt_renderer.render(
        question=context.question_text,
        expert_responses=formatted_responses,
        deliberation_record=deliberation_json,
    )

    stage_tag = "committee_aggregation"

    for attempt in range(MAX_RETRIES + 1):
        llm_response = await llm_client.a_generate(prompt)
        cost_tracker.record_call(
            stage=stage_tag,
            input_tokens=llm_response.prompt_tokens or 0,
            output_tokens=llm_response.completion_tokens or 0,
        )

        try:
            parsed = _extract_json(llm_response.content)
            synthesis = _parse_synthesis_json(
                parsed,
                context,
                model=llm_response.model,
                prompt_version=prompt_renderer.version,
            )

            if synthesis.claims:
                logger.info(
                    "Aggregation complete: %d claims, narrative length %d",
                    len(synthesis.claims), len(synthesis.narrative),
                )
                return synthesis

            logger.warning("Aggregation produced no claims on attempt %d", attempt + 1)

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.warning("Aggregation parse failure on attempt %d: %s", attempt + 1, e)
            if attempt < MAX_RETRIES:
                continue

    raise ValueError(
        f"Committee aggregation failed after {MAX_RETRIES + 1} attempts"
    )
