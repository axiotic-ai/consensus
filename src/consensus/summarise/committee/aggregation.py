"""Committee Aggregation: weave deliberation record into a Synthesis.

The aggregator receives the full DeliberationRecord and produces a Synthesis
conforming to the domain model. Output is XML matching the Synthesis schema,
which is then parsed into the frozen dataclass.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Sequence

from consensus.domain.errors import ConsensusError

from consensus.domain.models import (
    Claim,
    ExpertResponse,
    MinorityReport,
    SCHEMA_VERSION,
    SourceReference,
    Synthesis,
)
from consensus.io.xml_io import extract_xml_block
from consensus.llm.client import LLMClient
from consensus.llm.cost_tracker import CostTracker
from consensus.summarise.committee.models import (
    DeliberationRecord,
    deliberation_to_json,
)
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import format_expert_responses
from consensus.summarise.strategies import SynthesisContext

logger = logging.getLogger(__name__)

MAX_RETRIES = 1


def _text(elem: ET.Element | None, default: str = "") -> str:
    """Safely extract text from an element."""
    if elem is None or elem.text is None:
        return default
    return elem.text.strip()


def _parse_synthesis_xml(
    xml_str: str,
    context: SynthesisContext,
    model: str,
    prompt_version: str,
    panel_size: int | None = None,
) -> Synthesis:
    """Parse aggregator XML output into a Synthesis dataclass."""
    root = ET.fromstring(xml_str)

    # Parse claims
    claims: list[Claim] = []
    claims_elem = root.find("claims")
    if claims_elem is not None:
        for claim_elem in claims_elem.findall("claim"):
            claim_id = claim_elem.get("id", "unknown")
            agreement = claim_elem.get("agreement", "divided")
            raw_corroboration = claim_elem.get("corroboration_count")
            corroboration_count = int(raw_corroboration) if raw_corroboration and raw_corroboration.isdigit() else None
            text = _text(claim_elem.find("text"))

            sources: list[SourceReference] = []
            sources_elem = claim_elem.find("sources")
            if sources_elem is not None:
                for src_elem in sources_elem.findall("source"):
                    source_id = src_elem.get("expert_id", src_elem.get("source_id", "unknown"))
                    quote = _text(src_elem.find("quote"))
                    confidence_elem = src_elem.find("confidence")
                    confidence = _text(confidence_elem) if confidence_elem is not None else None
                    sources.append(SourceReference(
                        source_id=source_id,
                        quote=quote,
                        confidence=confidence,
                    ))

            counterargs: list[str] = []
            ca_elem = claim_elem.find("counterarguments")
            if ca_elem is not None:
                for ca in ca_elem.findall("counterargument"):
                    if ca.text and ca.text.strip():
                        counterargs.append(ca.text.strip())

            claims.append(Claim(
                claim_id=claim_id,
                text=text,
                sources=tuple(sources),
                agreement_level=agreement,
                counterarguments=tuple(counterargs),
                corroboration_count=corroboration_count,
                panel_size=panel_size,
            ))

    # Parse string list sections
    def _parse_areas(parent_tag: str, child_tag: str) -> tuple[str, ...]:
        parent = root.find(parent_tag)
        if parent is None:
            return ()
        return tuple(
            elem.text.strip()
            for elem in parent.findall(child_tag)
            if elem.text and elem.text.strip()
        )

    areas_agree = _parse_areas("areas_of_agreement", "area")
    areas_disagree = _parse_areas("areas_of_disagreement", "area")
    uncertainties = _parse_areas("uncertainties", "uncertainty")

    # Parse minority reports into first-class MinorityReport objects
    minority_reports: list[MinorityReport] = []
    mr_elem = root.find("minority_reports")
    if mr_elem is not None:
        for report in mr_elem.findall("report"):
            expert_id = report.get("expert_id", "unknown")
            position = _text(report.find("position"))
            reasoning = _text(report.find("committee_assessment"))
            if position:
                minority_reports.append(MinorityReport(
                    expert_ids=(expert_id,),
                    position=position,
                    reasoning=reasoning,
                ))
        if minority_reports:
            logger.info("Parsed %d minority reports", len(minority_reports))

    narrative = _text(root.find("narrative"))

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
        areas_of_agreement=areas_agree,
        areas_of_disagreement=areas_disagree,
        uncertainties=uncertainties,
        minority_reports=tuple(minority_reports),
        narrative=narrative,
        narrative_statements=(),
    )


async def run_aggregation(
    llm_client: LLMClient,
    prompt_renderer: PromptRenderer,
    deliberation: DeliberationRecord,
    context: SynthesisContext,
    responses: Sequence[ExpertResponse],
    cost_tracker: CostTracker,
    graph_summary: str | None = None,
    exclude_expert_responses: bool = False,
) -> Synthesis:
    """Run the aggregation round to produce a final Synthesis.

    Args:
        llm_client: LLM client for generation.
        prompt_renderer: Renderer for the aggregator template.
        deliberation: Full deliberation record from rounds 1 and 2.
        context: Synthesis context.
        responses: Expert responses.
        cost_tracker: Cost tracking instance.

    Returns:
        Synthesis dataclass.

    Raises:
        ValueError: If aggregation fails after retries.
    """
    formatted_responses = format_expert_responses(list(responses))
    deliberation_json = deliberation_to_json(deliberation)

    n_experts = len(formatted_responses)

    # When excluding expert responses, the aggregator works only from
    # committee deliberation (R1 claims + R2 reviews).  The expert_responses
    # template variable is set to an empty list so the Mustache section
    # renders nothing, but n_experts is preserved for threshold math.
    if exclude_expert_responses:
        formatted_responses = []
        logger.info("Excluding raw expert responses from aggregation prompt")
    # Compute agreement thresholds based on panel size
    consensus_threshold = max(2, int(n_experts * 0.75))  # ~75%
    majority_low = max(2, int(n_experts * 0.5))
    majority_high = consensus_threshold - 1
    divided_low = max(2, int(n_experts * 0.3))
    divided_high = majority_low - 1
    minority_high = divided_low - 1

    render_kwargs: dict[str, Any] = dict(
        question=context.question_text,
        expert_responses=formatted_responses,
        deliberation_record=deliberation_json,
        n_experts=n_experts,
        consensus_threshold=consensus_threshold,
        majority_range=f"{majority_low}-{majority_high}",
        divided_range=f"{divided_low}-{divided_high}",
        minority_range=f"1-{minority_high}",
    )
    if graph_summary:
        render_kwargs["graph_summary"] = graph_summary
    prompt = prompt_renderer.render(**render_kwargs)

    stage_tag = "committee_aggregation"

    for attempt in range(MAX_RETRIES + 1):
        llm_response = await llm_client.a_generate(prompt)
        cost_tracker.record_call(
            stage=stage_tag,
            input_tokens=llm_response.prompt_tokens or 0,
            output_tokens=llm_response.completion_tokens or 0,
        )

        try:
            xml_str = extract_xml_block(llm_response.content, target_tag="synthesis")

            synthesis = _parse_synthesis_xml(
                xml_str,
                context,
                model=llm_response.model,
                prompt_version=prompt_renderer.version,
                panel_size=n_experts,
            )

            if synthesis.claims:
                logger.info(
                    "Aggregation complete: %d claims, narrative length %d",
                    len(synthesis.claims), len(synthesis.narrative),
                )
                return synthesis

            logger.warning("Aggregation produced no claims on attempt %d", attempt + 1)

        except (ET.ParseError, ValueError, KeyError) as e:
            logger.warning("Aggregation parse failure on attempt %d: %s", attempt + 1, e)
            if attempt < MAX_RETRIES:
                continue

    raise ConsensusError(
        f"Committee aggregation failed after {MAX_RETRIES + 1} attempts"
    )


async def run_two_pass_aggregation(
    llm_client: LLMClient,
    prompt_renderer_pass1: PromptRenderer,
    prompt_renderer_pass2: PromptRenderer,
    deliberation: DeliberationRecord,
    context: SynthesisContext,
    responses: Sequence[ExpertResponse],
    cost_tracker: CostTracker,
    graph_summary: str | None = None,
    exclude_expert_responses: bool = False,
) -> Synthesis:
    """Run two-pass aggregation: extraction → synthesis.

    Pass 1 extracts a claim inventory (lightweight XML).
    Pass 2 elaborates claims with quotes, counterarguments, and narrative.

    Args:
        llm_client: LLM client for generation.
        prompt_renderer_pass1: Renderer for claim_extractor.mustache.
        prompt_renderer_pass2: Renderer for claim_synthesiser.mustache.
        deliberation: Full deliberation record from rounds 1 and 2.
        context: Synthesis context.
        responses: Expert responses.
        cost_tracker: Cost tracking instance.
        graph_summary: Optional graph text for the prompt.
        exclude_expert_responses: If True, omit raw expert text.

    Returns:
        Synthesis dataclass.

    Raises:
        ConsensusError: If either pass fails after retries.
    """
    formatted_responses = format_expert_responses(list(responses))
    deliberation_json = deliberation_to_json(deliberation)

    n_experts = len(formatted_responses)

    if exclude_expert_responses:
        formatted_responses = []
        logger.info("Excluding raw expert responses from two-pass aggregation prompt")

    consensus_threshold = max(2, int(n_experts * 0.75))
    majority_low = max(2, int(n_experts * 0.5))
    majority_high = consensus_threshold - 1
    divided_low = max(2, int(n_experts * 0.3))
    minority_high = divided_low - 1
    divided_high = majority_low - 1

    render_kwargs: dict[str, Any] = dict(
        question=context.question_text,
        expert_responses=formatted_responses,
        deliberation_record=deliberation_json,
        n_experts=n_experts,
        consensus_threshold=consensus_threshold,
        majority_range=f"{majority_low}-{majority_high}",
        divided_range=f"{divided_low}-{divided_high}",
        minority_range=f"1-{minority_high}",
    )
    if graph_summary:
        render_kwargs["graph_summary"] = graph_summary

    # --- Pass 1: Claim Extraction ---
    logger.info("Two-pass aggregation: starting Pass 1 (claim extraction)")
    pass1_prompt = prompt_renderer_pass1.render(**render_kwargs)

    pass_1_claims: str | None = None
    for attempt in range(MAX_RETRIES + 1):
        llm_response = await llm_client.a_generate(pass1_prompt)
        cost_tracker.record_call(
            stage="committee_aggregation_pass1",
            input_tokens=llm_response.prompt_tokens or 0,
            output_tokens=llm_response.completion_tokens or 0,
        )
        try:
            pass_1_claims = extract_xml_block(llm_response.content, target_tag="claim_inventory")
            # Validate it parses as XML
            ET.fromstring(pass_1_claims)
            logger.info("Pass 1 complete: extracted claim inventory (%d chars)", len(pass_1_claims))
            break
        except (ET.ParseError, ValueError, KeyError) as e:
            logger.warning("Pass 1 parse failure on attempt %d: %s", attempt + 1, e)
            if attempt >= MAX_RETRIES:
                raise ConsensusError(
                    f"Two-pass aggregation Pass 1 failed after {MAX_RETRIES + 1} attempts"
                ) from e

    assert pass_1_claims is not None  # guaranteed by loop logic

    # --- Pass 2: Claim Elaboration + Synthesis ---
    logger.info("Two-pass aggregation: starting Pass 2 (synthesis)")
    render_kwargs["pass_1_claims"] = pass_1_claims
    pass2_prompt = prompt_renderer_pass2.render(**render_kwargs)

    for attempt in range(MAX_RETRIES + 1):
        llm_response = await llm_client.a_generate(pass2_prompt)
        cost_tracker.record_call(
            stage="committee_aggregation_pass2",
            input_tokens=llm_response.prompt_tokens or 0,
            output_tokens=llm_response.completion_tokens or 0,
        )
        try:
            xml_str = extract_xml_block(llm_response.content, target_tag="synthesis")
            synthesis = _parse_synthesis_xml(
                xml_str,
                context,
                model=llm_response.model,
                prompt_version=prompt_renderer_pass2.version,
                panel_size=n_experts,
            )
            if synthesis.claims:
                logger.info(
                    "Two-pass aggregation complete: %d claims, narrative length %d",
                    len(synthesis.claims), len(synthesis.narrative),
                )
                return synthesis
            logger.warning("Pass 2 produced no claims on attempt %d", attempt + 1)
        except (ET.ParseError, ValueError, KeyError) as e:
            logger.warning("Pass 2 parse failure on attempt %d: %s", attempt + 1, e)
            if attempt < MAX_RETRIES:
                continue

    raise ConsensusError(
        f"Two-pass aggregation Pass 2 failed after {MAX_RETRIES + 1} attempts"
    )


def check_expert_coverage(
    synthesis: Synthesis,
    responses: Sequence[ExpertResponse],
) -> tuple[float, set[str]]:
    """Check which experts are represented in the synthesis.

    Returns:
        (coverage_fraction, missing_expert_ids)
    """
    expert_ids = {
        getattr(r, "expert_id", getattr(r, "response_id", ""))
        for r in responses
    }

    # Experts referenced in claim sources
    covered = set()
    for claim in synthesis.claims:
        for src in claim.sources:
            covered.add(src.source_id)

    # Experts referenced in minority reports
    for mr in synthesis.minority_reports:
        for eid in mr.expert_ids:
            covered.add(eid)

    missing = expert_ids - covered
    coverage = 1.0 - (len(missing) / len(expert_ids)) if expert_ids else 1.0
    return coverage, missing


async def run_revision(
    llm_client: LLMClient,
    prompt_renderer: PromptRenderer,
    synthesis: Synthesis,
    missing_expert_ids: set[str],
    responses: Sequence[ExpertResponse],
    context: SynthesisContext,
    cost_tracker: CostTracker,
    panel_size: int,
    graph_context: str | None = None,
) -> Synthesis:
    """Run a revision aggregator call to incorporate missing experts.

    Args:
        llm_client: LLM client for generation.
        prompt_renderer: Renderer for the revision template.
        synthesis: Original synthesis missing some experts.
        missing_expert_ids: Expert IDs not represented.
        responses: All expert responses.
        context: Synthesis context.
        cost_tracker: Cost tracking instance.
        panel_size: Total number of experts.

    Returns:
        Revised Synthesis with missing experts incorporated.
    """
    from consensus.io.xml_io import extract_xml_block as _extract_xml

    formatted_responses = format_expert_responses(list(responses))

    # Format original synthesis claims as XML for the revision prompt
    claims_summary = []
    for c in synthesis.claims:
        sources_str = ", ".join(s.source_id for s in c.sources)
        claims_summary.append(f"- [{c.claim_id}] ({c.agreement_level}, sources: {sources_str}) {c.text}")

    minority_summary = []
    for mr in synthesis.minority_reports:
        minority_summary.append(f"- [{', '.join(mr.expert_ids)}] {mr.position}")

    render_kwargs: dict[str, Any] = dict(
        question=context.question_text,
        expert_responses=formatted_responses,
        missing_expert_ids=sorted(missing_expert_ids),
        original_claims="\n".join(claims_summary),
        original_minority_reports="\n".join(minority_summary) if minority_summary else "(none)",
        original_uncertainties="\n".join(f"- {u}" for u in synthesis.uncertainties) if synthesis.uncertainties else "(none)",
        n_experts=panel_size,
    )
    if graph_context:
        render_kwargs["graph_context"] = graph_context
    prompt = prompt_renderer.render(**render_kwargs)

    llm_response = await llm_client.a_generate(prompt)
    cost_tracker.record_call(
        stage="committee_revision",
        input_tokens=llm_response.prompt_tokens or 0,
        output_tokens=llm_response.completion_tokens or 0,
    )

    try:
        xml_str = _extract_xml(llm_response.content, target_tag="synthesis")
        revised = _parse_synthesis_xml(
            xml_str,
            context,
            model=llm_response.model,
            prompt_version=prompt_renderer.version,
            panel_size=panel_size,
        )
        if revised.claims:
            # Merge minority reports: union of original and revised (don't lose originals)
            original_keys = {(mr.expert_ids, mr.position) for mr in synthesis.minority_reports}
            merged_reports = list(synthesis.minority_reports)
            for mr in revised.minority_reports:
                if (mr.expert_ids, mr.position) not in original_keys:
                    merged_reports.append(mr)
            if len(merged_reports) != len(revised.minority_reports):
                logger.info(
                    "Preserved minority reports: %d original + %d new = %d merged",
                    len(synthesis.minority_reports),
                    len(merged_reports) - len(synthesis.minority_reports),
                    len(merged_reports),
                )
            revised = replace(revised, minority_reports=tuple(merged_reports))

            logger.info(
                "Revision complete: %d claims (was %d), %d minority reports (was %d)",
                len(revised.claims), len(synthesis.claims),
                len(revised.minority_reports), len(synthesis.minority_reports),
            )
            return revised
    except Exception as e:
        logger.warning("Revision parse failed: %s — keeping original synthesis", e)

    return synthesis
