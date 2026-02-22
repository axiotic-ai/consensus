"""Narrative-specific TTD task implementations.

Implements DraftGenerator, GapIdentifier, GapResolver, and Merger for
Narrative generation. This runs as Stage 3 of the pipeline, using the
synthesized claims (Stage 2 output) as ground truth to generate a
cohesive prose summary.
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

from consensus.config import SamplingConfig
from consensus.diffusion.protocols import RetrievalResult, IdentifiedGap
from consensus.diffusion.state import DiffusionState
from consensus.domain.models import NarrativeStatement, ProvenanceSummary, Synthesis
from consensus.io.xml_io import extract_xml_block, parse_xml
from consensus.llm.client import LLMClient
from consensus.logging_utils import set_llm_context, format_llm_context
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import format_synthesis_for_template

logger = logging.getLogger(__name__)


class NarrativeDraftGenerator:
    """Generates initial narrative drafts from a Synthesis object."""

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
    ) -> None:
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer

    async def generate(
        self,
        question: str,
        responses: Sequence[Synthesis],  # We treat the Synthesis as the "response" source
        n_drafts: int,
        sampling_configs: Sequence[SamplingConfig] | None = None,
    ) -> list[str]:
        """Generate N initial narrative drafts.
        
        Args:
            question: The question being addressed.
            responses: List containing the source Synthesis object.
            n_drafts: Number of drafts to generate.
            sampling_configs: Optional sampling configs for each draft.
                If provided, must have length n_drafts.
        """
        import asyncio
        
        synthesis = responses[0]  # We expect a single synthesis object as input context
        
        async def generate_single_draft(i: int) -> str:
            sampling = sampling_configs[i] if sampling_configs else None
            # Set context for this draft
            set_llm_context(trajectory=f"draft_{i+1}", phase="narrative")
            logger.info(
                "Generating narrative draft %d/%d%s",
                i + 1, n_drafts,
                f" (temp={sampling.temperature:.2f})" if sampling else ""
            )
            
            prompt = self._prompt_renderer.render(
                question=question,
                synthesis=format_synthesis_for_template(synthesis)
            )
            response = await self._llm_client.a_generate(prompt, sampling=sampling)
            content = response.content.strip()
            if not content:
                raise RuntimeError(
                    f"LLM returned empty response for narrative draft {i+1}/{n_drafts}"
                )
            logger.info("Narrative draft: %d chars", len(content))
            return content

        # Create tasks with isolated context for each draft
        tasks = [
            asyncio.create_task(generate_single_draft(i), name=f"narr_draft_{i}")
            for i in range(n_drafts)
        ]
        return await asyncio.gather(*tasks)


class NarrativeDenoiser:
    """Refines narrative drafts by checking against claims."""

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
        context_synthesis: Synthesis,
    ) -> None:
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer
        self._context_synthesis = context_synthesis

    async def identify(
        self,
        draft: str,
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> list[IdentifiedGap]:
        """Identify weaknesses in the narrative (hallucinations, omissions)."""
        template_path = self._prompt_renderer.template_path.parent / "narrative_critique.mustache"
        renderer = PromptRenderer(template_path)
        
        prompt = renderer.render(
            narrative=draft,
            synthesis=format_synthesis_for_template(self._context_synthesis),
            fitness_feedback=fitness_feedback
        )
        
        response = await self._llm_client.a_generate(prompt, sampling=sampling)
        if not response.content or not response.content.strip():
            ctx = format_llm_context()
            logger.warning("%s LLM returned empty response for narrative critique", ctx)
            return []
        
        # Parse gaps from XML response
        gaps = []
        try:
            xml = extract_xml_block(response.content)
            root = parse_xml(xml)
            for gap in root.findall("gap"):
                # Support both structured (<description>+<query>) and flat text gaps
                desc_elem = gap.find("description")
                query_elem = gap.find("query")
                if desc_elem is not None and desc_elem.text:
                    description = desc_elem.text.strip()
                    query = query_elem.text.strip() if query_elem is not None and query_elem.text else description
                elif gap.text:
                    description = gap.text.strip()
                    query = description  # Use description as fallback query
                else:
                    continue
                if description and query:
                    gaps.append(IdentifiedGap(
                        description=description,
                        query=query,
                    ))
        except Exception as e:
            ctx = format_llm_context()
            logger.warning("%s HEURISTIC FALLBACK: narrative critique parse failed (%s)", ctx, e)
            
        return gaps

    async def resolve(
        self,
        draft: str,
        gaps: list[IdentifiedGap],
        retrieved: list[RetrievalResult],
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> str:
        """Rewrite narrative to address identified gaps."""
        if not gaps and not fitness_feedback:
            return draft
            
        template_path = self._prompt_renderer.template_path.parent / "narrative_refine.mustache"
        renderer = PromptRenderer(template_path)
        
        # Format retrieved results for template
        retrieved_data = [
            {
                "source_id": r.source_id,
                "source_type": r.source_type,
                "content": r.content,
            }
            for r in retrieved
        ]

        prompt = renderer.render(
            narrative=draft,
            critique="\n".join([f"- {g.description}" for g in gaps]),
            synthesis=format_synthesis_for_template(self._context_synthesis),
            fitness_feedback=fitness_feedback,
            retrieved=retrieved_data,
        )
        
        response = await self._llm_client.a_generate(prompt, sampling=sampling)
        content = response.content.strip()
        if not content:
            raise RuntimeError(
                "LLM returned empty response during narrative refinement"
            )
        return content


class NarrativeMerger:
    """Merges multiple narrative candidates."""

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
        context_synthesis: Synthesis | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer
        self._context_synthesis = context_synthesis

    async def merge(self, candidates: Sequence[DiffusionState[str]]) -> str:
        """Merge multiple narrative drafts into a final version."""
        if not candidates:
            raise ValueError("No narrative candidates")
            
        template_path = self._prompt_renderer.template_path.parent / "narrative_final_merge.mustache"
        renderer = PromptRenderer(template_path)
        
        narratives = [s.current_draft for s in candidates]
        
        synthesis_data = (
            format_synthesis_for_template(self._context_synthesis)
            if self._context_synthesis is not None
            else None
        )
        prompt = renderer.render(narratives=narratives, synthesis=synthesis_data)
        set_llm_context(phase="narr_merge")
        response = await self._llm_client.a_generate(prompt)
        content = response.content.strip()
        if not content:
            raise RuntimeError(
                "LLM returned empty response during narrative merge"
            )
        return content


# ---------------------------------------------------------------------------
# Citation parsing and provenance extraction
# ---------------------------------------------------------------------------

# Matches claim IDs: C1, new_C2, claim_005, merged_claim_01, etc.
_CLAIM_ID = r"(?:T\d+_)?(?:(?:new_|merged_)?C\d+(?:-\w+)?|claim_\d+)"
_CITATION_PATTERN = re.compile(
    r"\[(" + _CLAIM_ID + r"(?:,\s*" + _CLAIM_ID + r")*)\]"
)


def parse_citation_markers(text: str) -> tuple[str, ...]:
    """Extract claim ID references from citation markers in text.

    Handles formats like [C1], [C1, C3], [new_C2, new_C3], [claim_005],
    [C1, new_C2], [merged_claim_01].

    Returns:
        Tuple of individual claim IDs found (e.g. ('C1', 'new_C2')).
    """
    ids: list[str] = []
    for match in _CITATION_PATTERN.finditer(text):
        inner = match.group(1)
        for part in inner.split(","):
            part = part.strip()
            if part:
                ids.append(part)
    return tuple(ids)


def parse_narrative_to_statements(
    narrative: str,
    synthesis: Synthesis,
) -> tuple[tuple[NarrativeStatement, ...], ProvenanceSummary]:
    """Parse a narrative string into NarrativeStatement objects with provenance.

    Splits narrative into sentences, extracts citation markers, validates
    against the synthesis claims, and builds provenance summary.

    Args:
        narrative: The narrative text with inline citation markers.
        synthesis: The source synthesis for validation.

    Returns:
        Tuple of (narrative_statements, provenance_summary).
    """
    # Build claim lookup
    claim_map: dict[str, tuple[str, ...]] = {}
    for claim in synthesis.claims:
        source_ids = tuple(s.source_id for s in claim.sources)
        claim_map[claim.claim_id] = source_ids

    # Split into sentences (simple approach: split on sentence-ending punctuation)
    sentences = re.split(r"(?<=[.!?])\s+", narrative.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    statements: list[NarrativeStatement] = []
    all_invalid: list[str] = []
    cited_count = 0

    for sentence in sentences:
        refs = parse_citation_markers(sentence)
        valid_refs: list[str] = []
        expert_refs: list[str] = []

        for ref in refs:
            if ref in claim_map:
                valid_refs.append(ref)
                expert_refs.extend(claim_map[ref])
            else:
                all_invalid.append(ref)

        stmt = NarrativeStatement(
            text=sentence,
            claim_refs=tuple(valid_refs),
            expert_refs=tuple(dict.fromkeys(expert_refs)),  # dedupe, preserve order
        )
        statements.append(stmt)
        if valid_refs:
            cited_count += 1

    total = len(statements)
    summary = ProvenanceSummary(
        total_statements=total,
        cited_count=cited_count,
        uncited_count=total - cited_count,
        invalid_citations=tuple(dict.fromkeys(all_invalid)),
    )

    logger.info(
        "Citations: %d cited, %d uncited statements, %d invalid refs",
        cited_count, total - cited_count, len(all_invalid),
    )

    # Issue #3: Warn on hallucinated claim IDs (references to non-existent claims)
    if all_invalid:
        logger.warning(
            "Hallucinated citation IDs detected (referenced but not in synthesis): %s",
            list(dict.fromkeys(all_invalid)),
        )

    # Issue #2: Warn when citation rate is below quality threshold
    if total > 0:
        rate = cited_count / total
        if rate < 0.5:
            logger.warning(
                "Low citation rate: %.1f%% (%d/%d statements cited). "
                "Consider rejecting or revising this narrative.",
                rate * 100, cited_count, total,
            )

    return tuple(statements), summary



def sanitise_narrative(
    narrative: str,
    statements: tuple[NarrativeStatement, ...],
    invalid_citations: tuple[str, ...],
) -> tuple[str, tuple[NarrativeStatement, ...]]:
    """Strip hallucinated citation markers from narrative and statements.

    Removes invalid citation IDs from bracket groups. If a bracket group
    becomes empty, removes the entire bracket. Marks affected statements
    with ``sanitised=True``.

    Returns:
        Tuple of (cleaned_narrative, cleaned_statements).
    """
    if not invalid_citations:
        return narrative, statements

    invalid_set = set(invalid_citations)

    def _clean_bracket(match: re.Match) -> str:
        inner = match.group(1)
        ids = [p.strip() for p in inner.split(",") if p.strip()]
        kept = [i for i in ids if i not in invalid_set]
        if not kept:
            return ""
        return "[" + ", ".join(kept) + "]"

    cleaned_statements: list[NarrativeStatement] = []
    for stmt in statements:
        had_invalid = any(r in invalid_set for r in parse_citation_markers(stmt.text))
        if had_invalid:
            new_text = _CITATION_PATTERN.sub(_clean_bracket, stmt.text)
            # Collapse double spaces left by removal
            new_text = re.sub(r"  +", " ", new_text)
            new_text = re.sub(r" +([.!?,;:])", r"\1", new_text).strip()
            cleaned_statements.append(NarrativeStatement(
                text=new_text,
                claim_refs=stmt.claim_refs,
                expert_refs=stmt.expert_refs,
                sanitised=True,
            ))
            logger.warning(
                "Sanitised statement (stripped invalid refs): %s",
                new_text[:120],
            )
        else:
            cleaned_statements.append(stmt)

    cleaned_narrative = _CITATION_PATTERN.sub(_clean_bracket, narrative)
    cleaned_narrative = re.sub(r"  +", " ", cleaned_narrative)
    cleaned_narrative = re.sub(r" +([.!?,;:])", r"\1", cleaned_narrative).strip()

    return cleaned_narrative, tuple(cleaned_statements)
