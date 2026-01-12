"""Synthesis-specific TTD task implementations.

Implements DraftGenerator, Denoiser, and Merger for Synthesis
artefacts. Used to generate and refine the synthesis from an
argumentation graph.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence
import uuid

from consensus.diffusion.protocols import RetrievalResult
from consensus.diffusion.state import DiffusionState
from consensus.domain.models import (
    ArgumentationGraph,
    Claim,
    ExpertResponse,
    SourceReference,
    Synthesis,
    SCHEMA_VERSION,
)
from consensus.llm.client import LLMClient
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import format_expert_responses


class SynthesisDraftGenerator:
    """Generates initial Synthesis drafts from argumentation graph.

    Uses an LLM to synthesise claims, identify agreement/disagreement
    areas, and surface uncertainties from the graph structure.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
        code_version: str,
    ) -> None:
        """Initialize the generator.

        Args:
            llm_client: Client for LLM calls.
            prompt_renderer: Renderer for prompt templates.
            code_version: Git commit hash for provenance.
        """
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer
        self._code_version = code_version

    def generate(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        n_drafts: int,
    ) -> list[Synthesis]:
        """Generate N initial synthesis drafts.

        Each draft represents a different synthesis attempt, varying
        in how claims are clustered and presented.

        Args:
            question: The question being addressed.
            responses: Expert responses (for context).
            n_drafts: Number of drafts to generate.

        Returns:
            List of initial Synthesis drafts.
        """
        drafts: list[Synthesis] = []

        for i in range(n_drafts):
            # Generate synthesis via LLM
            prompt = self._prompt_renderer.render(
                question=question,
                responses=format_expert_responses(list(responses)),
                response_count=len(responses),
            )

            llm_response = self._llm_client.generate(prompt)

            # Parse LLM output into synthesis structure
            synthesis = self._parse_synthesis(
                llm_output=llm_response.content,
                responses=responses,
                model=llm_response.model,
                draft_index=i,
            )
            drafts.append(synthesis)

        return drafts

    def _parse_synthesis(
        self,
        llm_output: str,
        responses: Sequence[ExpertResponse],
        model: str,
        draft_index: int,
    ) -> Synthesis:
        """Parse LLM synthesis output into Synthesis.

        This is a placeholder implementation. Production code should
        parse structured YAML output from the LLM.
        """
        # Create placeholder claims from response claims
        claims: list[Claim] = []

        # Group claims by frequency (placeholder logic)
        claim_counts: dict[str, list[str]] = {}  # text -> source_ids
        for resp in responses:
            for claim_text in resp.claims:
                key = claim_text.lower().strip()[:100]
                if key not in claim_counts:
                    claim_counts[key] = []
                claim_counts[key].append(resp.response_id)

        # Convert to Claim objects
        for i, (claim_text, sources) in enumerate(claim_counts.items()):
            # Determine agreement level based on source count
            n_sources = len(sources)
            total = len(responses)
            if n_sources == total:
                level = "consensus"
            elif n_sources > total // 2:
                level = "majority"
            elif n_sources > 1:
                level = "divided"
            else:
                level = "minority"

            claim = Claim(
                claim_id=f"C{i+1}_{draft_index}",
                text=claim_text,
                sources=tuple(
                    SourceReference(source_id=s, quote=claim_text[:50])
                    for s in sources
                ),
                agreement_level=level,
            )
            claims.append(claim)

        # Identify areas of agreement/disagreement (placeholder)
        areas_of_agreement = tuple(
            c.text for c in claims if c.agreement_level in ("consensus", "majority")
        )[:3]

        areas_of_disagreement = tuple(
            c.text for c in claims if c.agreement_level in ("divided", "minority")
        )[:3]

        # Collect uncertainties from responses
        uncertainties: list[str] = []
        for resp in responses:
            uncertainties.extend(resp.uncertainties)

        return Synthesis(
            schema_version=SCHEMA_VERSION,
            study_id="",  # Filled by pipeline
            round_id="",
            question_id="",
            generated_at=datetime.now(timezone.utc),
            model=model,
            prompt_version=self._prompt_renderer.version,
            code_version=self._code_version,
            claims=tuple(claims),
            areas_of_agreement=areas_of_agreement,
            areas_of_disagreement=areas_of_disagreement,
            uncertainties=tuple(set(uncertainties)),
        )


class SynthesisDenoiser:
    """Refines Synthesis through denoising steps.

    Each step identifies gaps (unsupported claims, missing nuance, etc.)
    and uses retrieved context to improve the synthesis.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
    ) -> None:
        """Initialize the denoiser.

        Args:
            llm_client: Client for LLM calls.
            prompt_renderer: Renderer for denoising prompts.
        """
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer

    def identify_gaps(self, draft: Synthesis) -> list[str]:
        """Identify gaps in the current synthesis.

        Gaps include:
        - Claims with weak evidence
        - Missing counterarguments
        - Uncategorised claims
        - Potential missing uncertainties

        Args:
            draft: Current synthesis draft.

        Returns:
            List of gap descriptions (used as retrieval queries).
        """
        gaps: list[str] = []

        # Check for claims with single source
        for claim in draft.claims:
            if len(claim.sources) == 1:
                gaps.append(
                    f"Find additional evidence for: {claim.text[:50]}..."
                )

            # Check for missing counterarguments on majority claims
            if claim.agreement_level in ("consensus", "majority") and not claim.counterarguments:
                gaps.append(
                    f"Find dissenting views on: {claim.text[:50]}..."
                )

        # Check for balance between agreement and disagreement
        if len(draft.areas_of_agreement) > 2 * len(draft.areas_of_disagreement):
            gaps.append("Check for additional areas of disagreement")

        if not draft.uncertainties:
            gaps.append("Identify uncertainties in the expert responses")

        return gaps

    def denoise(
        self,
        draft: Synthesis,
        retrieved_context: list[RetrievalResult],
        step: int,
        fitness_feedback: str | None = None,
    ) -> Synthesis:
        """Perform one denoising step on the synthesis.

        Uses retrieved context and fitness feedback to strengthen evidence,
        add counterarguments, and improve claim coverage.

        Args:
            draft: Current synthesis draft.
            retrieved_context: Context retrieved for this step.
            step: Current step number.
            fitness_feedback: Optional feedback from fitness evaluation.

        Returns:
            Refined synthesis.
        """
        # Enhance claims with additional evidence
        enhanced_claims: list[Claim] = []

        for claim in draft.claims:
            # Look for retrieved content that supports this claim
            additional_sources: list[SourceReference] = []
            additional_counter: list[str] = []

            for retrieved in retrieved_context:
                # Simple text overlap check
                if self._texts_related(claim.text, retrieved.content):
                    source_id = retrieved.source_id.split(":")[0]

                    # Check if this is contradicting evidence
                    if "disagree" in retrieved.content.lower() or "however" in retrieved.content.lower():
                        additional_counter.append(retrieved.content[:100])
                    else:
                        additional_sources.append(
                            SourceReference(
                                source_id=source_id,
                                quote=retrieved.content[:100],
                            )
                        )

            # Create enhanced claim
            enhanced = Claim(
                claim_id=claim.claim_id,
                text=claim.text,
                sources=claim.sources + tuple(additional_sources),
                agreement_level=claim.agreement_level,
                counterarguments=claim.counterarguments + tuple(additional_counter),
            )
            enhanced_claims.append(enhanced)

        # Look for new uncertainties in retrieved content
        new_uncertainties = list(draft.uncertainties)
        for retrieved in retrieved_context:
            if "uncertain" in retrieved.content.lower() or "unclear" in retrieved.content.lower():
                uncertainty = retrieved.content[:150]
                if uncertainty not in new_uncertainties:
                    new_uncertainties.append(uncertainty)

        return Synthesis(
            schema_version=draft.schema_version,
            study_id=draft.study_id,
            round_id=draft.round_id,
            question_id=draft.question_id,
            generated_at=datetime.now(timezone.utc),
            model=draft.model,
            prompt_version=draft.prompt_version,
            code_version=draft.code_version,
            claims=tuple(enhanced_claims),
            areas_of_agreement=draft.areas_of_agreement,
            areas_of_disagreement=draft.areas_of_disagreement,
            uncertainties=tuple(new_uncertainties),
        )

    def _texts_related(self, text1: str, text2: str, threshold: float = 0.2) -> bool:
        """Check if two texts are related by keyword overlap."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        if not words1 or not words2:
            return False
        overlap = len(words1 & words2)
        return overlap / min(len(words1), len(words2)) > threshold


class SynthesisMerger:
    """Merges multiple Synthesis candidates.

    Combines claims from all candidates, deduplicating and
    reconciling conflicts in agreement levels.
    """

    def merge(
        self,
        candidates: Sequence[DiffusionState[Synthesis]],
    ) -> Synthesis:
        """Merge multiple synthesis candidates into one.

        Strategy:
        1. Collect all claims from all candidates
        2. Deduplicate by text similarity
        3. Take strongest evidence for each claim
        4. Merge agreement/disagreement areas

        Args:
            candidates: Final states from parallel trajectories.

        Returns:
            Merged Synthesis.
        """
        if not candidates:
            raise ValueError("No candidates to merge")

        # Use first candidate as template
        template = candidates[0].current_draft

        # Collect all claims, keyed by text
        all_claims: dict[str, Claim] = {}
        for state in candidates:
            synthesis = state.current_draft
            for claim in synthesis.claims:
                key = claim.text.lower().strip()[:100]
                if key not in all_claims:
                    all_claims[key] = claim
                else:
                    # Merge: combine sources and counterarguments
                    existing = all_claims[key]
                    merged_sources = existing.sources + claim.sources
                    merged_counter = existing.counterarguments + claim.counterarguments

                    # Deduplicate sources by source_id
                    seen_sources: set[str] = set()
                    unique_sources: list[SourceReference] = []
                    for src in merged_sources:
                        if src.source_id not in seen_sources:
                            seen_sources.add(src.source_id)
                            unique_sources.append(src)

                    # Recalculate agreement level based on merged sources
                    n_sources = len(unique_sources)
                    if n_sources >= 3:
                        level = "consensus"
                    elif n_sources == 2:
                        level = "majority"
                    else:
                        level = existing.agreement_level

                    all_claims[key] = Claim(
                        claim_id=existing.claim_id,
                        text=existing.text,
                        sources=tuple(unique_sources),
                        agreement_level=level,
                        counterarguments=tuple(set(merged_counter)),
                    )

        # Merge areas of agreement/disagreement
        all_agreement: set[str] = set()
        all_disagreement: set[str] = set()
        all_uncertainties: set[str] = set()

        for state in candidates:
            synthesis = state.current_draft
            all_agreement.update(synthesis.areas_of_agreement)
            all_disagreement.update(synthesis.areas_of_disagreement)
            all_uncertainties.update(synthesis.uncertainties)

        return Synthesis(
            schema_version=template.schema_version,
            study_id=template.study_id,
            round_id=template.round_id,
            question_id=template.question_id,
            generated_at=datetime.now(timezone.utc),
            model=template.model,
            prompt_version=template.prompt_version,
            code_version=template.code_version,
            claims=tuple(all_claims.values()),
            areas_of_agreement=tuple(all_agreement),
            areas_of_disagreement=tuple(all_disagreement),
            uncertainties=tuple(all_uncertainties),
        )


