"""Narrative-specific TTD task implementations.

Implements DraftGenerator, GapIdentifier, GapResolver, and Merger for
Narrative generation. This runs as Stage 3 of the pipeline, using the
synthesized claims (Stage 2 output) as ground truth to generate a
cohesive prose summary.
"""

from __future__ import annotations

import logging
from typing import Sequence

from consensus.config import SamplingConfig
from consensus.diffusion.protocols import RetrievalResult, IdentifiedGap
from consensus.diffusion.state import DiffusionState
from consensus.domain.models import Synthesis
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
            return response.content.strip()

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
        
        # Parse gaps from XML response
        gaps = []
        try:
            xml = extract_xml_block(response.content)
            root = parse_xml(xml)
            for gap in root.findall("gap"):
                if gap.text:
                    gaps.append(IdentifiedGap(
                        description=gap.text.strip(),
                        query=""  # No external retrieval needed, context is fixed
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
        
        prompt = renderer.render(
            narrative=draft,
            critique="\n".join([f"- {g.description}" for g in gaps]),
            synthesis=format_synthesis_for_template(self._context_synthesis),
            fitness_feedback=fitness_feedback
        )
        
        response = await self._llm_client.a_generate(prompt, sampling=sampling)
        return response.content.strip()


class NarrativeMerger:
    """Merges multiple narrative candidates."""

    def __init__(self, llm_client: LLMClient, prompt_renderer: PromptRenderer) -> None:
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer

    async def merge(self, candidates: Sequence[DiffusionState[str]]) -> str:
        """Merge multiple narrative drafts into a final version."""
        if not candidates:
            raise ValueError("No narrative candidates")
            
        template_path = self._prompt_renderer.template_path.parent / "narrative_final_merge.mustache"
        renderer = PromptRenderer(template_path)
        
        narratives = [s.current_draft for s in candidates]
        
        prompt = renderer.render(narratives=narratives)
        set_llm_context(phase="narr_merge")
        response = await self._llm_client.a_generate(prompt)
        
        return response.content.strip()

