"""Gap identification and resolution implementations.

Provides LLM-based implementations of the GapIdentifier and GapResolver
protocols for the agentic denoising pipeline.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Generic, TypeVar

import yaml

from consensus.diffusion.protocols import (
    IdentifiedGap,
    RetrievalResult,
)
from consensus.llm.client import LLMClient
from consensus.summarise.prompts import PromptRenderer

if TYPE_CHECKING:
    from consensus.config import SamplingConfig

logger = logging.getLogger(__name__)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Gap Identifier
# ---------------------------------------------------------------------------


class LLMGapIdentifier(Generic[T]):
    """Identifies gaps in drafts using an LLM.

    Analyzes the current draft and optional fitness feedback to identify
    what is missing or weak, and generates targeted retrieval queries
    to find relevant content.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
    ) -> None:
        """Initialize the gap identifier.

        Args:
            llm_client: Client for LLM calls.
            prompt_renderer: Renderer for the gap identification prompt.
        """
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer

    async def identify(
        self,
        draft: T,
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> list[IdentifiedGap]:
        """Identify gaps and generate retrieval queries.

        Args:
            draft: The current draft artefact.
            fitness_feedback: Optional feedback from fitness evaluation.
            sampling: Optional sampling parameters for evolutionary diversity.

        Returns:
            List of identified gaps with descriptions and queries.
        """
        # Render the prompt
        prompt = self._prompt_renderer.render(
            draft=draft,
            fitness_feedback=fitness_feedback,
        )

        # Call LLM with optional sampling config
        response = await self._llm_client.a_generate(prompt, sampling=sampling)

        # Parse the response
        return self._parse_gaps(response.content)

    def _parse_gaps(self, llm_output: str) -> list[IdentifiedGap]:
        """Parse LLM XML output into list of IdentifiedGap."""
        import xml.etree.ElementTree as ET
        
        xml_content = self._extract_xml(llm_output)

        try:
            root = ET.fromstring(xml_content)
        except ET.ParseError as e:
            logger.warning("Failed to parse gap identification XML: %s", e)
            logger.debug("Failed XML content: %s", xml_content)
            return []

        gaps: list[IdentifiedGap] = []
        
        for gap_elem in root.findall("gap"):
            desc_elem = gap_elem.find("description")
            query_elem = gap_elem.find("query")
            
            description = desc_elem.text.strip() if desc_elem is not None and desc_elem.text else ""
            query = query_elem.text.strip() if query_elem is not None and query_elem.text else ""
            
            if description and query:
                gaps.append(IdentifiedGap(description=description, query=query))

        logger.debug("Identified %d gaps", len(gaps))
        return gaps

    def _extract_xml(self, text: str) -> str:
        """Extract XML block from LLM response."""
        start_tag = "<gaps>"
        end_tag = "</gaps>"
        
        start = text.find(start_tag)
        if start == -1:
            # Try finding xml code block
            if "```xml" in text:
                s = text.find("```xml") + 6
                e = text.find("```", s)
                if e > s:
                    return text[s:e].strip()
            return text.strip()

        end = text.find(end_tag, start)
        if end == -1:
            return text[start:] + end_tag
            
        return text[start : end + len(end_tag)].strip()


class PassthroughGapIdentifier(Generic[T]):
    """Gap identifier that uses a delegate to identify gaps as strings.

    This adapter allows using existing Denoiser implementations during
    migration. It converts gap strings to IdentifiedGap objects where
    the description and query are the same.
    """

    def __init__(
        self,
        identify_fn: Callable[[T], list[str]],
    ) -> None:
        """Initialize with a function that identifies gaps.

        Args:
            identify_fn: Function that takes a draft and returns gap strings.
        """
        self._identify_fn = identify_fn

    async def identify(
        self,
        draft: T,
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> list[IdentifiedGap]:
        """Identify gaps using the delegate function.

        Note: fitness_feedback and sampling are ignored in this passthrough.
        """
        gap_strings = self._identify_fn(draft)
        return [
            IdentifiedGap(description=gap, query=gap)
            for gap in gap_strings
        ]


# ---------------------------------------------------------------------------
# Gap Resolver
# ---------------------------------------------------------------------------


class LLMGapResolver(Generic[T]):
    """Resolves gaps by synthesizing retrieved content using an LLM.

    Takes the current draft, identified gaps, retrieved content, and
    fitness feedback, then produces a refined draft with gaps filled.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
        output_parser: Callable[[str], T],
    ) -> None:
        """Initialize the gap resolver.

        Args:
            llm_client: Client for LLM calls.
            prompt_renderer: Renderer for the gap resolution prompt.
            output_parser: Function to parse LLM output into artefact type T.
        """
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer
        self._output_parser = output_parser

    async def resolve(
        self,
        draft: T,
        gaps: list[IdentifiedGap],
        retrieved: list[RetrievalResult],
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> T:
        """Synthesize retrieved content to fill gaps and refine draft.

        Args:
            draft: The current draft artefact.
            gaps: Identified gaps with their retrieval queries.
            retrieved: Content retrieved for the gap queries.
            fitness_feedback: Optional feedback from fitness evaluation.
            sampling: Optional sampling parameters for evolutionary diversity.

        Returns:
            Refined draft artefact with gaps resolved.
        """
        # Prepare retrieved content for the prompt
        retrieved_items = [
            {
                "content": r.content,
                "source_id": r.source_id,
                "source_type": r.source_type,
            }
            for r in retrieved
        ]

        # Prepare gaps for the prompt
        gap_items = [
            {
                "description": g.description,
                "query": g.query,
            }
            for g in gaps
        ]

        # Render the prompt
        prompt = self._prompt_renderer.render(
            draft=draft,
            gaps=gap_items,
            retrieved=retrieved_items,
            fitness_feedback=fitness_feedback,
        )

        # Call LLM with optional sampling config
        response = await self._llm_client.a_generate(prompt, sampling=sampling)

        # Parse the output into the artefact type
        try:
            return self._output_parser(response.content)
        except Exception as e:
            logger.error("Failed to parse gap resolution output: %s", e)
            # Return the original draft on failure
            return draft


class PassthroughGapResolver(Generic[T]):
    """Gap resolver adapter for existing Denoiser implementations.

    This allows using existing Denoiser.denoise() during migration.
    """

    def __init__(
        self,
        denoise_fn: Callable[..., T],
    ) -> None:
        """Initialize with a denoise function.

        Args:
            denoise_fn: Function matching Denoiser.denoise signature.
        """
        self._denoise_fn = denoise_fn

    async def resolve(
        self,
        draft: T,
        gaps: list[IdentifiedGap],
        retrieved: list[RetrievalResult],
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> T:
        """Resolve gaps using the delegate denoise function.

        Note: gaps and sampling parameters are ignored; retrieved content is
        passed directly.
        """
        return self._denoise_fn(
            draft=draft,
            retrieved_context=retrieved,
            step=0,  # Step not meaningful in new pipeline
            fitness_feedback=fitness_feedback,
        )

