"""Protocol definitions for TTD components.

These protocols define the interfaces for pluggable components in the
Test-Time Diffusion pipeline. Task-specific implementations (graph extraction,
synthesis generation) implement these protocols.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Sequence, TypeVar

if TYPE_CHECKING:
    from consensus.config import SamplingConfig
    from consensus.domain.models import ArgumentationGraph, ExpertResponse
    from consensus.diffusion.state import DiffusionState

# Type variable for the artefact being refined (ArgumentationGraph or Synthesis)
T = TypeVar("T")


# ---------------------------------------------------------------------------
# Gap Identification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IdentifiedGap:
    """A gap in the draft with its corresponding retrieval query.

    Attributes:
        description: What is missing or weak in the draft.
        query: Search query to find relevant content to fill the gap.
    """

    description: str
    query: str


class DraftGenerator(Protocol[T]):
    """Generates initial draft artefacts from expert responses.

    Implementations produce N candidate drafts that will be refined
    through the denoising process.
    """

    async def generate(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        n_drafts: int,
        sampling_configs: Sequence[SamplingConfig] | None = None,
    ) -> list[T]:
        """Generate initial draft artefacts.

        Args:
            question: The question being addressed.
            responses: Expert responses to extract from.
            n_drafts: Number of parallel draft candidates to generate.
            sampling_configs: Optional sampling configs for each draft.
                If provided, must have length n_drafts. Each draft will
                use its corresponding config for LLM calls.

        Returns:
            List of initial draft artefacts.
        """
        ...


class RetrievalResult:
    """Result from a retrieval query.

    Attributes:
        content: The retrieved text content.
        source_id: Source identifier (response ID or node ID).
        source_type: Whether this came from graph or raw response.
        relevance_score: Optional relevance score from retrieval.
    """

    __slots__ = ("content", "source_id", "source_type", "relevance_score")

    def __init__(
        self,
        content: str,
        source_id: str,
        source_type: str,
        relevance_score: float | None = None,
    ) -> None:
        self.content = content
        self.source_id = source_id
        self.source_type = source_type
        self.relevance_score = relevance_score

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary for serialization."""
        return {
            "content": self.content,
            "source_id": self.source_id,
            "source_type": self.source_type,
            "relevance_score": self.relevance_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> RetrievalResult:
        """Create from dictionary."""
        return cls(
            content=str(data["content"]),
            source_id=str(data["source_id"]),
            source_type=str(data["source_type"]),
            relevance_score=data.get("relevance_score") if data.get("relevance_score") is not None else None,
        )


class Retriever(Protocol):
    """Retrieves relevant context for denoising steps.

    Can retrieve from the argumentation graph, raw expert responses,
    or both (hybrid retrieval).
    """

    async def retrieve(
        self,
        query: str,
        top_k: int,
        graph: ArgumentationGraph | None = None,
        responses: Sequence[ExpertResponse] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve relevant content for the query.

        Args:
            query: The retrieval query (e.g., a gap or ambiguity to resolve).
            top_k: Maximum number of results to return.
            graph: Optional argumentation graph to retrieve from.
            responses: Optional raw expert responses to retrieve from.

        Returns:
            List of retrieval results, ranked by relevance.
        """
        ...


# ---------------------------------------------------------------------------
# Gap Identifier and Resolver (Agentic Pipeline)
# ---------------------------------------------------------------------------


class GapIdentifier(Protocol[T]):
    """Identifies gaps in a draft and generates queries to resolve them.

    This is part of the agentic denoising pipeline. A single LLM call
    analyzes the draft (and optional fitness feedback) to identify what
    is missing or weak, and generates targeted retrieval queries.
    """

    async def identify(
        self,
        draft: T,
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> list[IdentifiedGap]:
        """Identify gaps and generate retrieval queries.

        Args:
            draft: The current draft artefact.
            fitness_feedback: Optional feedback from fitness evaluation
                highlighting weak dimensions and specific issues.
            sampling: Optional sampling parameters for evolutionary diversity.

        Returns:
            List of identified gaps, each with a description and query.
        """
        ...


class GapResolver(Protocol[T]):
    """Resolves gaps by synthesizing retrieved content into the draft.

    This is the second part of the agentic denoising pipeline. It receives
    the draft, identified gaps, retrieved content, and fitness feedback,
    then produces a refined draft with gaps filled.
    """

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
        ...


# ---------------------------------------------------------------------------
# Denoiser (DEPRECATED - use GapIdentifier + GapResolver instead)
# ---------------------------------------------------------------------------


class Denoiser(Protocol[T]):
    """Performs one denoising step on a draft artefact.

    .. deprecated::
        Use `GapIdentifier` and `GapResolver` instead. The Denoiser protocol
        combines gap identification and resolution, which are now separate
        concerns in the agentic pipeline.

    A denoising step:
    1. Identifies gaps/ambiguities in the current draft
    2. Uses retrieved context and fitness feedback to inform refinement
    3. Produces a refined draft with reduced "noise"
    """

    def denoise(
        self,
        draft: T,
        retrieved_context: list[RetrievalResult],
        step: int,
        fitness_feedback: str | None = None,
    ) -> T:
        """Perform one denoising step.

        Args:
            draft: The current draft artefact.
            retrieved_context: Context retrieved for this step.
            step: Current step number (0-indexed).
            fitness_feedback: Optional feedback from fitness evaluation
                identifying weak dimensions and specific improvements.

        Returns:
            Refined draft artefact.
        """
        ...

    def identify_gaps(self, draft: T) -> list[str]:
        """Identify gaps or ambiguities in the draft.

        These become retrieval queries for the next denoising step.

        Args:
            draft: The current draft artefact.

        Returns:
            List of gap descriptions / retrieval queries.
        """
        ...


class Merger(Protocol[T]):
    """Merges multiple candidate artefacts into a final result.

    Handles reconciliation of conflicting information across
    parallel evolution trajectories.
    """

    async def merge(self, candidates: Sequence[DiffusionState[T]]) -> T:
        """Merge multiple candidates into a single artefact.

        Args:
            candidates: Final states from parallel evolution trajectories.

        Returns:
            Merged artefact incorporating the best from each candidate.
        """
        ...
