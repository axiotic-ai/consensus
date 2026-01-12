"""Protocol definitions for TTD components.

These protocols define the interfaces for pluggable components in the
Test-Time Diffusion pipeline. Task-specific implementations (graph extraction,
synthesis generation) implement these protocols.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Sequence, TypeVar

if TYPE_CHECKING:
    from consensus.domain.models import ArgumentationGraph, ExpertResponse
    from consensus.diffusion.state import DiffusionState

# Type variable for the artefact being refined (ArgumentationGraph or Synthesis)
T = TypeVar("T")


class DraftGenerator(Protocol[T]):
    """Generates initial draft artefacts from expert responses.

    Implementations produce N candidate drafts that will be refined
    through the denoising process.
    """

    def generate(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        n_drafts: int,
    ) -> list[T]:
        """Generate initial draft artefacts.

        Args:
            question: The question being addressed.
            responses: Expert responses to extract from.
            n_drafts: Number of parallel draft candidates to generate.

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


class Retriever(Protocol):
    """Retrieves relevant context for denoising steps.

    Can retrieve from the argumentation graph, raw expert responses,
    or both (hybrid retrieval).
    """

    def retrieve(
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


class Denoiser(Protocol[T]):
    """Performs one denoising step on a draft artefact.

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

    def merge(self, candidates: Sequence[DiffusionState[T]]) -> T:
        """Merge multiple candidates into a single artefact.

        Args:
            candidates: Final states from parallel evolution trajectories.

        Returns:
            Merged artefact incorporating the best from each candidate.
        """
        ...


