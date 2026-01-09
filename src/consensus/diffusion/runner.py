"""Test-Time Diffusion runner.

Implements the main TTD loop: generate parallel drafts, evolve each
through denoising steps with retrieval, then merge into final artefact.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Generic, Sequence, TypeVar

from consensus.diffusion.protocols import Denoiser, DraftGenerator, Merger, Retriever
from consensus.diffusion.state import DiffusionState
from consensus.domain.models import ArgumentationGraph, ExpertResponse

logger = logging.getLogger(__name__)

# Type variable for the artefact being refined
T = TypeVar("T")


@dataclass(frozen=True)
class TTDConfig:
    """Configuration for Test-Time Diffusion.

    Attributes:
        n_initial_drafts: Number of parallel candidate drafts to generate.
        n_denoise_steps: Number of denoising iterations per candidate.
        retrieval_top_k: Number of items to retrieve per denoising step.
        parallel_execution: Whether to execute trajectories in parallel.
    """

    n_initial_drafts: int = 3
    n_denoise_steps: int = 2
    retrieval_top_k: int = 5
    parallel_execution: bool = False  # Sequential by default for simplicity


class TTDRunner(Generic[T]):
    """Test-Time Diffusion runner for iterative refinement.

    Named TTDRunner (not TestTimeDiffusion) to avoid pytest collection.

    Implements the TTD-DR pattern from "Deep Researcher with Test-Time
    Diffusion" (arxiv.org/abs/2507.16075):
    1. Generate N initial drafts (parallel candidates)
    2. Each draft undergoes S denoising steps
    3. Each denoising step uses retrieval to inform refinement
    4. Final candidates are merged into a single artefact

    The class is generic over the artefact type T (ArgumentationGraph
    or Synthesis), with task-specific behavior provided by the
    injected protocols.
    """

    def __init__(
        self,
        draft_generator: DraftGenerator[T],
        denoiser: Denoiser[T],
        retriever: Retriever,
        merger: Merger[T],
        config: TTDConfig | None = None,
    ) -> None:
        """Initialize the TTD runner.

        Args:
            draft_generator: Generates initial draft candidates.
            denoiser: Performs denoising steps.
            retriever: Retrieves context for denoising.
            merger: Merges final candidates.
            config: TTD configuration parameters.
        """
        self._draft_generator = draft_generator
        self._denoiser = denoiser
        self._retriever = retriever
        self._merger = merger
        self._config = config or TTDConfig()

    @property
    def config(self) -> TTDConfig:
        """Return the TTD configuration."""
        return self._config

    def run(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph | None = None,
    ) -> T:
        """Execute the full TTD loop.

        Args:
            question: The question being addressed.
            responses: Expert responses to process.
            graph: Optional argumentation graph for retrieval (used when
                   generating synthesis from an existing graph).

        Returns:
            The final merged artefact.
        """
        logger.info(
            "Starting TTD run: %d drafts, %d steps each",
            self._config.n_initial_drafts,
            self._config.n_denoise_steps,
        )

        # Stage 1: Generate initial drafts
        initial_drafts = self._draft_generator.generate(
            question=question,
            responses=responses,
            n_drafts=self._config.n_initial_drafts,
        )

        # Initialize state for each trajectory
        states: list[DiffusionState[T]] = []
        for i, draft in enumerate(initial_drafts):
            state: DiffusionState[T] = DiffusionState(
                trajectory_id=f"traj_{uuid.uuid4().hex[:8]}",
                current_draft=draft,
                initial_draft=draft,
                total_steps=self._config.n_denoise_steps,
            )
            states.append(state)
            logger.debug("Initialized trajectory %d: %s", i, state.trajectory_id)

        # Stage 2: Evolve each trajectory through denoising steps
        for state in states:
            self._evolve_trajectory(state, responses, graph)

        # Stage 3: Merge final candidates
        logger.info("Merging %d final candidates", len(states))
        final_artefact = self._merger.merge(states)

        return final_artefact

    def _evolve_trajectory(
        self,
        state: DiffusionState[T],
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph | None,
    ) -> None:
        """Evolve a single trajectory through all denoising steps.

        Args:
            state: The trajectory state to evolve.
            responses: Expert responses for retrieval.
            graph: Optional graph for retrieval.
        """
        logger.debug(
            "Evolving trajectory %s through %d steps",
            state.trajectory_id,
            state.total_steps,
        )

        for step in range(state.total_steps):
            # Identify gaps in current draft
            gaps = self._denoiser.identify_gaps(state.current_draft)
            logger.debug("Step %d: identified %d gaps", step, len(gaps))

            # Retrieve context for each gap
            all_retrieved = []
            for gap in gaps[: self._config.retrieval_top_k]:  # Limit queries
                retrieved = self._retriever.retrieve(
                    query=gap,
                    top_k=self._config.retrieval_top_k,
                    graph=graph,
                    responses=responses,
                )
                all_retrieved.extend(retrieved)

            # Deduplicate retrieved items by source_id
            seen_sources: set[str] = set()
            unique_retrieved = []
            for item in all_retrieved:
                if item.source_id not in seen_sources:
                    seen_sources.add(item.source_id)
                    unique_retrieved.append(item)

            logger.debug(
                "Step %d: retrieved %d unique items",
                step,
                len(unique_retrieved),
            )

            # Denoise the draft
            refined = self._denoiser.denoise(
                draft=state.current_draft,
                retrieved_context=unique_retrieved,
                step=step,
            )

            # Record the step
            state.record_step(
                refined_draft=refined,
                gaps=gaps,
                queries=gaps[: self._config.retrieval_top_k],
                retrieved=unique_retrieved,
                changes_summary=f"Step {step}: refined based on {len(unique_retrieved)} retrieved items",
            )

        logger.debug("Trajectory %s evolution complete", state.trajectory_id)

    def run_single_trajectory(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph | None = None,
    ) -> tuple[T, DiffusionState[T]]:
        """Run a single trajectory (no parallel candidates, no merge).

        Useful for debugging or when only one candidate is desired.

        Args:
            question: The question being addressed.
            responses: Expert responses to process.
            graph: Optional graph for retrieval.

        Returns:
            Tuple of (final artefact, state with full trace).
        """
        # Generate single draft
        drafts = self._draft_generator.generate(
            question=question,
            responses=responses,
            n_drafts=1,
        )

        state: DiffusionState[T] = DiffusionState(
            trajectory_id=f"single_{uuid.uuid4().hex[:8]}",
            current_draft=drafts[0],
            initial_draft=drafts[0],
            total_steps=self._config.n_denoise_steps,
        )

        self._evolve_trajectory(state, responses, graph)

        return state.current_draft, state

