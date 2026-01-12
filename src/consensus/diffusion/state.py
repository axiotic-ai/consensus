"""State tracking for Test-Time Diffusion.

Provides data structures for tracking the evolution of drafts through
the denoising process, supporting audit trails and reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Generic, TypeVar

from consensus.diffusion.protocols import RetrievalResult

if TYPE_CHECKING:
    from consensus.config import SamplingConfig
    from consensus.diffusion.fitness import FitnessEvaluation

# Type variable for the artefact being refined
T = TypeVar("T")


@dataclass
class DenoiseStep:
    """Record of a single denoising step for audit trail.

    Captures what gaps were identified, what was retrieved, what
    fitness scores were achieved, and what changes were made.

    Attributes:
        step_number: The step index (0-based).
        timestamp: When this step was executed.
        gaps_identified: Gaps/ambiguities found in the draft.
        retrieval_queries: Queries sent to the retriever.
        retrieved_items: Items retrieved for this step.
        changes_summary: Human-readable summary of changes made.
        fitness_evaluation: Optional fitness scores from LLM judge.
    """

    step_number: int
    timestamp: datetime
    gaps_identified: list[str] = field(default_factory=list)
    retrieval_queries: list[str] = field(default_factory=list)
    retrieved_items: list[RetrievalResult] = field(default_factory=list)
    changes_summary: str = ""
    fitness_evaluation: FitnessEvaluation | None = None


@dataclass
class DiffusionState(Generic[T]):
    """Tracks the state of a single evolution trajectory.

    Each parallel candidate maintains its own DiffusionState, which
    records the draft at each step and the denoising trace.

    Attributes:
        trajectory_id: Unique identifier for this trajectory.
        current_draft: The current version of the artefact.
        initial_draft: The starting draft (step 0).
        steps: History of denoising steps applied.
        total_steps: Total number of denoising steps to run.
        is_complete: Whether all denoising steps have been applied.
        sampling_config: LLM sampling parameters for this trajectory.
            Each trajectory can have different sampling params for
            evolutionary diversity (as per TTD-DR paper).
    """

    trajectory_id: str
    current_draft: T
    initial_draft: T
    steps: list[DenoiseStep] = field(default_factory=list)
    total_steps: int = 0
    is_complete: bool = False
    sampling_config: SamplingConfig | None = None

    @property
    def current_step(self) -> int:
        """Return the current step number (0-indexed)."""
        return len(self.steps)

    def record_step(
        self,
        refined_draft: T,
        gaps: list[str],
        queries: list[str],
        retrieved: list[RetrievalResult],
        changes_summary: str,
        fitness_evaluation: FitnessEvaluation | None = None,
    ) -> None:
        """Record a completed denoising step.

        Args:
            refined_draft: The draft after this denoising step.
            gaps: Gaps identified before retrieval.
            queries: Retrieval queries used.
            retrieved: Items retrieved.
            changes_summary: Summary of changes made.
            fitness_evaluation: Optional fitness scores from this step.
        """
        step = DenoiseStep(
            step_number=self.current_step,
            timestamp=datetime.now(),
            gaps_identified=gaps,
            retrieval_queries=queries,
            retrieved_items=retrieved,
            changes_summary=changes_summary,
            fitness_evaluation=fitness_evaluation,
        )
        self.steps.append(step)
        self.current_draft = refined_draft

        if self.current_step >= self.total_steps:
            self.is_complete = True

    def get_sampling_info(self) -> dict[str, float | int] | None:
        """Return sampling config as a dict if set.

        Returns:
            Dict with temperature, top_p, top_k or None if no config.
        """
        if self.sampling_config is None:
            return None
        return {
            "temperature": self.sampling_config.temperature,
            "top_p": self.sampling_config.top_p,
            "top_k": self.sampling_config.top_k,
        }

    def get_trace(self) -> list[dict[str, object]]:
        """Return a serializable trace of the evolution.

        Useful for audit logs and debugging.

        Returns:
            List of step records as dictionaries.
        """
        trace: list[dict[str, object]] = []
        for step in self.steps:
            step_trace: dict[str, object] = {
                "step": step.step_number,
                "timestamp": step.timestamp.isoformat(),
                "gaps_count": len(step.gaps_identified),
                "retrieved_count": len(step.retrieved_items),
                "changes_summary": step.changes_summary,
            }

            # Include fitness scores if available
            if step.fitness_evaluation is not None:
                step_trace["fitness"] = {
                    "groundedness": step.fitness_evaluation.groundedness.score,
                    "coverage": step.fitness_evaluation.coverage.score,
                    "atomicity": step.fitness_evaluation.atomicity.score,
                    "non_redundancy": step.fitness_evaluation.non_redundancy.score,
                    "relation_coherence": step.fitness_evaluation.relation_coherence.score,
                    "dissent_preservation": step.fitness_evaluation.dissent_preservation.score,
                }

            trace.append(step_trace)
        return trace

    def get_fitness_history(self) -> list[dict[str, int]]:
        """Return fitness scores across all steps.

        Useful for tracking improvement over the evolution.

        Returns:
            List of fitness score dicts per step.
        """
        history: list[dict[str, int]] = []
        for step in self.steps:
            if step.fitness_evaluation is not None:
                history.append({
                    s.dimension: s.score
                    for s in step.fitness_evaluation.all_scores()
                })
        return history
