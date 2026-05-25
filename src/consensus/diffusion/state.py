"""State tracking for Test-Time Diffusion.

Provides data structures for tracking the evolution of drafts through
the denoising process, supporting audit trails and reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Generic, TypeVar, cast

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

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary for serialization."""
        return {
            "step_number": self.step_number,
            "timestamp": self.timestamp.isoformat(),
            "gaps_identified": self.gaps_identified,
            "retrieval_queries": self.retrieval_queries,
            "retrieved_items": [r.to_dict() for r in self.retrieved_items],
            "changes_summary": self.changes_summary,
            "fitness_evaluation": self.fitness_evaluation.to_dict() if self.fitness_evaluation else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> DenoiseStep:
        """Create from dictionary."""
        from consensus.diffusion.fitness import GraphFitnessEvaluation, SynthesisFitnessEvaluation

        fe_data = data.get("fitness_evaluation")
        fitness_evaluation: FitnessEvaluation | None = None
        if fe_data and isinstance(fe_data, dict):
            fe_type = fe_data.get("type")
            if fe_type == "graph":
                fitness_evaluation = GraphFitnessEvaluation.from_dict(fe_data)
            elif fe_type == "synthesis":
                fitness_evaluation = SynthesisFitnessEvaluation.from_dict(fe_data)

        return cls(
            step_number=int(data["step_number"]),  # type: ignore
            timestamp=datetime.fromisoformat(str(data["timestamp"])),
            gaps_identified=list(data.get("gaps_identified", [])),  # type: ignore
            retrieval_queries=list(data.get("retrieval_queries", [])),  # type: ignore
            retrieved_items=[RetrievalResult.from_dict(r) for r in data.get("retrieved_items", [])],  # type: ignore
            changes_summary=str(data.get("changes_summary", "")),
            fitness_evaluation=fitness_evaluation,
        )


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
    _final_fitness: FitnessEvaluation | None = field(default=None, repr=False)

    @property
    def current_step(self) -> int:
        """Return the current step number (0-indexed)."""
        return len(self.steps)

    @property
    def last_fitness_evaluation(self) -> FitnessEvaluation | None:
        """Return the final fitness evaluation if available, else the most recent step's."""
        if self._final_fitness is not None:
            return self._final_fitness
        for step in reversed(self.steps):
            if step.fitness_evaluation is not None:
                return step.fitness_evaluation
        return None

    def record_final_fitness(self, evaluation: FitnessEvaluation) -> None:
        """Record a post-refinement fitness evaluation for selection."""
        self._final_fitness = evaluation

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
                    score.dimension: score.score
                    for score in step.fitness_evaluation.all_scores()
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

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary for serialization."""
        from consensus.diffusion.state_io import serialize_artefact
        return {
            "trajectory_id": self.trajectory_id,
            "current_draft": serialize_artefact(self.current_draft),
            "initial_draft": serialize_artefact(self.initial_draft),
            "steps": [s.to_dict() for s in self.steps],
            "total_steps": self.total_steps,
            "is_complete": self.is_complete,
            "sampling_config": {
                "temperature": self.sampling_config.temperature,
                "top_p": self.sampling_config.top_p,
                "top_k": self.sampling_config.top_k,
            } if self.sampling_config else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object], artefact_type: str) -> DiffusionState[T]:
        """Create from dictionary.

        Args:
            data: Dictionary containing serialized state.
            artefact_type: "graph" or "synthesis" to determine how to deserialize drafts.
        """
        from consensus.diffusion.state_io import deserialize_artefact
        from consensus.config import SamplingConfig

        sampling_data = data.get("sampling_config")
        sampling_config: SamplingConfig | None = None
        if sampling_data and isinstance(sampling_data, dict):
            sampling_config = SamplingConfig(
                temperature=float(sampling_data["temperature"]),
                top_p=float(sampling_data["top_p"]),
                top_k=int(sampling_data["top_k"]),
            )

        state = cls(
            trajectory_id=str(data["trajectory_id"]),
            current_draft=deserialize_artefact(data["current_draft"], artefact_type),  # type: ignore
            initial_draft=deserialize_artefact(data["initial_draft"], artefact_type),  # type: ignore
            total_steps=int(data["total_steps"]),  # type: ignore
            sampling_config=sampling_config,
        )
        state.steps = [DenoiseStep.from_dict(s) for s in data.get("steps", [])]  # type: ignore
        state.is_complete = bool(data.get("is_complete", False))
        return state


@dataclass
class TTDStageState(Generic[T]):
    """Tracks the state of an entire TTD stage.

    Captures the current artefact version, the trajectory states, and
    stage-level metadata needed for audit and resumption.

    Attributes:
        stage: Stage identifier (e.g., "graph_extraction").
        artefact_type: "graph", "synthesis", or "narrative".
        prompt_version: Prompt/template version used for the stage.
        current_artefact: Latest artefact snapshot (may be None until completion).
        trajectories: Per-trajectory evolution state.
        updated_at: Last update timestamp.
        is_complete: Whether the stage finished and merged.
    """

    stage: str
    artefact_type: str
    prompt_version: str
    current_artefact: T | None
    trajectories: list[DiffusionState[T]] = field(default_factory=list)
    updated_at: datetime = field(default_factory=datetime.now)
    is_complete: bool = False

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary for serialization."""
        from consensus.diffusion.state_io import serialize_artefact
        return {
            "stage": self.stage,
            "artefact_type": self.artefact_type,
            "prompt_version": self.prompt_version,
            "current_artefact": (
                serialize_artefact(self.current_artefact)
                if self.current_artefact is not None
                else None
            ),
            "trajectories": [t.to_dict() for t in self.trajectories],
            "updated_at": self.updated_at.isoformat(),
            "is_complete": self.is_complete,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> TTDStageState[T]:
        """Create from dictionary."""
        from consensus.diffusion.state_io import deserialize_artefact

        artefact_type = str(data.get("artefact_type", "unknown"))
        current_data = data.get("current_artefact")
        current_artefact: T | None = None
        if isinstance(current_data, dict):
            current_artefact = cast(T, deserialize_artefact(current_data, artefact_type))

        trajectories_raw = data.get("trajectories", [])
        trajectories: list[DiffusionState[T]] = []
        if isinstance(trajectories_raw, list):
            trajectories = [
                DiffusionState.from_dict(t, artefact_type)
                for t in trajectories_raw
                if isinstance(t, dict)
            ]

        updated_at_raw = data.get("updated_at")
        updated_at = datetime.now()
        if updated_at_raw:
            updated_at = datetime.fromisoformat(str(updated_at_raw))

        return cls(
            stage=str(data.get("stage", "")),
            artefact_type=artefact_type,
            prompt_version=str(data.get("prompt_version", "")),
            current_artefact=current_artefact,
            trajectories=trajectories,
            updated_at=updated_at,
            is_complete=bool(data.get("is_complete", False)),
        )
