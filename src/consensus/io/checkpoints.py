"""Checkpoint management for the synthesis pipeline.

Handles persisting and loading intermediate states of the pipeline
and individual evolution trajectories to disk.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Sequence, TypeVar, TYPE_CHECKING

from consensus.io.yaml_io import load_yaml, save_yaml

if TYPE_CHECKING:
    from consensus.summarise.pipeline import PipelineContext
    from consensus.diffusion.state import DiffusionState

logger = logging.getLogger(__name__)

T = TypeVar("T")

class CheckpointManager:
    """Manages synthesis process checkpoints.

    Checkpoint structure:
    artefacts/.checkpoints/<study_id>/<round_id>/<question_id>/
        ├── graph_extraction/
        │   ├── initial_drafts.yaml
        │   └── trajectories/
        │       └── <trajectory_id>.yaml
        └── synthesis_generation/
            ├── initial_drafts.yaml
            └── trajectories/
                └── <trajectory_id>.yaml
    """

    def __init__(
        self,
        base_dir: Path,
        context: PipelineContext,
        force_restart: bool = False,
    ) -> None:
        """Initialize checkpoint manager.

        Args:
            base_dir: Base directory for checkpoints (e.g. artefacts/.checkpoints).
            context: Pipeline context for the current run.
            force_restart: If True, clear existing checkpoints for this context.
        """
        self._base_dir = base_dir / context.study_id / context.round_id / context.question_id
        self._force_restart = force_restart

        if force_restart:
            self.clear_checkpoints()

    def clear_checkpoints(self) -> None:
        """Clear all checkpoints for the current context."""
        if self._base_dir.exists():
            logger.info("Clearing existing checkpoints at %s due to force_restart", self._base_dir)
            import shutil
            shutil.rmtree(self._base_dir)
        else:
            logger.debug("No checkpoints found at %s to clear", self._base_dir)

    def _get_stage_dir(self, stage: str) -> Path:
        """Get directory for a pipeline stage."""
        stage_dir = self._base_dir / stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        return stage_dir

    def _get_trajectories_dir(self, stage: str) -> Path:
        """Get directory for trajectory checkpoints in a stage."""
        traj_dir = self._get_stage_dir(stage) / "trajectories"
        traj_dir.mkdir(parents=True, exist_ok=True)
        return traj_dir

    def save_initial_drafts(self, stage: str, drafts: Sequence[Any]) -> None:
        """Save initial drafts for a stage.

        Args:
            stage: Stage identifier ("graph_extraction" or "synthesis_generation").
            drafts: Sequence of initial draft artefacts.
        """
        from consensus.diffusion.state_io import serialize_artefact
        
        path = self._get_stage_dir(stage) / "initial_drafts.yaml"
        data = [serialize_artefact(d) for d in drafts]
        save_yaml(data, path)
        logger.debug("Saved %d initial drafts for stage '%s' to %s", len(drafts), stage, path)

    def load_initial_drafts(self, stage: str, artefact_type: str) -> list[Any] | None:
        """Load initial drafts for a stage if they exist.

        Args:
            stage: Stage identifier.
            artefact_type: "graph" or "synthesis".

        Returns:
            List of drafts or None if no checkpoint exists.
        """
        from consensus.diffusion.state_io import deserialize_artefact

        path = self._get_stage_dir(stage) / "initial_drafts.yaml"
        if not path.exists():
            return None

        try:
            data = load_yaml(path)
            drafts = [deserialize_artefact(d, artefact_type) for d in data]
            logger.info("Loaded %d initial drafts for stage '%s' from checkpoint", len(drafts), stage)
            return drafts
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning("Failed to load initial drafts from %s: %s", path, e)
            return None

    def save_trajectory(self, stage: str, state: DiffusionState[Any]) -> None:
        """Save state of a single trajectory.

        Args:
            stage: Stage identifier.
            state: DiffusionState to persist.
        """
        path = self._get_trajectories_dir(stage) / f"{state.trajectory_id}.yaml"
        save_yaml(state.to_dict(), path)
        logger.debug("Saved trajectory checkpoint: %s (stage=%s)", state.trajectory_id, stage)

    def save_trajectory_step(self, stage: str, state: DiffusionState[Any]) -> None:
        """Save trajectory state at current step for evolution tracking.

        Creates per-step checkpoint files to allow inspection of how each
        candidate evolved across iterations. Files are saved as:
        trajectories/<trajectory_id>/step_<N>.yaml

        Args:
            stage: Stage identifier.
            state: DiffusionState to persist (uses current_step for naming).
        """
        traj_step_dir = self._get_trajectories_dir(stage) / state.trajectory_id
        traj_step_dir.mkdir(parents=True, exist_ok=True)
        step_num = state.current_step
        path = traj_step_dir / f"step_{step_num:02d}.yaml"
        save_yaml(state.to_dict(), path)
        logger.debug(
            "Saved trajectory step checkpoint: %s step %d (stage=%s)",
            state.trajectory_id, step_num, stage
        )

    def load_trajectory(self, stage: str, trajectory_id: str, artefact_type: str) -> DiffusionState[Any] | None:
        """Load a trajectory state if it exists.

        Args:
            stage: Stage identifier.
            trajectory_id: Unique identifier for the trajectory.
            artefact_type: "graph" or "synthesis".

        Returns:
            DiffusionState or None if no checkpoint exists.
        """
        from consensus.diffusion.state import DiffusionState

        path = self._get_trajectories_dir(stage) / f"{trajectory_id}.yaml"
        if not path.exists():
            return None

        try:
            data = load_yaml(path)
            state = DiffusionState.from_dict(data, artefact_type)
            logger.debug("Loaded trajectory checkpoint: %s (stage=%s)", trajectory_id, stage)
            return state
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning("Failed to load trajectory %s from %s: %s", trajectory_id, path, e)
            return None

    def save_stage_state(self, stage: str, state: "TTDStageState[Any]") -> None:
        """Save the stage-level TTD state."""
        path = self._get_stage_dir(stage) / "state.yaml"
        save_yaml(state.to_dict(), path)
        logger.debug("Saved stage state: %s (stage=%s)", path, stage)

    def load_stage_state(self, stage: str) -> "TTDStageState[Any] | None":
        """Load the stage-level TTD state if it exists."""
        from consensus.diffusion.state import TTDStageState

        path = self._get_stage_dir(stage) / "state.yaml"
        if not path.exists():
            return None

        try:
            data = load_yaml(path)
            state = TTDStageState.from_dict(data)
            logger.debug("Loaded stage state: %s (stage=%s)", path, stage)
            return state
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning("Failed to load stage state from %s: %s", path, e)
            return None

    def list_trajectories(self, stage: str) -> list[str]:
        """List all saved trajectory IDs for a stage."""
        traj_dir = self._get_trajectories_dir(stage)
        return [p.stem for p in traj_dir.glob("*.yaml") if p.name != "initial_drafts.yaml"]

