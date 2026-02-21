from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

from consensus.diffusion.protocols import IdentifiedGap, RetrievalResult
from consensus.diffusion.runner import TTDConfig, TTDManager, TTDStageTasks
from consensus.diffusion.state import DiffusionState, TTDStageState
from consensus.io.checkpoints import CheckpointManager
from consensus.summarise.pipeline import PipelineContext


class DummyDraftGenerator:
    async def generate(
        self,
        question: str,
        responses: Sequence[object],
        n_drafts: int,
        sampling_configs: Sequence[object] | None = None,
    ) -> list[str]:
        return [f"draft_{i}" for i in range(n_drafts)]


class DummyGapIdentifier:
    async def identify(
        self,
        draft: str,
        fitness_feedback: str | None = None,
        sampling: object | None = None,
    ) -> list[IdentifiedGap]:
        return [IdentifiedGap(description="gap", query="query")]


class DummyRetriever:
    async def retrieve(
        self,
        query: str,
        top_k: int,
        graph: object | None = None,
        responses: Sequence[object] | None = None,
    ) -> list[RetrievalResult]:
        return []


class DummyGapResolver:
    async def resolve(
        self,
        draft: str,
        gaps: list[IdentifiedGap],
        retrieved: list[RetrievalResult],
        fitness_feedback: str | None = None,
        sampling: object | None = None,
    ) -> str:
        return draft


class DummyMerger:
    async def merge(self, candidates: Sequence[DiffusionState[str]]) -> str:
        return candidates[0].current_draft


def _context() -> PipelineContext:
    return PipelineContext(
        study_id="study",
        round_id="r1",
        question_id="q1",
        question_text="question?",
        code_version="abc123",
        force_restart=True,
    )


def test_stage_state_round_trip(tmp_path) -> None:
    context = _context()
    manager = CheckpointManager(base_dir=tmp_path, context=context, force_restart=True)

    state = DiffusionState(
        trajectory_id="traj_01",
        current_draft="draft",
        initial_draft="draft",
        total_steps=1,
    )
    stage_state = TTDStageState(
        stage="narrative_generation",
        artefact_type="narrative",
        prompt_version="v1",
        current_artefact="draft",
        trajectories=[state],
        updated_at=datetime.now(timezone.utc),
        is_complete=False,
    )

    manager.save_stage_state("narrative_generation", stage_state)
    loaded = manager.load_stage_state("narrative_generation")

    assert loaded is not None
    assert loaded.stage == "narrative_generation"
    assert loaded.artefact_type == "narrative"
    assert loaded.prompt_version == "v1"
    assert loaded.current_artefact == "draft"
    assert len(loaded.trajectories) == 1
    assert loaded.trajectories[0].trajectory_id == "traj_01"


def test_manager_updates_stage_state(tmp_path) -> None:
    context = _context()
    checkpoint_manager = CheckpointManager(base_dir=tmp_path, context=context, force_restart=True)

    tasks = TTDStageTasks(
        draft_generator=DummyDraftGenerator(),
        gap_identifier=DummyGapIdentifier(),
        retriever=DummyRetriever(),
        gap_resolver=DummyGapResolver(),
        merger=DummyMerger(),
        prompt_version="test-v1",
        fitness_evaluator=None,
    )
    manager = TTDManager(tasks=tasks, config=TTDConfig(n_initial_drafts=1, n_denoise_steps=1, randomize_sampling=False))

    result = _run_manager(manager, checkpoint_manager)
    assert result == "draft_0"

    loaded = checkpoint_manager.load_stage_state("narrative_generation")
    assert loaded is not None
    assert loaded.is_complete is True
    assert loaded.current_artefact == "draft_0"
    assert len(loaded.trajectories) == 1
    assert loaded.trajectories[0].current_step == 1


def _run_manager(manager: TTDManager[str], checkpoint_manager: CheckpointManager) -> str:
    import asyncio

    async def _run() -> str:
        return await manager.run(
            question="question?",
            responses=["response"],
            graph=None,
            checkpoint_manager=checkpoint_manager,
            stage="narrative_generation",
            artefact_type="narrative",
        )

    return asyncio.run(_run())
