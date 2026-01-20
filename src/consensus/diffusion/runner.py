"""Test-Time Diffusion runner.

Implements the main TTD loop: generate parallel drafts, evolve each
through denoising steps with retrieval and fitness evaluation, then
merge into final artefact using NSGA-II selection.

Uses the agentic pipeline:
1. FitnessEvaluator - score draft on 6 dimensions
2. GapIdentifier - identify gaps and generate queries
3. Retriever - execute queries
4. GapResolver - synthesize retrieved content into draft
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Generic, Protocol, Sequence, TypeVar, Any

from consensus.config import SamplingConfig
from consensus.diffusion.protocols import (
    DraftGenerator,
    GapIdentifier,
    GapResolver,
    IdentifiedGap,
    Merger,
    Retriever,
)
from consensus.diffusion.state import DiffusionState, TTDStageState
from consensus.domain.models import ArgumentationGraph, ExpertResponse
from consensus.logging_utils import set_llm_context, clear_llm_context

if TYPE_CHECKING:
    from consensus.diffusion.fitness import FitnessEvaluator, FitnessEvaluation
    from consensus.io.checkpoints import CheckpointManager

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
        use_fitness_feedback: Whether to include fitness feedback in denoising.
        use_nsga2_selection: Whether to use NSGA-II for candidate selection.
        fitness_threshold: Minimum score (1-5) to consider a dimension "weak".
        randomize_sampling: Whether to use random sampling params per trajectory.
        temp_range: (min, max) temperature for random sampling.
        top_p_range: (min, max) top_p for random sampling.
        top_k_choices: Discrete top_k values to choose from.
    """

    n_initial_drafts: int = 3
    n_denoise_steps: int = 3
    retrieval_top_k: int = 25
    parallel_execution: bool = False  # Sequential by default for simplicity
    use_fitness_feedback: bool = True
    use_nsga2_selection: bool = True
    fitness_threshold: int = 3  # Dimensions scoring <= this get feedback
    # Sampling parameter randomization (as per TTD-DR paper)
    randomize_sampling: bool = True
    temp_range: tuple[float, float] = (0.5, 1.2)
    top_p_range: tuple[float, float] = (0.8, 1.0)
    top_k_choices: tuple[int, ...] = (40,)


@dataclass(frozen=True)
class TTDStageTasks(Generic[T]):
    """Bundle of TTD task implementations for a stage."""

    draft_generator: DraftGenerator[T]
    gap_identifier: GapIdentifier[T]
    retriever: Retriever
    gap_resolver: GapResolver[T]
    merger: Merger[T]
    prompt_version: str
    fitness_evaluator: "FitnessEvaluator[T] | None" = None


class TTDServices(Protocol):
    """Lifecycle hooks for logging and metrics."""

    async def on_stage_start(
        self,
        stage: str,
        artefact_type: str,
        prompt_version: str,
        n_drafts: int,
        n_steps: int,
    ) -> None:
        ...

    async def on_trajectory_start(
        self,
        stage: str,
        trajectory_id: str,
        sampling: SamplingConfig | None,
    ) -> None:
        ...

    async def on_step_complete(
        self,
        stage: str,
        trajectory_id: str,
        step: int,
        state: DiffusionState[object],
        changes_summary: str,
    ) -> None:
        ...

    async def on_stage_complete(
        self,
        stage: str,
        artefact_type: str,
        final_artefact: object,
    ) -> None:
        ...


class NoOpTTDServices:
    """Default no-op services implementation."""

    async def on_stage_start(
        self,
        stage: str,
        artefact_type: str,
        prompt_version: str,
        n_drafts: int,
        n_steps: int,
    ) -> None:
        return None

    async def on_trajectory_start(
        self,
        stage: str,
        trajectory_id: str,
        sampling: SamplingConfig | None,
    ) -> None:
        return None

    async def on_step_complete(
        self,
        stage: str,
        trajectory_id: str,
        step: int,
        state: DiffusionState[object],
        changes_summary: str,
    ) -> None:
        return None

    async def on_stage_complete(
        self,
        stage: str,
        artefact_type: str,
        final_artefact: object,
    ) -> None:
        return None


class TTDManager(Generic[T]):
    """Manages the TTD lifecycle and state for a single stage."""

    def __init__(
        self,
        tasks: TTDStageTasks[T],
        config: TTDConfig | None = None,
        services: TTDServices | None = None,
    ) -> None:
        self._tasks = tasks
        self._config = config or TTDConfig()
        self._services = services or NoOpTTDServices()
        self._stage_state: TTDStageState[T] | None = None
        self._trajectories: list[DiffusionState[T]] = []
        self._state_lock = asyncio.Lock()

    @property
    def stage_state(self) -> TTDStageState[T] | None:
        """Return the current stage state (if initialized)."""
        return self._stage_state

    async def run(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        stage: str | None = None,
        artefact_type: str | None = None,
    ) -> T:
        """Execute the full TTD loop for a single stage."""
        stage_id = stage or "unknown"
        artefact_id = artefact_type or "unknown"

        if checkpoint_manager and stage:
            loaded_stage = checkpoint_manager.load_stage_state(stage)
            if loaded_stage is not None:
                self._stage_state = loaded_stage

        if self._stage_state is None:
            self._stage_state = TTDStageState(
                stage=stage_id,
                artefact_type=artefact_id,
                prompt_version=self._tasks.prompt_version,
                current_artefact=None,
                trajectories=[],
                updated_at=datetime.now(),
                is_complete=False,
            )

        await self._services.on_stage_start(
            stage_id,
            artefact_id,
            self._tasks.prompt_version,
            self._config.n_initial_drafts,
            self._config.n_denoise_steps,
        )

        logger.info(
            "Starting TTD run: %d drafts, %d steps each, fitness=%s",
            self._config.n_initial_drafts,
            self._config.n_denoise_steps,
            self._tasks.fitness_evaluator is not None,
        )

        # Generate sampling configs upfront
        sampling_configs: list[SamplingConfig] | None = None
        if self._config.randomize_sampling:
            sampling_configs = [
                SamplingConfig.random(
                    temp_range=self._config.temp_range,
                    top_p_range=self._config.top_p_range,
                    top_k_choices=self._config.top_k_choices,
                )
                for _ in range(self._config.n_initial_drafts)
            ]
            logger.info(
                "Generated %d sampling configs for draft generation (temps: %s)",
                len(sampling_configs),
                [f"{s.temperature:.2f}" for s in sampling_configs],
            )

        # Stage 1: Generate or load initial drafts
        initial_drafts: list[T] = []
        if checkpoint_manager and stage and artefact_type:
            loaded_drafts = checkpoint_manager.load_initial_drafts(stage, artefact_type)
            if loaded_drafts:
                initial_drafts = loaded_drafts

        if not initial_drafts:
            initial_drafts = await self._tasks.draft_generator.generate(
                question=question,
                responses=responses,
                n_drafts=self._config.n_initial_drafts,
                sampling_configs=sampling_configs,
            )
            if checkpoint_manager and stage:
                checkpoint_manager.save_initial_drafts(stage, initial_drafts)

        # Initialize state for each trajectory
        states: list[DiffusionState[T]] = []
        for i, draft in enumerate(initial_drafts):
            trajectory_id = f"traj_{i+1:02d}"

            if checkpoint_manager and stage and artefact_type:
                loaded_state = checkpoint_manager.load_trajectory(stage, trajectory_id, artefact_type)
                if loaded_state:
                    states.append(loaded_state)
                    logger.info(
                        "Resumed trajectory %s from checkpoint at step %d",
                        trajectory_id,
                        loaded_state.current_step,
                    )
                    continue

            sampling = sampling_configs[i] if sampling_configs else None
            state: DiffusionState[T] = DiffusionState(
                trajectory_id=trajectory_id,
                current_draft=draft,
                initial_draft=draft,
                total_steps=self._config.n_denoise_steps,
                sampling_config=sampling,
            )
            states.append(state)

            if sampling:
                logger.debug(
                    "Initialized trajectory %d: %s (temp=%.2f, top_p=%.2f, top_k=%d)",
                    i,
                    state.trajectory_id,
                    sampling.temperature,
                    sampling.top_p,
                    sampling.top_k,
                )
            else:
                logger.debug("Initialized trajectory %d: %s", i, state.trajectory_id)

        self._trajectories = states
        await self._update_stage_state(
            current_artefact=initial_drafts[0] if initial_drafts else None,
            is_complete=False,
            checkpoint_manager=checkpoint_manager,
            stage=stage,
        )

        # Stage 2: Evolve each trajectory
        trajectory_tasks = []
        for state in states:
            if not state.is_complete:
                await self._services.on_trajectory_start(
                    stage_id,
                    state.trajectory_id,
                    state.sampling_config,
                )
                task = asyncio.create_task(
                    self._evolve_trajectory(
                        state=state,
                        question=question,
                        responses=responses,
                        graph=graph,
                        checkpoint_manager=checkpoint_manager,
                        stage=stage,
                    ),
                    name=f"trajectory_{state.trajectory_id}",
                )
                trajectory_tasks.append(task)

        if trajectory_tasks:
            await asyncio.gather(*trajectory_tasks)

        # Stage 3: NSGA-II selection
        if (
            self._tasks.fitness_evaluator is not None
            and self._config.use_nsga2_selection
            and len(states) > 1
        ):
            states = await self._nsga2_select(states, question, responses)

        # Stage 4: Merge final candidates
        logger.info("Merging %d final candidates", len(states))
        set_llm_context(trajectory="final", phase="merge")
        final_artefact = await self._tasks.merger.merge(states)
        clear_llm_context()

        await self._update_stage_state(
            current_artefact=final_artefact,
            is_complete=True,
            checkpoint_manager=checkpoint_manager,
            stage=stage,
        )
        await self._services.on_stage_complete(stage_id, artefact_id, final_artefact)

        return final_artefact

    async def _update_stage_state(
        self,
        current_artefact: T | None,
        is_complete: bool,
        checkpoint_manager: CheckpointManager | None,
        stage: str | None,
    ) -> None:
        if self._stage_state is None:
            return
        async with self._state_lock:
            self._stage_state.current_artefact = current_artefact
            self._stage_state.trajectories = self._trajectories
            self._stage_state.updated_at = datetime.now()
            self._stage_state.is_complete = is_complete
            if checkpoint_manager and stage:
                checkpoint_manager.save_stage_state(stage, self._stage_state)

    async def _evolve_trajectory(
        self,
        state: DiffusionState[T],
        question: str,
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph | None,
        checkpoint_manager: CheckpointManager | None = None,
        stage: str | None = None,
    ) -> None:
        logger.debug(
            "Evolving trajectory %s from step %d to %d",
            state.trajectory_id,
            state.current_step,
            state.total_steps,
        )

        for step in range(state.current_step, state.total_steps):
            set_llm_context(trajectory=state.trajectory_id, step=step)

            fitness_feedback: str | None = None
            fitness_evaluation: FitnessEvaluation | None = None

            if self._tasks.fitness_evaluator is not None and self._config.use_fitness_feedback:
                set_llm_context(phase="fitness_eval")
                fitness_evaluation = await self._tasks.fitness_evaluator.evaluate(
                    draft=state.current_draft,
                    responses=responses,
                    question=question,
                )
                fitness_feedback = fitness_evaluation.to_feedback()

                scores_str = ", ".join(
                    f"{s.dimension}={s.score}"
                    for s in fitness_evaluation.all_scores()[:3]
                )
                logger.debug("Step %d fitness: %s", step, scores_str)

            set_llm_context(phase="gap_identify")
            identified_gaps = await self._tasks.gap_identifier.identify(
                draft=state.current_draft,
                fitness_feedback=fitness_feedback,
                sampling=state.sampling_config,
            )
            logger.debug("Step %d: identified %d gaps", step, len(identified_gaps))
            for gap in identified_gaps:
                logger.debug("  Gap: %s | Query: %s", gap.description, gap.query)

            retrieval_tasks = []
            for gap in identified_gaps[: self._config.retrieval_top_k]:
                retrieval_tasks.append(
                    self._tasks.retriever.retrieve(
                        query=gap.query,
                        top_k=self._config.retrieval_top_k,
                        graph=graph,
                        responses=responses,
                    )
                )

            all_retrieved = []
            if retrieval_tasks:
                retrieval_results = await asyncio.gather(
                    *[asyncio.create_task(t) for t in retrieval_tasks]
                )
                for retrieved_list in retrieval_results:
                    all_retrieved.extend(retrieved_list)

            seen_sources: set[str] = set()
            unique_retrieved = []
            for item in all_retrieved:
                if item.source_id not in seen_sources:
                    seen_sources.add(item.source_id)
                    unique_retrieved.append(item)

            logger.debug(
                "Step %d: retrieved %d unique items from sources: %s",
                step,
                len(unique_retrieved),
                sorted(list(seen_sources)),
            )

            set_llm_context(phase="gap_resolve")
            refined = await self._tasks.gap_resolver.resolve(
                draft=state.current_draft,
                gaps=identified_gaps,
                retrieved=unique_retrieved,
                fitness_feedback=fitness_feedback,
                sampling=state.sampling_config,
            )

            changes_summary = (
                f"Step {step}: resolved {len(identified_gaps)} gaps using "
                f"{len(unique_retrieved)} retrieved items"
            )
            if fitness_evaluation is not None:
                weak_dims = [
                    s.dimension
                    for s in fitness_evaluation.weakest_dimensions(
                        threshold=self._config.fitness_threshold
                    )
                ]
                if weak_dims:
                    changes_summary += f"; addressed weak dimensions: {', '.join(weak_dims)}"

            gap_descriptions = [g.description for g in identified_gaps]
            queries = [g.query for g in identified_gaps[: self._config.retrieval_top_k]]

            state.record_step(
                refined_draft=refined,
                gaps=gap_descriptions,
                queries=queries,
                retrieved=unique_retrieved,
                changes_summary=changes_summary,
                fitness_evaluation=fitness_evaluation,
            )

            if checkpoint_manager and stage:
                # Save per-step checkpoint for evolution tracking
                checkpoint_manager.save_trajectory_step(stage, state)
                # Also save full trajectory state (overwrites previous)
                checkpoint_manager.save_trajectory(stage, state)

            await self._update_stage_state(
                current_artefact=state.current_draft,
                is_complete=False,
                checkpoint_manager=checkpoint_manager,
                stage=stage,
            )
            await self._services.on_step_complete(
                stage or "unknown",
                state.trajectory_id,
                step,
                state,
                changes_summary,
            )

        clear_llm_context()
        logger.debug("Trajectory %s evolution complete", state.trajectory_id)

    async def _nsga2_select(
        self,
        states: list[DiffusionState[T]],
        question: str,
        responses: Sequence[ExpertResponse],
    ) -> list[DiffusionState[T]]:
        from consensus.diffusion.fitness import nsga2_select

        if self._tasks.fitness_evaluator is None:
            return states

        async def eval_candidate(state: DiffusionState[T]) -> FitnessEvaluation:
            set_llm_context(trajectory=state.trajectory_id, phase="nsga2_fitness")
            return await self._tasks.fitness_evaluator.evaluate(
                draft=state.current_draft,
                responses=responses,
                question=question,
            )

        eval_tasks = []
        for state in states:
            task = asyncio.create_task(
                eval_candidate(state),
                name=f"nsga2_eval_{state.trajectory_id}",
            )
            eval_tasks.append(task)

        evaluations = await asyncio.gather(*eval_tasks)
        clear_llm_context()

        selected = nsga2_select(
            candidates=states,
            evaluations=evaluations,
            n_select=None,
        )

        logger.info(
            "NSGA-II selection: %d candidates -> %d from Pareto front",
            len(states),
            len(selected),
        )
        for s, _ in selected:
            logger.debug("  Selected trajectory: %s", s.trajectory_id)

        return [s for s, _ in selected]

    async def run_single_trajectory(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph | None = None,
    ) -> tuple[T, DiffusionState[T]]:
        drafts = await self._tasks.draft_generator.generate(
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

        self._trajectories = [state]
        self._stage_state = TTDStageState(
            stage="single_trajectory",
            artefact_type="unknown",
            prompt_version=self._tasks.prompt_version,
            current_artefact=drafts[0],
            trajectories=self._trajectories,
            updated_at=datetime.now(),
            is_complete=False,
        )

        await self._evolve_trajectory(state, question, responses, graph)

        await self._update_stage_state(
            current_artefact=state.current_draft,
            is_complete=True,
            checkpoint_manager=None,
            stage=None,
        )

        return state.current_draft, state


class TTDRunner(Generic[T]):
    """Test-Time Diffusion runner for iterative refinement.

    Named TTDRunner (not TestTimeDiffusion) to avoid pytest collection.

    Implements the TTD-DR pattern from "Deep Researcher with Test-Time
    Diffusion" (arxiv.org/abs/2507.16075) using an agentic pipeline:

    1. Generate N initial drafts (parallel candidates)
    2. Each draft undergoes S refinement steps:
       a. FitnessEvaluator scores the draft (optional)
       b. GapIdentifier finds gaps and generates queries
       c. Retriever executes queries
       d. GapResolver synthesizes content into draft
    3. Final candidates are ranked via NSGA-II and merged

    The class is generic over the artefact type T (ArgumentationGraph
    or Synthesis), with task-specific behavior provided by the
    injected protocols.
    """

    def __init__(
        self,
        draft_generator: DraftGenerator[T],
        gap_identifier: GapIdentifier[T],
        retriever: Retriever,
        gap_resolver: GapResolver[T],
        merger: Merger[T],
        config: TTDConfig | None = None,
        fitness_evaluator: FitnessEvaluator[T] | None = None,
    ) -> None:
        """Initialize the TTD runner (thin wrapper over TTDManager)."""
        self._config = config or TTDConfig()
        prompt_version = ""
        renderer = getattr(draft_generator, "_prompt_renderer", None)
        if renderer is not None and hasattr(renderer, "version"):
            prompt_version = renderer.version

        tasks = TTDStageTasks(
            draft_generator=draft_generator,
            gap_identifier=gap_identifier,
            retriever=retriever,
            gap_resolver=gap_resolver,
            merger=merger,
            prompt_version=prompt_version,
            fitness_evaluator=fitness_evaluator,
        )
        self._manager = TTDManager(tasks=tasks, config=self._config)

    @property
    def config(self) -> TTDConfig:
        """Return the TTD configuration."""
        return self._config

    @property
    def stage_state(self) -> TTDStageState[T] | None:
        """Return the last stage state produced by the manager."""
        return self._manager.stage_state

    async def run(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        stage: str | None = None,
        artefact_type: str | None = None,
    ) -> T:
        """Execute the full TTD loop (delegates to TTDManager)."""
        return await self._manager.run(
            question=question,
            responses=responses,
            graph=graph,
            checkpoint_manager=checkpoint_manager,
            stage=stage,
            artefact_type=artefact_type,
        )

    async def run_single_trajectory(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph | None = None,
    ) -> tuple[T, DiffusionState[T]]:
        """Run a single trajectory (delegates to TTDManager)."""
        return await self._manager.run_single_trajectory(
            question=question,
            responses=responses,
            graph=graph,
        )
