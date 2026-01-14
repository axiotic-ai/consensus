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
from typing import TYPE_CHECKING, Generic, Sequence, TypeVar, Any

from consensus.config import SamplingConfig
from consensus.diffusion.protocols import (
    DraftGenerator,
    GapIdentifier,
    GapResolver,
    IdentifiedGap,
    Merger,
    Retriever,
)
from consensus.diffusion.state import DiffusionState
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

    n_initial_drafts: int = 5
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
    top_k_choices: tuple[int, ...] = (0, 20, 40, 100)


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
        """Initialize the TTD runner.

        Args:
            draft_generator: Generates initial draft candidates.
            gap_identifier: Identifies gaps and generates retrieval queries.
            retriever: Retrieves context for gap resolution.
            gap_resolver: Synthesizes retrieved content to fill gaps.
            merger: Merges final candidates.
            config: TTD configuration parameters.
            fitness_evaluator: Optional LLM-based fitness evaluator.
        """
        self._draft_generator = draft_generator
        self._gap_identifier = gap_identifier
        self._retriever = retriever
        self._gap_resolver = gap_resolver
        self._merger = merger
        self._config = config or TTDConfig()
        self._fitness_evaluator = fitness_evaluator

    @property
    def config(self) -> TTDConfig:
        """Return the TTD configuration."""
        return self._config

    async def run(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        stage: str | None = None,
        artefact_type: str | None = None,
    ) -> T:
        """Execute the full TTD loop.

        Args:
            question: The question being addressed.
            responses: Expert responses to process.
            graph: Optional argumentation graph for retrieval.
            checkpoint_manager: Optional manager for persistence.
            stage: Stage identifier for checkpointing.
            artefact_type: "graph" or "synthesis" for checkpointing.

        Returns:
            The final merged artefact.
        """
        logger.info(
            "Starting TTD run: %d drafts, %d steps each, fitness=%s",
            self._config.n_initial_drafts,
            self._config.n_denoise_steps,
            self._fitness_evaluator is not None,
        )

        # Generate sampling configs upfront (used for both draft generation and denoising)
        # This ensures each trajectory has consistent sampling throughout its lifecycle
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
            # Draft generator sets its own context per draft (draft_1, draft_2, etc.)
            initial_drafts = await self._draft_generator.generate(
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
            trajectory_id = f"traj_{i+1:02d}"  # Deterministic ID for checkpointing
            
            # Check for existing trajectory checkpoint
            if checkpoint_manager and stage and artefact_type:
                loaded_state = checkpoint_manager.load_trajectory(stage, trajectory_id, artefact_type)
                if loaded_state:
                    states.append(loaded_state)
                    logger.info("Resumed trajectory %s from checkpoint at step %d", trajectory_id, loaded_state.current_step)
                    continue

            # Use the same sampling config that was used for draft generation
            # This ensures consistency across the trajectory's lifecycle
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

        # Stage 2: Evolve each trajectory through denoising steps
        # Execute trajectories in parallel, each with its own context
        trajectory_tasks = []
        for state in states:
            if not state.is_complete:
                # Use create_task to give each trajectory its own context copy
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

        # Stage 3: NSGA-II selection (if enabled and fitness evaluator available)
        if (
            self._fitness_evaluator is not None
            and self._config.use_nsga2_selection
            and len(states) > 1
        ):
            states = await self._nsga2_select(states, question, responses)

        # Stage 4: Merge final candidates
        logger.info("Merging %d final candidates", len(states))
        set_llm_context(trajectory="final", phase="merge")
        final_artefact = await self._merger.merge(states)
        clear_llm_context()

        return final_artefact

    async def _evolve_trajectory(
        self,
        state: DiffusionState[T],
        question: str,
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph | None,
        checkpoint_manager: CheckpointManager | None = None,
        stage: str | None = None,
    ) -> None:
        """Evolve a single trajectory through all refinement steps.

        Uses the agentic pipeline:
        1. FitnessEvaluator (optional) - score and generate feedback
        2. GapIdentifier - find gaps and generate queries
        3. Retriever - execute queries
        4. GapResolver - synthesize content into draft

        Args:
            state: The trajectory state to evolve.
            question: The question being addressed.
            responses: Expert responses for retrieval.
            graph: Optional graph for retrieval.
            checkpoint_manager: Optional manager for persistence.
            stage: Stage identifier for checkpointing.
        """
        logger.debug(
            "Evolving trajectory %s from step %d to %d",
            state.trajectory_id,
            state.current_step,
            state.total_steps,
        )

        # Resume from current step
        for step in range(state.current_step, state.total_steps):
            # Set context for this trajectory and step
            set_llm_context(trajectory=state.trajectory_id, step=step)
            
            # Step 1: Evaluate fitness (optional)
            fitness_feedback: str | None = None
            fitness_evaluation: FitnessEvaluation | None = None

            if self._fitness_evaluator is not None and self._config.use_fitness_feedback:
                set_llm_context(phase="fitness_eval")
                fitness_evaluation = await self._fitness_evaluator.evaluate(
                    draft=state.current_draft,
                    responses=responses,
                    question=question,
                )
                fitness_feedback = fitness_evaluation.to_feedback()

                scores_str = ", ".join(
                    f"{s.dimension}={s.score}" 
                    for s in fitness_evaluation.all_scores()[:3]
                )
                logger.debug(
                    "Step %d fitness: %s",
                    step,
                    scores_str,
                )

            # Step 2: Identify gaps + generate queries (single LLM call)
            # Use trajectory's sampling config for evolutionary diversity
            set_llm_context(phase="gap_identify")
            identified_gaps = await self._gap_identifier.identify(
                draft=state.current_draft,
                fitness_feedback=fitness_feedback,
                sampling=state.sampling_config,
            )
            logger.debug("Step %d: identified %d gaps", step, len(identified_gaps))
            for gap in identified_gaps:
                logger.debug("  Gap: %s | Query: %s", gap.description, gap.query)

            # Step 3: Retrieve content for each query
            # Parallel retrieval
            retrieval_tasks = []
            for gap in identified_gaps[: self._config.retrieval_top_k]:  # Limit queries
                retrieval_tasks.append(
                    self._retriever.retrieve(
                        query=gap.query,
                        top_k=self._config.retrieval_top_k,
                        graph=graph,
                        responses=responses,
                    )
                )
            
            all_retrieved = []
            if retrieval_tasks:
                # Wrap in tasks for context isolation
                retrieval_results = await asyncio.gather(
                    *[asyncio.create_task(t) for t in retrieval_tasks]
                )
                for retrieved_list in retrieval_results:
                    all_retrieved.extend(retrieved_list)

            # Deduplicate retrieved items by source_id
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

            # Step 4: Resolve gaps (LLM call to synthesize content)
            # Use trajectory's sampling config for evolutionary diversity
            set_llm_context(phase="gap_resolve")
            refined = await self._gap_resolver.resolve(
                draft=state.current_draft,
                gaps=identified_gaps,
                retrieved=unique_retrieved,
                fitness_feedback=fitness_feedback,
                sampling=state.sampling_config,
            )

            # Build changes summary
            changes_summary = f"Step {step}: resolved {len(identified_gaps)} gaps using {len(unique_retrieved)} retrieved items"
            if fitness_evaluation is not None:
                weak_dims = [
                    s.dimension
                    for s in fitness_evaluation.weakest_dimensions(
                        threshold=self._config.fitness_threshold
                    )
                ]
                if weak_dims:
                    changes_summary += f"; addressed weak dimensions: {', '.join(weak_dims)}"

            # Record the step (convert IdentifiedGap to strings for audit trail)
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

            # Save checkpoint after each step
            if checkpoint_manager and stage:
                checkpoint_manager.save_trajectory(stage, state)

        clear_llm_context()
        logger.debug("Trajectory %s evolution complete", state.trajectory_id)

    async def _nsga2_select(
        self,
        states: list[DiffusionState[T]],
        question: str,
        responses: Sequence[ExpertResponse],
    ) -> list[DiffusionState[T]]:
        """Select candidates using NSGA-II Pareto ranking.

        Args:
            states: All evolved trajectory states.
            question: The question being addressed.
            responses: Expert responses for evaluation context.

        Returns:
            Selected states from the Pareto front.
        """
        from consensus.diffusion.fitness import nsga2_select

        if self._fitness_evaluator is None:
            return states

        # Evaluate final fitness for each candidate in parallel
        # Each evaluation needs its own context with the candidate's trajectory ID
        async def eval_candidate(state: DiffusionState[T]) -> FitnessEvaluation:
            set_llm_context(trajectory=state.trajectory_id, phase="nsga2_fitness")
            return await self._fitness_evaluator.evaluate(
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

        # Use NSGA-II to select from Pareto fronts
        selected = nsga2_select(
            candidates=states,
            evaluations=evaluations,
            n_select=None,  # Take all from front 0
        )

        logger.info(
            "NSGA-II selection: %d candidates -> %d from Pareto front",
            len(states),
            len(selected),
        )
        for s, _ in selected:
            logger.debug("  Selected trajectory: %s", s.trajectory_id)

        # Return just the states (not the evaluations)
        return [s for s, _ in selected]

    async def run_single_trajectory(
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
        drafts = await self._draft_generator.generate(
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

        await self._evolve_trajectory(state, question, responses, graph)

        return state.current_draft, state
