"""Committee RoundOrchestrator: wires rounds 1 → 2 → aggregation.

Manages parallel execution via asyncio.gather, checkpointing between rounds,
cost tracking, and graceful degradation on agent failure.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Sequence

from consensus.domain.models import ExpertResponse, Synthesis
from consensus.io.checkpoints import CheckpointManager
from consensus.llm.client import LLMClient
from consensus.llm.cost_tracker import CostTracker
from consensus.summarise.committee.aggregation import run_aggregation, run_two_pass_aggregation
from consensus.summarise.committee.models import (
    AgentClaim,
    CrossReviewResult,
    DeliberationRecord,
    PersonaConfig,
)
from consensus.summarise.committee.round_one import run_round_one
from consensus.summarise.committee.round_two import run_round_two
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.strategies import SynthesisContext

logger = logging.getLogger(__name__)


class RoundOrchestrator:
    """Orchestrates the committee deliberation rounds."""

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer_r1: PromptRenderer,
        prompt_renderer_r2: PromptRenderer,
        prompt_renderer_agg: PromptRenderer,
        personas: Sequence[PersonaConfig],
        max_claims_per_agent: int,
        cost_tracker: CostTracker,
        checkpoint_manager: CheckpointManager | None,
        two_pass: bool = False,
        prompt_renderer_pass1: PromptRenderer | None = None,
        prompt_renderer_pass2: PromptRenderer | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._renderer_r1 = prompt_renderer_r1
        self._renderer_r2 = prompt_renderer_r2
        self._renderer_agg = prompt_renderer_agg
        self._two_pass = two_pass
        self._renderer_pass1 = prompt_renderer_pass1
        self._renderer_pass2 = prompt_renderer_pass2
        self._personas = list(personas)
        self._max_claims = max_claims_per_agent
        self._cost_tracker = cost_tracker
        self._checkpoint_manager = checkpoint_manager

    async def orchestrate(
        self,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
        graph_summary: str | None = None,
        exclude_expert_responses: bool = False,
    ) -> tuple[Synthesis, DeliberationRecord]:
        """Run all three committee rounds and return Synthesis + record.

        Args:
            context: Synthesis context.
            responses: Expert responses.
            graph_summary: Optional compact graph text to inject into aggregation.
            exclude_expert_responses: If True, omit raw expert text from aggregation prompt.

        Returns:
            (synthesis, deliberation_record) tuple.
        """
        deliberation = await self.deliberate(context, responses)
        synthesis = await self.aggregate(
            deliberation, context, responses,
            graph_summary=graph_summary,
            exclude_expert_responses=exclude_expert_responses,
        )
        return synthesis, deliberation

    async def deliberate(
        self,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
    ) -> DeliberationRecord:
        """Run R1 (independent analysis) and R2 (cross-review), return deliberation record."""
        t0 = time.monotonic()

        # --- Round 1: Independent analysis (parallel) ---
        logger.info("Committee Round 1: independent analysis (%d agents)", len(self._personas))
        round1_results = await asyncio.gather(*[
            run_round_one(
                self._llm_client,
                self._renderer_r1,
                persona,
                context,
                responses,
                self._max_claims,
                self._cost_tracker,
            )
            for persona in self._personas
        ], return_exceptions=True)

        # Process results — handle failures gracefully
        round1_claims: list[tuple[AgentClaim, ...]] = []
        active_personas: list[PersonaConfig] = []
        failed_agents: list[str] = []
        for persona, result in zip(self._personas, round1_results):
            if isinstance(result, Exception):
                logger.warning("Round 1 agent %s failed: %s", persona.name, result)
                failed_agents.append(persona.name)
                continue
            if not result:
                logger.warning("Round 1 agent %s returned no claims", persona.name)
                failed_agents.append(persona.name)
                continue
            round1_claims.append(result)
            active_personas.append(persona)

        if len(active_personas) < 1:
            raise ValueError(
                f"Committee needs ≥1 agents but {len(active_personas)} succeeded in Round 1"
            )

        degraded = len(failed_agents) > 0
        if degraded:
            logger.warning(
                "Committee operating in degraded mode: agents %s failed",
                ", ".join(failed_agents),
            )

        for persona in active_personas:
            self._cost_tracker.log_stage_summary(f"committee_round1_{persona.name}")
        t1 = time.monotonic()
        logger.info("Round 1 complete: %d agents, %.1fs", len(active_personas), t1 - t0)

        # --- Round 2: Cross-review (parallel) ---
        if len(active_personas) < 2:
            logger.info("Committee Round 2: skipped (only %d agent)", len(active_personas))
            round2_reviews = [() for _ in active_personas]
        else:
            logger.info("Committee Round 2: cross-review")
            round2_results = await asyncio.gather(*[
                run_round_two(
                    self._llm_client,
                    self._renderer_r2,
                    active_personas[i],
                    round1_claims[i],
                    [c for j, c in enumerate(round1_claims) if j != i],
                    context,
                    responses,
                    self._cost_tracker,
                )
                for i in range(len(active_personas))
            ], return_exceptions=True)

            round2_reviews = []
            for persona, result in zip(active_personas, round2_results):
                if isinstance(result, Exception):
                    logger.error("Round 2 agent %s failed: %s", persona.name, result)
                    round2_reviews.append(())
                else:
                    round2_reviews.append(result)

        for persona in active_personas:
            self._cost_tracker.log_stage_summary(f"committee_round2_{persona.name}")
        t2 = time.monotonic()
        logger.info("Round 2 complete: %.1fs", t2 - t1)

        # --- Build deliberation record ---
        return DeliberationRecord(
            round_1_claims={
                p.name: c for p, c in zip(active_personas, round1_claims)
            },
            round_2_reviews={
                p.name: r for p, r in zip(active_personas, round2_reviews)
            },
            metadata={
                "num_agents": len(active_personas),
                "agent_names": [p.name for p in active_personas],
                "round1_duration_s": round(t1 - t0, 1),
                "round2_duration_s": round(t2 - t1, 1),
                "total_r1_claims": sum(len(c) for c in round1_claims),
                "total_r2_reviews": sum(len(r) for r in round2_reviews),
            },
        )

    async def aggregate(
        self,
        deliberation: DeliberationRecord,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
        graph_summary: str | None = None,
        exclude_expert_responses: bool = False,
    ) -> Synthesis:
        """Run the aggregation round to produce a final Synthesis.

        Args:
            deliberation: Full deliberation record from rounds 1 and 2.
            context: Synthesis context.
            responses: Expert responses.
            graph_summary: Optional compact graph text to inject into the prompt.

        Returns:
            Synthesis dataclass.
        """
        logger.info("Committee Aggregation: weaving deliberation into synthesis (two_pass=%s)", self._two_pass)
        t0 = time.monotonic()
        if self._two_pass and self._renderer_pass1 and self._renderer_pass2:
            synthesis = await run_two_pass_aggregation(
                self._llm_client,
                self._renderer_pass1,
                self._renderer_pass2,
                deliberation,
                context,
                responses,
                self._cost_tracker,
                graph_summary=graph_summary,
                exclude_expert_responses=exclude_expert_responses,
            )
        else:
            synthesis = await run_aggregation(
                self._llm_client,
                self._renderer_agg,
                deliberation,
                context,
                responses,
                self._cost_tracker,
                graph_summary=graph_summary,
                exclude_expert_responses=exclude_expert_responses,
            )

        self._cost_tracker.log_stage_summary("committee_aggregation")
        t1 = time.monotonic()
        logger.info("Aggregation complete: %.1fs", t1 - t0)

        return synthesis
