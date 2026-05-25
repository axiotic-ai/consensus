"""Best-of-N ensemble orchestration for CommitteeStrategy.

Runs N independent Committee pipelines in parallel, then selects the
best result by verification rate — or optionally merges the top results.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Sequence

from consensus.domain.models import ExpertResponse, PipelineResult

if TYPE_CHECKING:
    from consensus.summarise.strategies import CommitteeStrategy, SynthesisContext

logger = logging.getLogger(__name__)


def _verification_rate(result: PipelineResult) -> float:
    """Extract verification rate from a PipelineResult, defaulting to 0."""
    if result.verification_summary is not None:
        return result.verification_summary.verification_rate
    return 0.0


def _aggregate_cost_summaries(
    cost_summaries: list[dict | None],
    selected_idx: int,
) -> dict:
    """Aggregate cost summaries from N parallel runs."""
    per_run = []
    total_calls = 0
    total_input = 0
    total_output = 0

    for cs in cost_summaries:
        if cs is None:
            per_run.append({})
            continue
        per_run.append(cs)
        total_calls += cs.get("total_calls", 0)
        total_input += cs.get("total_input_tokens", 0)
        total_output += cs.get("total_output_tokens", 0)

    return {
        "total_calls": total_calls,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "n_runs": len(cost_summaries),
        "selected_run": selected_idx,
        "per_run_costs": per_run,
    }


async def run_best_of_n(
    strategy: CommitteeStrategy,
    context: SynthesisContext,
    responses: Sequence[ExpertResponse],
    n: int = 3,
    merge: bool = False,
) -> PipelineResult:
    """Run N independent Committee pipelines and select the best result.

    Args:
        strategy: The CommitteeStrategy instance (used for its run method).
        context: Synthesis context for the pipeline.
        responses: Expert responses to synthesise.
        n: Number of parallel runs.
        merge: If True, merge top 2 results instead of picking the best.

    Returns:
        The best (or merged) PipelineResult.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    logger.info("Best-of-N ensemble: launching %d parallel Committee runs", n)

    # Run N independent pipelines in parallel
    tasks = [strategy._run_single(context, responses) for _ in range(n)]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    # Filter out failures
    results: list[PipelineResult] = []
    for i, r in enumerate(raw_results):
        if isinstance(r, Exception):
            logger.warning("Ensemble run %d failed: %s", i, r)
        else:
            results.append(r)

    if not results:
        raise RuntimeError("All ensemble runs failed")

    # Score and rank by verification rate
    scored = sorted(
        enumerate(results),
        key=lambda pair: _verification_rate(pair[1]),
        reverse=True,
    )

    best_idx, best_result = scored[0]
    logger.info(
        "Best-of-N: selected run %d with verification rate %.3f "
        "(from %d successful runs)",
        best_idx,
        _verification_rate(best_result),
        len(results),
    )

    if merge and len(scored) >= 2:
        best_result = await _merge_top_two(scored[0][1], scored[1][1])
        logger.info(
            "Best-of-N: merged top 2 runs, verification rate %.3f",
            _verification_rate(best_result),
        )

    # Aggregate costs
    all_costs = [r.cost_summary for r in results]
    aggregated = _aggregate_cost_summaries(all_costs, best_idx)

    return replace(best_result, cost_summary=aggregated)


async def _merge_top_two(
    first: PipelineResult,
    second: PipelineResult,
) -> PipelineResult:
    """Merge the top two results using SynthesisMerger.

    Wraps each result's synthesis in a DiffusionState for compatibility
    with the existing merger interface.
    """
    from consensus.diffusion.state import DiffusionState
    from consensus.diffusion.synthesis_tasks import SynthesisMerger

    # Wrap syntheses in DiffusionState shells
    state_a = DiffusionState(
        trajectory_id="ensemble_0",
        current_draft=first.synthesis,
        initial_draft=first.synthesis,
    )
    state_b = DiffusionState(
        trajectory_id="ensemble_1",
        current_draft=second.synthesis,
        initial_draft=second.synthesis,
    )

    merger = SynthesisMerger()
    merged_synthesis = await merger.merge([state_a, state_b])

    # Return first result structure with merged synthesis
    return replace(first, synthesis=merged_synthesis)
