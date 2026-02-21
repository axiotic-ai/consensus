"""Cost tracking and budget controls for LLM calls.

Provides:
- CostTracker: records per-call token usage, grouped by pipeline stage
- estimate_pipeline_calls: pre-run estimation of total LLM calls
- BudgetExceeded: raised internally when budget is hit (caught by runner)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from consensus.diffusion.runner import TTDConfig

logger = logging.getLogger(__name__)


class BudgetExceeded(Exception):
    """Raised when the LLM call budget is exceeded."""


# ---------------------------------------------------------------------------
# Model Pricing Lookup
# ---------------------------------------------------------------------------
# Prices per 1K tokens.  Add new models here as needed.
# Source: OpenRouter pricing pages, retrieved 2026-02-21.

MODEL_PRICING: dict[str, tuple[float, float]] = {
    # (input_price_per_1k, output_price_per_1k)
    "google/gemini-2.5-flash-preview": (0.0005, 0.003),
    "google/gemini-2.5-flash": (0.00015, 0.0006),
    "google/gemini-2.5-flash:thinking": (0.00015, 0.0035),
    "google/gemini-2.5-pro": (0.00125, 0.01),
    "google/gemini-2.5-pro-preview": (0.00125, 0.01),
    "anthropic/claude-sonnet-4": (0.003, 0.015),
    "google/gemini-3-flash-preview": (0.0005, 0.003),
}


def get_model_pricing(model_name: str) -> tuple[float, float]:
    """Look up (input_price_per_1k, output_price_per_1k) for a model.

    Falls back to (0.0, 0.0) for unknown models.
    """
    return MODEL_PRICING.get(model_name, (0.0, 0.0))


@dataclass
class CostTracker:
    """Tracks LLM call counts and token usage across pipeline stages.

    No lock is needed: the pipeline is single-threaded async. Coroutines
    in an asyncio event loop run cooperatively — only one coroutine
    executes between await points, so shared mutable state is safe
    without synchronisation.
    """

    model_name: str = ""
    total_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    calls_by_stage: dict[str, int] = field(default_factory=dict)
    input_tokens_by_stage: dict[str, int] = field(default_factory=dict)
    output_tokens_by_stage: dict[str, int] = field(default_factory=dict)

    def record_call(
        self,
        stage: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        """Record a single LLM call with token usage.

        Args:
            stage: Pipeline stage name (e.g. "graph", "synthesis", "narrative").
            input_tokens: Number of prompt tokens consumed.
            output_tokens: Number of completion tokens consumed.
        """
        self.total_calls += 1
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.calls_by_stage[stage] = self.calls_by_stage.get(stage, 0) + 1
        self.input_tokens_by_stage[stage] = (
            self.input_tokens_by_stage.get(stage, 0) + input_tokens
        )
        self.output_tokens_by_stage[stage] = (
            self.output_tokens_by_stage.get(stage, 0) + output_tokens
        )

        # Periodic checkpoint every 50 calls
        if self.total_calls % 50 == 0:
            est = self.estimated_cost_usd()
            logger.info(
                "Cost checkpoint: %d calls, ~$%.2f estimated",
                self.total_calls, est,
            )

    def estimated_cost_usd(
        self,
        input_price_per_1k: float | None = None,
        output_price_per_1k: float | None = None,
    ) -> float:
        """Estimate total cost in USD based on token counts and prices.

        When prices are not supplied explicitly, looks up the model pricing
        table using ``self.model_name``.

        Args:
            input_price_per_1k: Price per 1,000 input tokens (overrides lookup).
            output_price_per_1k: Price per 1,000 output tokens (overrides lookup).

        Returns:
            Estimated cost in USD.
        """
        if input_price_per_1k is None or output_price_per_1k is None:
            lookup_in, lookup_out = get_model_pricing(self.model_name)
            if input_price_per_1k is None:
                input_price_per_1k = lookup_in
            if output_price_per_1k is None:
                output_price_per_1k = lookup_out
        return (
            self.total_input_tokens * input_price_per_1k / 1000.0
            + self.total_output_tokens * output_price_per_1k / 1000.0
        )

    def check_budget(
        self,
        max_calls: int | None = None,
        cost_budget_usd: float | None = None,
        input_price_per_1k: float | None = None,
        output_price_per_1k: float | None = None,
    ) -> bool:
        """Check whether budget limits have been exceeded.

        Returns:
            True if within budget, False if exceeded.
        """
        if max_calls is not None and self.total_calls >= max_calls:
            logger.warning(
                "LLM call budget exceeded: %d >= %d",
                self.total_calls,
                max_calls,
            )
            return False
        if cost_budget_usd is not None:
            current_cost = self.estimated_cost_usd(
                input_price_per_1k, output_price_per_1k
            )
            if current_cost >= cost_budget_usd:
                logger.warning(
                    "Cost budget exceeded: $%.4f >= $%.4f",
                    current_cost,
                    cost_budget_usd,
                )
                return False
        return True

    def log_stage_summary(self, stage: str) -> None:
        """Log summary for a completed stage."""
        logger.info(
            "Stage '%s' cost: calls=%d, input=%d tokens, output=%d tokens",
            stage,
            self.calls_by_stage.get(stage, 0),
            self.input_tokens_by_stage.get(stage, 0),
            self.output_tokens_by_stage.get(stage, 0),
        )

    def summary(self) -> dict:
        """Return a summary dict suitable for inclusion in PipelineResult."""
        return {
            "total_calls": self.total_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd(), 4),
            "model_name": self.model_name,
            "calls_by_stage": dict(self.calls_by_stage),
            "input_tokens_by_stage": dict(self.input_tokens_by_stage),
            "output_tokens_by_stage": dict(self.output_tokens_by_stage),
        }


def estimate_pipeline_calls(
    n_drafts: int,
    n_steps: int,
    n_experts: int,
) -> dict:
    """Estimate total LLM calls before running the pipeline.

    The TTD pipeline has three stages (graph, synthesis, narrative), each with:
    - Draft generation: N drafts × (E experts + 1 merge) → but actually 1 LLM call per draft
    - Per draft, per step: fitness_eval(1) + gap_identify(1) + gap_resolve(1) = 3
    - Merge: 1 call per stage

    Simplified formula per stage:
      drafts_gen = N (one LLM call per draft)
      evolution = N × S × 3 (fitness + gap_id + gap_resolve per step)
      merge = 1
      stage_total = N + N × S × 3 + 1

    Args:
        n_drafts: Number of parallel candidate drafts (N).
        n_steps: Number of denoising steps per candidate (S).
        n_experts: Number of expert responses (E) — currently unused in call count.

    Returns:
        Dict with per-stage and total estimates.
    """
    N = n_drafts
    S = n_steps

    # Per stage: N drafts + N*S*3 evolution calls + 1 merge
    per_stage = N + N * S * 3 + 1

    stages = {
        "graph": per_stage,
        "synthesis": per_stage,
        "narrative": per_stage,
    }
    total = sum(stages.values())

    return {
        "stages": stages,
        "total": total,
        "params": {
            "n_drafts": N,
            "n_steps": S,
            "n_experts": n_experts,
        },
    }
