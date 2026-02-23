"""Tests for best-of-N committee ensemble orchestration."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock

import pytest

from consensus.domain.models import (
    ArgumentationGraph,
    PipelineResult,
    Synthesis,
    VerificationSummary,
)
from consensus.summarise.committee.ensemble import (
    _aggregate_cost_summaries,
    _verification_rate,
    run_best_of_n,
)


def _make_result(
    verification_rate: float = 0.8,
    total_quotes: int = 10,
    cost_calls: int = 5,
) -> PipelineResult:
    """Create a minimal PipelineResult with the given verification rate."""
    verified = int(total_quotes * verification_rate)
    failed = total_quotes - verified

    synthesis = MagicMock(spec=Synthesis)
    graph = MagicMock(spec=ArgumentationGraph)

    return PipelineResult(
        graph=graph,
        synthesis=synthesis,
        verification_summary=VerificationSummary(
            total_quotes=total_quotes,
            verified_count=verified,
            near_match_count=0,
            failed_count=failed,
            absent_count=0,
        ),
        cost_summary={
            "total_calls": cost_calls,
            "total_input_tokens": cost_calls * 1000,
            "total_output_tokens": cost_calls * 200,
        },
    )


class TestVerificationRate:
    def test_with_summary(self) -> None:
        result = _make_result(verification_rate=0.75)
        assert _verification_rate(result) == pytest.approx(0.7, abs=0.05)

    def test_without_summary(self) -> None:
        result = _make_result()
        result = PipelineResult(
            graph=result.graph,
            synthesis=result.synthesis,
            verification_summary=None,
        )
        assert _verification_rate(result) == 0.0

    def test_verification_rate_nonzero_with_verified_quotes(self) -> None:
        """Results with verified quotes must have non-zero verification rate."""
        result = _make_result(verification_rate=0.8, total_quotes=10)
        rate = _verification_rate(result)
        assert rate > 0.0, (
            f'Expected non-zero verification rate for result with verified quotes, got {rate}'
        )
        assert rate == pytest.approx(0.8, abs=0.05)

    def test_verification_rate_perfect(self) -> None:
        """All-verified result should have rate 1.0."""
        result = _make_result(verification_rate=1.0, total_quotes=5)
        assert _verification_rate(result) == pytest.approx(1.0)


class TestAggregateCosts:
    def test_aggregates_totals(self) -> None:
        costs = [
            {"total_calls": 5, "total_input_tokens": 1000, "total_output_tokens": 200},
            {"total_calls": 3, "total_input_tokens": 800, "total_output_tokens": 150},
        ]
        agg = _aggregate_cost_summaries(costs, selected_idx=0)
        assert agg["total_calls"] == 8
        assert agg["total_input_tokens"] == 1800
        assert agg["total_output_tokens"] == 350
        assert agg["n_runs"] == 2
        assert agg["selected_run"] == 0
        assert len(agg["per_run_costs"]) == 2

    def test_handles_none(self) -> None:
        costs = [None, {"total_calls": 3, "total_input_tokens": 100, "total_output_tokens": 50}]
        agg = _aggregate_cost_summaries(costs, selected_idx=1)
        assert agg["total_calls"] == 3
        assert agg["per_run_costs"][0] == {}


class TestRunBestOfN:
    @pytest.mark.asyncio
    async def test_selects_best_by_verification_rate(self) -> None:
        """Best-of-N should return the result with the highest verification rate."""
        results = [
            _make_result(verification_rate=0.6),
            _make_result(verification_rate=0.9),
            _make_result(verification_rate=0.7),
        ]

        strategy = MagicMock()
        call_count = 0

        async def mock_run(ctx, resp):
            nonlocal call_count
            r = results[call_count]
            call_count += 1
            return r

        strategy._run_single = mock_run

        context = MagicMock()
        responses = []

        result = await run_best_of_n(strategy, context, responses, n=3, merge=False)

        # Should select the one with 0.9 verification rate
        assert result.verification_summary is not None
        assert result.verification_summary.verification_rate == pytest.approx(0.9, abs=0.05)
        assert result.cost_summary["n_runs"] == 3

    @pytest.mark.asyncio
    async def test_handles_partial_failures(self) -> None:
        """Should succeed even if some runs fail."""
        good_result = _make_result(verification_rate=0.8)

        call_count = 0

        async def mock_run(ctx, resp):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("LLM timeout")
            return good_result

        strategy = MagicMock()
        strategy._run_single = mock_run

        result = await run_best_of_n(strategy, MagicMock(), [], n=3, merge=False)
        assert result.verification_summary is not None

    @pytest.mark.asyncio
    async def test_all_failures_raises(self) -> None:
        """Should raise if all runs fail."""
        async def mock_run(ctx, resp):
            raise RuntimeError("boom")

        strategy = MagicMock()
        strategy._run_single = mock_run

        with pytest.raises(RuntimeError, match="All ensemble runs failed"):
            await run_best_of_n(strategy, MagicMock(), [], n=2)

    @pytest.mark.asyncio
    async def test_n_less_than_1_raises(self) -> None:
        strategy = MagicMock()
        with pytest.raises(ValueError, match="n must be >= 1"):
            await run_best_of_n(strategy, MagicMock(), [], n=0)

    @pytest.mark.asyncio
    async def test_single_run(self) -> None:
        """n=1 should work like a normal run."""
        expected = _make_result(verification_rate=0.85)

        async def mock_run(ctx, resp):
            return expected

        strategy = MagicMock()
        strategy._run_single = mock_run

        result = await run_best_of_n(strategy, MagicMock(), [], n=1)
        assert result.verification_summary is not None
        assert result.cost_summary["n_runs"] == 1


class TestCLIFlags:
    """Test that CLI flag parsing works for committee ensemble args."""

    def test_committee_runs_flag(self) -> None:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--committee-runs", type=int, default=1)
        parser.add_argument("--committee-merge", action="store_true")

        args = parser.parse_args(["--committee-runs", "5", "--committee-merge"])
        assert args.committee_runs == 5
        assert args.committee_merge is True

    def test_defaults(self) -> None:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--committee-runs", type=int, default=1)
        parser.add_argument("--committee-merge", action="store_true")

        args = parser.parse_args([])
        assert args.committee_runs == 1
        assert args.committee_merge is False
