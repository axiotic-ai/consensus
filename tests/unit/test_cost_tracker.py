"""Tests for cost tracking and budget controls."""

from __future__ import annotations

import pytest

from consensus.llm.cost_tracker import CostTracker, estimate_pipeline_calls


class TestCostTracker:
    """Tests for CostTracker call recording and totals."""

    def test_initial_state(self) -> None:
        tracker = CostTracker()
        assert tracker.total_calls == 0
        assert tracker.total_input_tokens == 0
        assert tracker.total_output_tokens == 0
        assert tracker.calls_by_stage == {}

    def test_record_single_call(self) -> None:
        tracker = CostTracker()
        tracker.record_call("graph", input_tokens=100, output_tokens=50)
        assert tracker.total_calls == 1
        assert tracker.total_input_tokens == 100
        assert tracker.total_output_tokens == 50
        assert tracker.calls_by_stage == {"graph": 1}

    def test_record_multiple_stages(self) -> None:
        tracker = CostTracker()
        tracker.record_call("graph", input_tokens=100, output_tokens=50)
        tracker.record_call("graph", input_tokens=200, output_tokens=100)
        tracker.record_call("synthesis", input_tokens=300, output_tokens=150)
        assert tracker.total_calls == 3
        assert tracker.total_input_tokens == 600
        assert tracker.total_output_tokens == 300
        assert tracker.calls_by_stage == {"graph": 2, "synthesis": 1}
        assert tracker.input_tokens_by_stage == {"graph": 300, "synthesis": 300}
        assert tracker.output_tokens_by_stage == {"graph": 150, "synthesis": 150}

    def test_summary(self) -> None:
        tracker = CostTracker()
        tracker.record_call("graph", 100, 50)
        tracker.record_call("narrative", 200, 100)
        summary = tracker.summary()
        assert summary["total_calls"] == 2
        assert summary["total_input_tokens"] == 300
        assert summary["total_output_tokens"] == 150
        assert summary["calls_by_stage"] == {"graph": 1, "narrative": 1}


class TestCostEstimation:
    """Tests for estimated_cost_usd."""

    def test_zero_tokens(self) -> None:
        tracker = CostTracker()
        assert tracker.estimated_cost_usd(0.01, 0.03) == 0.0

    def test_cost_calculation(self) -> None:
        tracker = CostTracker()
        tracker.record_call("graph", input_tokens=1000, output_tokens=1000)
        # 1000 input tokens at $0.01/1k = $0.01
        # 1000 output tokens at $0.03/1k = $0.03
        cost = tracker.estimated_cost_usd(0.01, 0.03)
        assert abs(cost - 0.04) < 1e-9

    def test_cost_scales_linearly(self) -> None:
        tracker = CostTracker()
        tracker.record_call("graph", input_tokens=5000, output_tokens=2000)
        cost = tracker.estimated_cost_usd(0.01, 0.03)
        expected = 5000 * 0.01 / 1000 + 2000 * 0.03 / 1000  # 0.05 + 0.06 = 0.11
        assert abs(cost - expected) < 1e-9


class TestBudgetGate:
    """Tests for budget checking."""

    def test_within_call_budget(self) -> None:
        tracker = CostTracker()
        tracker.record_call("graph", 100, 50)
        assert tracker.check_budget(max_calls=10) is True

    def test_exceeds_call_budget(self) -> None:
        tracker = CostTracker()
        for _ in range(10):
            tracker.record_call("graph", 100, 50)
        assert tracker.check_budget(max_calls=10) is False

    def test_exactly_at_call_budget(self) -> None:
        tracker = CostTracker()
        for _ in range(5):
            tracker.record_call("graph", 100, 50)
        assert tracker.check_budget(max_calls=5) is False

    def test_within_cost_budget(self) -> None:
        tracker = CostTracker()
        tracker.record_call("graph", input_tokens=1000, output_tokens=1000)
        assert tracker.check_budget(
            cost_budget_usd=1.0, input_price_per_1k=0.01, output_price_per_1k=0.03
        ) is True

    def test_exceeds_cost_budget(self) -> None:
        tracker = CostTracker()
        tracker.record_call("graph", input_tokens=100_000, output_tokens=100_000)
        # cost = 100*0.01 + 100*0.03 = $4.00
        assert tracker.check_budget(
            cost_budget_usd=1.0, input_price_per_1k=0.01, output_price_per_1k=0.03
        ) is False

    def test_no_budget_always_passes(self) -> None:
        tracker = CostTracker()
        for _ in range(1000):
            tracker.record_call("graph", 10000, 10000)
        assert tracker.check_budget() is True


class TestEstimatePipelineCalls:
    """Tests for pre-run estimation formula."""

    def test_basic_estimate(self) -> None:
        result = estimate_pipeline_calls(n_drafts=3, n_steps=3, n_experts=5)
        # Per stage: 3 + 3*3*3 + 1 = 3 + 27 + 1 = 31
        assert result["stages"]["graph"] == 31
        assert result["stages"]["synthesis"] == 31
        assert result["stages"]["narrative"] == 31
        assert result["total"] == 93

    def test_single_draft_single_step(self) -> None:
        result = estimate_pipeline_calls(n_drafts=1, n_steps=1, n_experts=1)
        # Per stage: 1 + 1*1*3 + 1 = 5
        assert result["stages"]["graph"] == 5
        assert result["total"] == 15

    def test_params_preserved(self) -> None:
        result = estimate_pipeline_calls(n_drafts=2, n_steps=4, n_experts=7)
        assert result["params"]["n_drafts"] == 2
        assert result["params"]["n_steps"] == 4
        assert result["params"]["n_experts"] == 7

    def test_zero_steps(self) -> None:
        result = estimate_pipeline_calls(n_drafts=3, n_steps=0, n_experts=5)
        # Per stage: 3 + 0 + 1 = 4
        assert result["stages"]["graph"] == 4
        assert result["total"] == 12


class TestCostTrackerWiring:
    """Tests for CostTracker integration with OpenRouterClient."""

    def test_openrouter_client_accepts_cost_tracker(self) -> None:
        """OpenRouterClient.__init__ accepts optional cost_tracker parameter."""
        from consensus.llm.openrouter import OpenRouterClient
        from consensus.config import LLMConfig

        tracker = CostTracker()
        config = LLMConfig(openrouter_api_key="test-key", model="test/model")
        client = OpenRouterClient(config, cost_tracker=tracker)
        assert client._cost_tracker is tracker

    def test_openrouter_client_default_no_tracker(self) -> None:
        """OpenRouterClient defaults to no cost tracker."""
        from consensus.llm.openrouter import OpenRouterClient
        from consensus.config import LLMConfig

        config = LLMConfig(openrouter_api_key="test-key", model="test/model")
        client = OpenRouterClient(config)
        assert client._cost_tracker is None

    def test_stage_context_in_logging_utils(self) -> None:
        """set_llm_context supports stage parameter."""
        from consensus.logging_utils import set_llm_context, get_llm_context, clear_llm_context

        set_llm_context(stage="graph_extraction")
        ctx = get_llm_context()
        assert ctx["stage"] == "graph_extraction"
        clear_llm_context()
        ctx = get_llm_context()
        assert "stage" not in ctx
