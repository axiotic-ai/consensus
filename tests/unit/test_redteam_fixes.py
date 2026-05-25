"""Tests for red-team fixes: weighted_select edge cases, budget gate, citation regex."""

from __future__ import annotations

import pytest

from consensus.diffusion.fitness import (
    FitnessScore,
    GraphFitnessEvaluation,
    weighted_select,
)
from consensus.diffusion.state import DiffusionState
from consensus.diffusion.narrative_tasks import parse_citation_markers
from consensus.llm.cost_tracker import CostTracker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_state(tid: str = "t1") -> DiffusionState:
    return DiffusionState(
        trajectory_id=tid,
        current_draft="draft",
        initial_draft="draft",
        total_steps=1,
    )


def _make_eval(
    groundedness: int = 4,
    coverage: int = 4,
    atomicity: int = 4,
    non_redundancy: int = 4,
    relation_coherence: int = 4,
    dissent_preservation: int = 4,
) -> GraphFitnessEvaluation:
    return GraphFitnessEvaluation(
        groundedness=FitnessScore("groundedness", groundedness, "r"),
        coverage=FitnessScore("coverage", coverage, "r"),
        atomicity=FitnessScore("atomicity", atomicity, "r"),
        non_redundancy=FitnessScore("non_redundancy", non_redundancy, "r"),
        relation_coherence=FitnessScore("relation_coherence", relation_coherence, "r"),
        dissent_preservation=FitnessScore("dissent_preservation", dissent_preservation, "r"),
    )


GRAPH_DIMS = [
    "groundedness", "coverage", "atomicity",
    "non_redundancy", "relation_coherence", "dissent_preservation",
]


def _equal_weights() -> dict[str, float]:
    n = len(GRAPH_DIMS)
    return {d: 1.0 / n for d in GRAPH_DIMS}


# ---------------------------------------------------------------------------
# weighted_select edge cases
# ---------------------------------------------------------------------------

class TestWeightedSelectEdgeCases:

    def test_negative_weights_rejected(self) -> None:
        states = [_make_state("t1"), _make_state("t2")]
        evals = [_make_eval(), _make_eval()]
        bad_weights = {d: 0.0 for d in GRAPH_DIMS}
        bad_weights["groundedness"] = 2.0
        bad_weights["coverage"] = -1.0
        with pytest.raises(ValueError, match="non-negative"):
            weighted_select(states, evals, bad_weights)

    def test_single_candidate(self) -> None:
        states = [_make_state("t1")]
        evals = [_make_eval()]
        result = weighted_select(states, evals, _equal_weights())
        assert len(result) == 1
        assert result[0].trajectory_id == "t1"

    def test_mismatched_lengths_rejected(self) -> None:
        states = [_make_state("t1")]
        evals = [_make_eval(), _make_eval()]
        with pytest.raises(ValueError, match="same length"):
            weighted_select(states, evals, _equal_weights())

    def test_weights_not_summing_to_one_rejected(self) -> None:
        states = [_make_state("t1")]
        evals = [_make_eval()]
        with pytest.raises(ValueError, match="sum to 1.0"):
            weighted_select(states, evals, {"groundedness": 0.5})

    def test_sorts_by_score_descending(self) -> None:
        states = [_make_state("t1"), _make_state("t2"), _make_state("t3")]
        evals = [
            _make_eval(groundedness=2),
            _make_eval(groundedness=5),
            _make_eval(groundedness=4, coverage=5),
        ]
        result = weighted_select(states, evals, _equal_weights())
        # t2 has highest groundedness=5 (others equal), t3 next, t1 last
        # But t1 has groundedness<4 so is_valid=False, sorted to end
        assert result[-1].trajectory_id == "t1"
        assert result[0].trajectory_id == "t2"


# ---------------------------------------------------------------------------
# Citation regex
# ---------------------------------------------------------------------------

class TestCitationRegex:

    def test_single_citation(self) -> None:
        assert parse_citation_markers("text [C1] more") == ("C1",)

    def test_multiple_citations(self) -> None:
        assert parse_citation_markers("[C1, C3]") == ("C1", "C3")

    def test_no_space_after_comma(self) -> None:
        assert parse_citation_markers("[C1,C2]") == ("C1", "C2")

    def test_table_reference_not_matched(self) -> None:
        assert parse_citation_markers("[Table 1]") == ()

    def test_see_above_not_matched(self) -> None:
        assert parse_citation_markers("[see above]") == ()

    def test_year_not_matched(self) -> None:
        assert parse_citation_markers("[2026]") == ()

    def test_note_not_matched(self) -> None:
        assert parse_citation_markers("[NOTE]") == ()

    def test_empty_brackets_not_matched(self) -> None:
        assert parse_citation_markers("[]") == ()

    def test_multiple_separate_citations(self) -> None:
        assert parse_citation_markers("[C1] and [C2]") == ("C1", "C2")

    def test_new_prefix_citation(self) -> None:
        assert parse_citation_markers("[new_C2]") == ("new_C2",)

    def test_new_prefix_multiple(self) -> None:
        assert parse_citation_markers("[new_C2, new_C3]") == ("new_C2", "new_C3")

    def test_claim_underscore_format(self) -> None:
        assert parse_citation_markers("[claim_005]") == ("claim_005",)

    def test_mixed_formats(self) -> None:
        assert parse_citation_markers("[C1, new_C2]") == ("C1", "new_C2")

    def test_mixed_claim_format(self) -> None:
        assert parse_citation_markers("[C1, claim_005, claim_022]") == ("C1", "claim_005", "claim_022")

    def test_merged_claim_format(self) -> None:
        assert parse_citation_markers("[merged_C1]") == ("merged_C1",)


# ---------------------------------------------------------------------------
# Budget gate integration
# ---------------------------------------------------------------------------

class TestBudgetGate:

    def test_check_budget_within_limits(self) -> None:
        tracker = CostTracker()
        tracker.record_call("graph", input_tokens=10, output_tokens=5)
        assert tracker.check_budget(max_calls=10) is True

    def test_check_budget_exceeds_calls(self) -> None:
        tracker = CostTracker()
        for _ in range(10):
            tracker.record_call("graph")
        assert tracker.check_budget(max_calls=10) is False

    def test_check_budget_exceeds_cost(self) -> None:
        tracker = CostTracker()
        tracker.record_call("graph", input_tokens=1000, output_tokens=500)
        # $1/1k input, $2/1k output = $1 + $1 = $2
        assert tracker.check_budget(
            cost_budget_usd=1.5,
            input_price_per_1k=1.0,
            output_price_per_1k=2.0,
        ) is False

    def test_no_threading_lock_on_tracker(self) -> None:
        """Verify the threading.Lock was removed."""
        tracker = CostTracker()
        assert not hasattr(tracker, "_lock")


# ---------------------------------------------------------------------------
# DiffusionState.record_final_fitness
# ---------------------------------------------------------------------------

class TestFinalFitness:

    def test_final_fitness_overrides_step_fitness(self) -> None:
        state = _make_state("t1")
        step_eval = _make_eval(groundedness=2)
        final_eval = _make_eval(groundedness=5)
        state.record_step(
            refined_draft="v2",
            gaps=[],
            queries=[],
            retrieved=[],
            changes_summary="test",
            fitness_evaluation=step_eval,
        )
        assert state.last_fitness_evaluation is step_eval
        state.record_final_fitness(final_eval)
        assert state.last_fitness_evaluation is final_eval
