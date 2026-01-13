"""Unit tests for fitness evaluation and NSGA-II selection."""

from __future__ import annotations

import pytest

from consensus.diffusion.fitness import (
    GraphFitnessEvaluation,
    FitnessScore,
    compute_pareto_fronts,
    nsga2_select,
)
from consensus.diffusion.state import DiffusionState


# ---------------------------------------------------------------------------
# FitnessScore tests
# ---------------------------------------------------------------------------


class TestFitnessScore:
    """Tests for FitnessScore."""

    def test_create_score(self) -> None:
        """Create a fitness score."""
        score = FitnessScore(
            dimension="groundedness",
            score=4,
            rationale="Most claims have evidence",
            suggestions=("Add evidence for claim C3",),
        )

        assert score.dimension == "groundedness"
        assert score.score == 4
        assert score.rationale == "Most claims have evidence"
        assert len(score.suggestions) == 1

    def test_is_weak_below_threshold(self) -> None:
        """Score below threshold is weak."""
        score = FitnessScore("coverage", 2, "Poor coverage")
        assert score.is_weak(threshold=3) is True

    def test_is_weak_at_threshold(self) -> None:
        """Score at threshold is weak."""
        score = FitnessScore("coverage", 3, "Moderate coverage")
        assert score.is_weak(threshold=3) is True

    def test_is_weak_above_threshold(self) -> None:
        """Score above threshold is not weak."""
        score = FitnessScore("coverage", 4, "Good coverage")
        assert score.is_weak(threshold=3) is False


# ---------------------------------------------------------------------------
# FitnessEvaluation tests
# ---------------------------------------------------------------------------


def make_evaluation(
    groundedness: int = 5,
    coverage: int = 4,
    atomicity: int = 4,
    non_redundancy: int = 4,
    relation_coherence: int = 4,
    dissent_preservation: int = 4,
) -> GraphFitnessEvaluation:
    """Helper to create a GraphFitnessEvaluation with specified scores."""
    return GraphFitnessEvaluation(
        groundedness=FitnessScore("groundedness", groundedness, "test"),
        coverage=FitnessScore("coverage", coverage, "test"),
        atomicity=FitnessScore("atomicity", atomicity, "test"),
        non_redundancy=FitnessScore("non_redundancy", non_redundancy, "test"),
        relation_coherence=FitnessScore("relation_coherence", relation_coherence, "test"),
        dissent_preservation=FitnessScore("dissent_preservation", dissent_preservation, "test"),
    )


class TestFitnessEvaluation:
    """Tests for FitnessEvaluation."""

    def test_is_valid_with_perfect_groundedness(self) -> None:
        """Evaluation is valid when groundedness is 5."""
        evaluation = make_evaluation(groundedness=5)
        assert evaluation.is_valid() is True

    def test_is_invalid_with_low_groundedness(self) -> None:
        """Evaluation is invalid when groundedness < 5."""
        evaluation = make_evaluation(groundedness=4)
        assert evaluation.is_valid() is False

    def test_score_vector(self) -> None:
        """Score vector returns all scores."""
        evaluation = make_evaluation(
            groundedness=5,
            coverage=4,
            atomicity=3,
            non_redundancy=2,
            relation_coherence=1,
            dissent_preservation=5,
        )
        vector = evaluation.score_vector()

        assert vector == (5, 4, 3, 2, 1, 5)

    def test_weakest_dimensions(self) -> None:
        """Returns dimensions at or below threshold."""
        evaluation = make_evaluation(
            groundedness=5,
            coverage=2,  # Weak
            atomicity=4,
            non_redundancy=3,  # Weak (at threshold)
            relation_coherence=4,
            dissent_preservation=1,  # Weak
        )
        weak = evaluation.weakest_dimensions(threshold=3)

        assert len(weak) == 3
        dimensions = {s.dimension for s in weak}
        assert dimensions == {"coverage", "non_redundancy", "dissent_preservation"}

    def test_to_feedback_with_weak_dimensions(self) -> None:
        """Feedback includes weak dimensions."""
        evaluation = GraphFitnessEvaluation(
            groundedness=FitnessScore("groundedness", 3, "Missing evidence"),
            coverage=FitnessScore("coverage", 4, "Good"),
            atomicity=FitnessScore("atomicity", 4, "Good"),
            non_redundancy=FitnessScore("non_redundancy", 2, "Many duplicates", ("Merge C1 and C2",)),
            relation_coherence=FitnessScore("relation_coherence", 4, "Good"),
            dissent_preservation=FitnessScore("dissent_preservation", 4, "Good"),
        )
        feedback = evaluation.to_feedback()

        assert "Groundedness" in feedback
        assert "Non Redundancy" in feedback
        assert "Missing evidence" in feedback
        assert "Merge C1 and C2" in feedback

    def test_to_feedback_with_all_good(self) -> None:
        """Feedback document when all dimensions score well shows strengths, not priority improvements."""
        evaluation = make_evaluation(
            groundedness=5,
            coverage=5,
            atomicity=4,
            non_redundancy=4,
            relation_coherence=5,
            dissent_preservation=4,
        )
        feedback = evaluation.to_feedback()

        # New format is an evolutionary feedback document
        assert "# Fitness Evaluation for Next Generation" in feedback
        assert "## Strengths to Preserve" in feedback
        assert "## Priority Improvements" not in feedback  # No weak dimensions


# ---------------------------------------------------------------------------
# Pareto dominance tests
# ---------------------------------------------------------------------------


class TestParetoDominance:
    """Tests for Pareto dominance."""

    def test_dominates_when_strictly_better(self) -> None:
        """A dominates B if A >= B on all and A > B on at least one."""
        a = make_evaluation(5, 5, 5, 5, 5, 5)
        b = make_evaluation(5, 4, 5, 5, 5, 5)

        assert a.dominates(b) is True
        assert b.dominates(a) is False

    def test_not_dominates_when_equal(self) -> None:
        """Equal evaluations don't dominate each other."""
        a = make_evaluation(4, 4, 4, 4, 4, 4)
        b = make_evaluation(4, 4, 4, 4, 4, 4)

        assert a.dominates(b) is False
        assert b.dominates(a) is False

    def test_not_dominates_when_tradeoff(self) -> None:
        """Neither dominates when there's a tradeoff."""
        a = make_evaluation(5, 3, 4, 4, 4, 4)  # Better groundedness
        b = make_evaluation(4, 4, 4, 4, 4, 4)  # Better coverage

        assert a.dominates(b) is False
        assert b.dominates(a) is False


# ---------------------------------------------------------------------------
# NSGA-II selection tests
# ---------------------------------------------------------------------------


class TestNSGA2Selection:
    """Tests for NSGA-II Pareto selection."""

    def test_compute_pareto_fronts_single_front(self) -> None:
        """All non-dominated candidates form front 0."""
        # Three candidates with tradeoffs (none dominates others)
        states = [
            DiffusionState("a", "draft_a", "draft_a", total_steps=1),
            DiffusionState("b", "draft_b", "draft_b", total_steps=1),
            DiffusionState("c", "draft_c", "draft_c", total_steps=1),
        ]
        evals = [
            make_evaluation(5, 3, 4, 4, 4, 4),  # High groundedness
            make_evaluation(4, 5, 4, 4, 4, 4),  # High coverage
            make_evaluation(4, 4, 5, 5, 4, 4),  # High atomicity + non-redundancy
        ]

        evaluated = list(zip(states, evals))
        fronts = compute_pareto_fronts(evaluated)

        # All should be in front 0 (non-dominated)
        assert len(fronts) == 1
        assert len(fronts[0]) == 3

    def test_compute_pareto_fronts_multiple_fronts(self) -> None:
        """Dominated candidates go to later fronts."""
        states = [
            DiffusionState("best", "draft", "draft", total_steps=1),
            DiffusionState("mid", "draft", "draft", total_steps=1),
            DiffusionState("worst", "draft", "draft", total_steps=1),
        ]
        evals = [
            make_evaluation(5, 5, 5, 5, 5, 5),  # Dominates all
            make_evaluation(4, 4, 4, 4, 4, 4),  # Dominated by best
            make_evaluation(3, 3, 3, 3, 3, 3),  # Dominated by both
        ]

        evaluated = list(zip(states, evals))
        fronts = compute_pareto_fronts(evaluated)

        assert len(fronts) == 3
        assert fronts[0][0][0].trajectory_id == "best"
        assert fronts[1][0][0].trajectory_id == "mid"
        assert fronts[2][0][0].trajectory_id == "worst"

    def test_nsga2_select_returns_front_0(self) -> None:
        """nsga2_select returns candidates from front 0."""
        states = [
            DiffusionState("a", "draft", "draft", total_steps=1),
            DiffusionState("b", "draft", "draft", total_steps=1),
            DiffusionState("c", "draft", "draft", total_steps=1),
        ]
        evals = [
            make_evaluation(5, 5, 5, 5, 5, 5),  # Best (front 0)
            make_evaluation(4, 4, 4, 4, 4, 4),  # Dominated (front 1)
            make_evaluation(5, 4, 5, 4, 5, 4),  # Also front 0 (tradeoff with a)
        ]

        selected = nsga2_select(states, evals, n_select=None)

        # Should get 2 from front 0
        selected_ids = {s.trajectory_id for s, _ in selected}
        assert "a" in selected_ids
        assert "c" in selected_ids

    def test_nsga2_select_respects_n_select(self) -> None:
        """nsga2_select respects n_select limit."""
        states = [
            DiffusionState("a", "draft", "draft", total_steps=1),
            DiffusionState("b", "draft", "draft", total_steps=1),
            DiffusionState("c", "draft", "draft", total_steps=1),
        ]
        evals = [
            make_evaluation(5, 5, 5, 5, 5, 5),
            make_evaluation(5, 5, 5, 5, 5, 5),
            make_evaluation(5, 5, 5, 5, 5, 5),
        ]

        selected = nsga2_select(states, evals, n_select=2)

        assert len(selected) == 2

    def test_nsga2_select_empty_input(self) -> None:
        """nsga2_select handles empty input."""
        selected = nsga2_select([], [])
        assert selected == []

    def test_nsga2_select_mismatched_lengths_raises(self) -> None:
        """nsga2_select raises on mismatched lengths."""
        states = [DiffusionState("a", "draft", "draft", total_steps=1)]
        evals = [make_evaluation(), make_evaluation()]  # Wrong length

        with pytest.raises(ValueError, match="same length"):
            nsga2_select(states, evals)

