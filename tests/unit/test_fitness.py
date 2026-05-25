"""Unit tests for fitness evaluation and NSGA-II selection."""

from __future__ import annotations

import pytest

from consensus.diffusion.fitness import (
    DEFAULT_SELECTION_WEIGHTS,
    GraphFitnessEvaluation,
    SynthesisFitnessEvaluation,
    FitnessScore,
    weighted_select,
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
        """Evaluation is invalid when groundedness < 4."""
        evaluation = make_evaluation(groundedness=3)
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
# Weighted-sum selection tests
# ---------------------------------------------------------------------------


class TestWeightedSelect:
    """Tests for weighted_select."""

    @staticmethod
    def _equal_weights() -> dict[str, float]:
        """Return equal weights for graph evaluation dimensions."""
        dims = [
            "groundedness", "coverage", "atomicity",
            "non_redundancy", "relation_coherence", "dissent_preservation",
        ]
        return {d: 1.0 / len(dims) for d in dims}

    def test_sorts_by_weighted_sum(self) -> None:
        """Candidates are sorted best-first by weighted sum."""
        states = [
            DiffusionState("low", "d", "d", total_steps=1),
            DiffusionState("high", "d", "d", total_steps=1),
            DiffusionState("mid", "d", "d", total_steps=1),
        ]
        evals = [
            make_evaluation(3, 3, 3, 3, 3, 3),  # sum=18
            make_evaluation(5, 5, 5, 5, 5, 5),  # sum=30
            make_evaluation(4, 4, 4, 4, 4, 4),  # sum=24
        ]
        weights = self._equal_weights()

        result = weighted_select(states, evals, weights)
        ids = [s.trajectory_id for s in result]
        assert ids == ["high", "mid", "low"]

    def test_weights_affect_ranking(self) -> None:
        """Different weights produce different rankings."""
        states = [
            DiffusionState("a", "d", "d", total_steps=1),
            DiffusionState("b", "d", "d", total_steps=1),
        ]
        # a: high groundedness, low coverage (both valid: groundedness ≥ 4)
        # b: high coverage, lower groundedness (still valid)
        evals = [
            make_evaluation(groundedness=5, coverage=3, atomicity=4, non_redundancy=4, relation_coherence=4, dissent_preservation=4),
            make_evaluation(groundedness=4, coverage=5, atomicity=4, non_redundancy=4, relation_coherence=4, dissent_preservation=4),
        ]

        # Weight groundedness heavily → a wins
        w_ground = {"groundedness": 0.50, "coverage": 0.10, "atomicity": 0.10,
                     "non_redundancy": 0.10, "relation_coherence": 0.10, "dissent_preservation": 0.10}
        result = weighted_select(states, evals, w_ground)
        assert result[0].trajectory_id == "a"

        # Weight coverage heavily → b wins
        w_cover = {"groundedness": 0.10, "coverage": 0.50, "atomicity": 0.10,
                    "non_redundancy": 0.10, "relation_coherence": 0.10, "dissent_preservation": 0.10}
        result = weighted_select(states, evals, w_cover)
        assert result[0].trajectory_id == "b"

    def test_hard_constraint_gate(self) -> None:
        """Invalid candidates sort below valid ones regardless of score."""
        states = [
            DiffusionState("invalid_high", "d", "d", total_steps=1),
            DiffusionState("valid_low", "d", "d", total_steps=1),
        ]
        evals = [
            # groundedness=3 → is_valid()=False, but high other scores
            make_evaluation(groundedness=3, coverage=5, atomicity=5, non_redundancy=5, relation_coherence=5, dissent_preservation=5),
            # groundedness=4 → is_valid()=True, but low other scores
            make_evaluation(groundedness=4, coverage=2, atomicity=2, non_redundancy=2, relation_coherence=2, dissent_preservation=2),
        ]
        weights = self._equal_weights()

        result = weighted_select(states, evals, weights)
        assert result[0].trajectory_id == "valid_low"
        assert result[1].trajectory_id == "invalid_high"

    def test_returns_all_candidates(self) -> None:
        """All candidates are returned (sorted), not a subset."""
        states = [
            DiffusionState(f"t{i}", "d", "d", total_steps=1)
            for i in range(5)
        ]
        evals = [make_evaluation(groundedness=5-i, coverage=4) for i in range(5)]
        weights = self._equal_weights()

        result = weighted_select(states, evals, weights)
        assert len(result) == 5

    def test_mismatched_lengths_raises(self) -> None:
        """Mismatched candidates/evaluations raises ValueError."""
        states = [DiffusionState("a", "d", "d", total_steps=1)]
        evals = [make_evaluation(), make_evaluation()]

        with pytest.raises(ValueError, match="same length"):
            weighted_select(states, evals, self._equal_weights())

    def test_weights_must_sum_to_one(self) -> None:
        """Weights not summing to 1.0 raises ValueError."""
        states = [DiffusionState("a", "d", "d", total_steps=1)]
        evals = [make_evaluation()]
        bad_weights = {"groundedness": 0.5, "coverage": 0.1}

        with pytest.raises(ValueError, match="sum to 1.0"):
            weighted_select(states, evals, bad_weights)

    def test_default_weight_profiles_sum_to_one(self) -> None:
        """All default weight profiles sum to 1.0."""
        for stage, weights in DEFAULT_SELECTION_WEIGHTS.items():
            total = sum(weights.values())
            assert abs(total - 1.0) < 0.001, f"{stage} weights sum to {total}"

