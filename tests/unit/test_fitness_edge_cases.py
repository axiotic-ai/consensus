"""Unit tests for fitness evaluation edge cases.

- Scores outside [1,5] get clamped
- Missing score field raises error or uses default
- Groundedness threshold ≥4
- Parse failure handling
"""

from __future__ import annotations

import pytest

from consensus.diffusion.fitness import (
    FitnessScore,
    GraphFitnessEvaluation,
    LLMFitnessEvaluator,
)


# ---------------------------------------------------------------------------
# Score clamping via FitnessScore.from_dict
# ---------------------------------------------------------------------------

class TestScoreClamping:
    """Scores outside [1,5] get clamped by from_dict."""

    def test_score_above_5_clamped_to_5(self) -> None:
        data = {"dimension": "coverage", "score": 10, "rationale": "too high"}
        score = FitnessScore.from_dict(data)
        assert score.score == 5

    def test_score_below_1_clamped_to_1(self) -> None:
        data = {"dimension": "coverage", "score": -3, "rationale": "too low"}
        score = FitnessScore.from_dict(data)
        assert score.score == 1

    def test_score_zero_clamped_to_1(self) -> None:
        data = {"dimension": "coverage", "score": 0, "rationale": "zero"}
        score = FitnessScore.from_dict(data)
        assert score.score == 1

    def test_score_at_boundary_1(self) -> None:
        data = {"dimension": "coverage", "score": 1, "rationale": "min"}
        score = FitnessScore.from_dict(data)
        assert score.score == 1

    def test_score_at_boundary_5(self) -> None:
        data = {"dimension": "coverage", "score": 5, "rationale": "max"}
        score = FitnessScore.from_dict(data)
        assert score.score == 5

    def test_score_normal_value(self) -> None:
        data = {"dimension": "coverage", "score": 3, "rationale": "ok"}
        score = FitnessScore.from_dict(data)
        assert score.score == 3


# ---------------------------------------------------------------------------
# Missing score field
# ---------------------------------------------------------------------------

class TestMissingScoreField:
    """Missing or invalid score field in from_dict."""

    def test_missing_score_key_raises(self) -> None:
        data = {"dimension": "coverage", "rationale": "no score"}
        with pytest.raises(KeyError):
            FitnessScore.from_dict(data)

    def test_non_numeric_score_raises(self) -> None:
        data = {"dimension": "coverage", "score": "high", "rationale": "text"}
        with pytest.raises((ValueError, TypeError)):
            FitnessScore.from_dict(data)


# ---------------------------------------------------------------------------
# Groundedness threshold
# ---------------------------------------------------------------------------

class TestGroundednessThreshold:
    """GraphFitnessEvaluation.is_valid requires groundedness ≥ 4."""

    def _make_eval(self, groundedness: int) -> GraphFitnessEvaluation:
        def fs(dim: str, score: int) -> FitnessScore:
            return FitnessScore(dim, score, "test")

        return GraphFitnessEvaluation(
            groundedness=fs("groundedness", groundedness),
            coverage=fs("coverage", 4),
            atomicity=fs("atomicity", 4),
            non_redundancy=fs("non_redundancy", 4),
            relation_coherence=fs("relation_coherence", 4),
            dissent_preservation=fs("dissent_preservation", 4),
        )

    def test_groundedness_4_is_valid(self) -> None:
        assert self._make_eval(4).is_valid() is True

    def test_groundedness_5_is_valid(self) -> None:
        assert self._make_eval(5).is_valid() is True

    def test_groundedness_3_is_invalid(self) -> None:
        assert self._make_eval(3).is_valid() is False

    def test_groundedness_1_is_invalid(self) -> None:
        assert self._make_eval(1).is_valid() is False


# ---------------------------------------------------------------------------
# Parse failure handling in LLMFitnessEvaluator
# ---------------------------------------------------------------------------

class TestParseFailureHandling:
    """LLMFitnessEvaluator._parse_dimension_result handles bad input."""

    @pytest.fixture
    def evaluator(self) -> LLMFitnessEvaluator:
        """Create evaluator with minimal mocks (only need parse method)."""
        from unittest.mock import MagicMock
        from consensus.summarise.prompts import PromptRenderer

        mock_client = MagicMock()
        mock_renderer = MagicMock(spec=PromptRenderer)

        return LLMFitnessEvaluator(
            llm_client=mock_client,
            dimension_prompt_renderers={"test_dim": mock_renderer},
            dimensions=["test_dim"],
            evaluation_class=GraphFitnessEvaluation,
        )

    def test_valid_xml_parsed_correctly(self, evaluator: LLMFitnessEvaluator) -> None:
        xml = """<fitness_evaluation>
            <score>4</score>
            <rationale>Good coverage</rationale>
            <suggestions><suggestion>Add more detail</suggestion></suggestions>
        </fitness_evaluation>"""
        score = evaluator._parse_dimension_result(xml, "coverage")
        assert score.score == 4
        assert score.rationale == "Good coverage"
        assert "Add more detail" in score.suggestions

    def test_garbage_input_returns_default(self, evaluator: LLMFitnessEvaluator) -> None:
        score = evaluator._parse_dimension_result("not xml at all {{{", "coverage")
        assert score.score == 1
        assert "failed" in score.rationale.lower() or "error" in score.rationale.lower()

    def test_missing_score_element_defaults_to_1(self, evaluator: LLMFitnessEvaluator) -> None:
        xml = """<fitness_evaluation>
            <rationale>No score element here</rationale>
        </fitness_evaluation>"""
        score = evaluator._parse_dimension_result(xml, "coverage")
        assert score.score == 1

    def test_empty_xml_returns_default(self, evaluator: LLMFitnessEvaluator) -> None:
        score = evaluator._parse_dimension_result("", "coverage")
        # Empty string isn't valid XML
        assert score.score == 1

    def test_xml_in_code_block_parsed(self, evaluator: LLMFitnessEvaluator) -> None:
        text = """Here is my evaluation:
```xml
<fitness_evaluation>
    <score>3</score>
    <rationale>Moderate</rationale>
</fitness_evaluation>
```"""
        score = evaluator._parse_dimension_result(text, "coverage")
        assert score.score == 3
