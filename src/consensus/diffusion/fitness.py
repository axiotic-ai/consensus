"""Fitness evaluation for Test-Time Diffusion using LLM-as-judge.

Implements multi-objective fitness scoring with rubric-based LLM evaluation
and weighted-sum selection for candidate ranking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, Protocol, Sequence, TypeVar, Union

from consensus.domain.models import Synthesis

if TYPE_CHECKING:
    from consensus.domain.models import ExpertResponse
    from consensus.diffusion.state import DiffusionState

T = TypeVar("T")


@dataclass(frozen=True)
class FitnessScore:
    """Score for a single fitness dimension.

    Attributes:
        dimension: Name of the fitness dimension.
        score: Numeric score (1-5 scale).
        rationale: Explanation for the score.
        suggestions: Specific improvement suggestions.
    """

    dimension: str
    score: int | None  # 1-5 scale, None if parsing truly failed
    rationale: str
    suggestions: tuple[str, ...] = field(default_factory=tuple)

    def is_weak(self, threshold: int = 3) -> bool:
        """Return True if score is at or below threshold or unparseable."""
        return self.score is None or self.score <= threshold

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary for serialization."""
        return {
            "dimension": self.dimension,
            "score": self.score,
            "rationale": self.rationale,
            "suggestions": list(self.suggestions),
        }

    @property
    def effective_score(self) -> int:
        """Return score for arithmetic, treating None as 0."""
        return self.score if self.score is not None else 0

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> FitnessScore:
        """Create from dictionary."""
        return cls(
            dimension=str(data["dimension"]),
            score=max(1, min(5, int(data["score"]))) if data.get("score") is not None else None,
            rationale=str(data["rationale"]),
            suggestions=tuple(str(s) for s in data.get("suggestions", [])),
        )


@dataclass(frozen=True)
class GraphFitnessEvaluation:
    """Complete multi-objective fitness evaluation for argumentation graphs.

    Each dimension is scored 1-5 with rationale and suggestions.
    Used for NSGA-II selection and feedback to the denoiser.

    Attributes:
        groundedness: Every claim has verbatim evidence from sources.
        coverage: Graph captures substantive content from all responses.
        atomicity: Each claim is a single, indivisible proposition.
        non_redundancy: Claims are distinct without duplication.
        relation_coherence: Support/attack edges have textual justification.
        dissent_preservation: Conflicting viewpoints are preserved.
    """

    groundedness: FitnessScore
    coverage: FitnessScore
    atomicity: FitnessScore
    non_redundancy: FitnessScore
    relation_coherence: FitnessScore
    dissent_preservation: FitnessScore

    def is_valid(self) -> bool:
        """Check hard constraint: groundedness must be ≥4."""
        return self.groundedness.score is not None and self.groundedness.score >= 4

    def all_scores(self) -> tuple[FitnessScore, ...]:
        """Return all fitness scores as a tuple."""
        return (
            self.groundedness,
            self.coverage,
            self.atomicity,
            self.non_redundancy,
            self.relation_coherence,
            self.dissent_preservation,
        )

    def score_vector(self) -> tuple[int | None, ...]:
        """Return scores as a numeric vector for Pareto comparison."""
        return tuple(s.score for s in self.all_scores())

    def weakest_dimensions(self, threshold: int = 3) -> list[FitnessScore]:
        """Return dimensions scoring at or below threshold."""
        return [s for s in self.all_scores() if s.is_weak(threshold)]

    def to_feedback(self) -> str:
        """Generate evolutionary feedback document."""
        return _generate_feedback(self)

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary for serialization."""
        return {
            "type": "graph",
            "groundedness": self.groundedness.to_dict(),
            "coverage": self.coverage.to_dict(),
            "atomicity": self.atomicity.to_dict(),
            "non_redundancy": self.non_redundancy.to_dict(),
            "relation_coherence": self.relation_coherence.to_dict(),
            "dissent_preservation": self.dissent_preservation.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> GraphFitnessEvaluation:
        """Create from dictionary."""
        return cls(
            groundedness=FitnessScore.from_dict(data["groundedness"]),  # type: ignore
            coverage=FitnessScore.from_dict(data["coverage"]),  # type: ignore
            atomicity=FitnessScore.from_dict(data["atomicity"]),  # type: ignore
            non_redundancy=FitnessScore.from_dict(data["non_redundancy"]),  # type: ignore
            relation_coherence=FitnessScore.from_dict(data["relation_coherence"]),  # type: ignore
            dissent_preservation=FitnessScore.from_dict(data["dissent_preservation"]),  # type: ignore
        )


@dataclass(frozen=True)
class SynthesisFitnessEvaluation:
    """Complete multi-objective fitness evaluation for syntheses and narratives.

    Attributes:
        completeness: Addresses all aspects of the question and source material.
        dissent_visibility: Preserves and highlights conflicting viewpoints.
        faithfulness: Accurately represents sources without novel claims.
        neutrality: Absence of evaluative language or advocacy.
        structural_clarity: Logical organization and flow.
        traceability: Every claim traces to specific sources via citations.
    """

    completeness: FitnessScore
    dissent_visibility: FitnessScore
    faithfulness: FitnessScore
    neutrality: FitnessScore
    structural_clarity: FitnessScore
    traceability: FitnessScore

    def is_valid(self) -> bool:
        """Check hard constraint: faithfulness must be high."""
        return self.faithfulness.score is not None and self.faithfulness.score >= 4

    def all_scores(self) -> tuple[FitnessScore, ...]:
        """Return all fitness scores as a tuple."""
        return (
            self.completeness,
            self.dissent_visibility,
            self.faithfulness,
            self.neutrality,
            self.structural_clarity,
            self.traceability,
        )

    def score_vector(self) -> tuple[int | None, ...]:
        """Return scores as a numeric vector for Pareto comparison."""
        return tuple(s.score for s in self.all_scores())

    def weakest_dimensions(self, threshold: int = 3) -> list[FitnessScore]:
        """Return dimensions scoring at or below threshold."""
        return [s for s in self.all_scores() if s.is_weak(threshold)]

    def to_feedback(self) -> str:
        """Generate evolutionary feedback document."""
        return _generate_feedback(self)

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary for serialization."""
        return {
            "type": "synthesis",
            "completeness": self.completeness.to_dict(),
            "dissent_visibility": self.dissent_visibility.to_dict(),
            "faithfulness": self.faithfulness.to_dict(),
            "neutrality": self.neutrality.to_dict(),
            "structural_clarity": self.structural_clarity.to_dict(),
            "traceability": self.traceability.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SynthesisFitnessEvaluation:
        """Create from dictionary."""
        return cls(
            completeness=FitnessScore.from_dict(data["completeness"]),  # type: ignore
            dissent_visibility=FitnessScore.from_dict(data["dissent_visibility"]),  # type: ignore
            faithfulness=FitnessScore.from_dict(data["faithfulness"]),  # type: ignore
            neutrality=FitnessScore.from_dict(data["neutrality"]),  # type: ignore
            structural_clarity=FitnessScore.from_dict(data["structural_clarity"]),  # type: ignore
            traceability=FitnessScore.from_dict(data["traceability"]),  # type: ignore
        )


def _generate_feedback(evaluation: Union[GraphFitnessEvaluation, SynthesisFitnessEvaluation]) -> str:
    """Shared feedback generation logic."""
    lines = [
        "# Fitness Evaluation for Next Generation",
        "",
        "This evaluation was performed as part of an evolutionary optimization process.",
        "Your task is to address the identified weaknesses while maintaining strengths.",
        "",
    ]

    # Overall validity check
    if not evaluation.is_valid():
        if isinstance(evaluation, GraphFitnessEvaluation):
            validity_score = evaluation.groundedness.score
            validity_dim = "Groundedness"
        elif isinstance(evaluation, SynthesisFitnessEvaluation):
            validity_score = evaluation.faithfulness.score
            validity_dim = "Faithfulness"
        else:
            raise TypeError(f"Unknown evaluation type: {type(evaluation)}")

        lines.extend([
            "## ⚠️  CRITICAL: Validity Failure",
            "",
            f"**{validity_dim} score: {validity_score}/5** (requires ≥4 for validity)",
            "",
            "**Priority Action**: Fix all validity issues before proceeding. This is a hard constraint.",
            "",
        ])

    # Summary of scores
    lines.extend([
        "## Fitness Score Summary",
        "",
        "| Dimension | Score | Status |",
        "|-----------|-------|--------|",
    ])

    for score in evaluation.all_scores():
        status = "? Parse fail" if score.score is None else ("✓ Good" if score.score >= 4 else ("⚠️  Needs Work" if score.score == 3 else "❌ Weak"))
        dim_name = score.dimension.replace("_", " ").title()
        lines.append(f"| {dim_name} | {score.score}/5 | {status} |")

    lines.append("")

    # Detailed feedback for weak dimensions
    weak = evaluation.weakest_dimensions(threshold=3)

    if weak:
        lines.extend([
            "## Priority Improvements (Score ≤ 3)",
            "",
            "Focus on these dimensions in the next iteration:",
            "",
        ])

        for i, score in enumerate(weak, 1):
            dim_name = score.dimension.replace("_", " ").title()
            lines.extend([
                f"### {i}. {dim_name} (Score: {score.score}/5)",
                "",
                f"**Assessment**: {score.rationale}",
                "",
            ])

            if score.suggestions:
                lines.append("**Actionable Steps**:")
                for suggestion in score.suggestions:
                    lines.append(f"- {suggestion}")
                lines.append("")

    # Strengths to preserve
    strong = [s for s in evaluation.all_scores() if s.score is not None and s.score >= 4]
    if strong:
        lines.extend([
            "## Strengths to Preserve",
            "",
            "These dimensions are performing well. Maintain this quality:",
            "",
        ])
        for score in strong:
            dim_name = score.dimension.replace("_", " ").title()
            lines.append(f"- **{dim_name}** ({score.score}/5): {score.rationale[:100]}...")

        lines.append("")

    # Evolutionary guidance
    lines.extend([
        "---",
        "",
        "## Evolutionary Guidance",
        "",
        "This feedback represents one generation in an iterative refinement process.",
        "Use the actionable steps above to evolve this draft toward higher fitness.",
        "Future evaluations will assess whether these improvements have been made.",
        "",
    ])

    return "\n".join(lines)


# Type alias for backward compatibility or generic use
FitnessEvaluation = Union[GraphFitnessEvaluation, SynthesisFitnessEvaluation]


# ---------------------------------------------------------------------------
# Weighted-Sum Selection
# ---------------------------------------------------------------------------

# Stage-specific default weight profiles.
# Keys are dimension names matching FitnessScore.dimension fields.
# Weights must sum to 1.0.

DEFAULT_SELECTION_WEIGHTS: dict[str, dict[str, float]] = {
    "graph": {
        "groundedness": 0.30,
        "coverage": 0.25,
        "atomicity": 0.15,
        "non_redundancy": 0.10,
        "relation_coherence": 0.10,
        "dissent_preservation": 0.10,
    },
    "synthesis": {
        "faithfulness": 0.25,
        "completeness": 0.20,
        "traceability": 0.15,
        "neutrality": 0.15,
        "dissent_visibility": 0.15,
        "structural_clarity": 0.10,
    },
    "narrative": {
        "structural_clarity": 0.25,
        "dissent_visibility": 0.20,
        "faithfulness": 0.15,
        "completeness": 0.15,
        "neutrality": 0.15,
        "traceability": 0.10,
    },
}


def weighted_select(
    candidates: Sequence[DiffusionState[T]],
    evaluations: Sequence[FitnessEvaluation],
    weights: dict[str, float],
) -> list[DiffusionState[T]]:
    """Select candidates by weighted sum of fitness scores.

    Returns all candidates sorted best-first by weighted sum. Candidates
    failing the hard constraint gate (``is_valid() == False``) are sorted
    to the end, preserving relative weighted-sum order among themselves.

    Args:
        candidates: Evolved candidate states.
        evaluations: Corresponding fitness evaluations.
        weights: Mapping of dimension name → weight. Must sum to 1.0 (±0.001).

    Returns:
        All candidates sorted by descending weighted sum, invalid last.

    Raises:
        ValueError: If candidates/evaluations lengths differ or weights
            don't sum to 1.0.
    """
    if len(candidates) != len(evaluations):
        raise ValueError("Candidates and evaluations must have same length")

    if not all(w >= 0 for w in weights.values()):
        raise ValueError("All weights must be non-negative")

    weight_sum = sum(weights.values())
    if abs(weight_sum - 1.0) > 0.001:
        raise ValueError(
            f"Weights must sum to 1.0 (got {weight_sum:.4f})"
        )

    # Warn on weight keys that don't match any evaluation dimension
    if evaluations:
        eval_dims = {s.dimension for s in evaluations[0].all_scores()}
        unmatched = set(weights.keys()) - eval_dims
        if unmatched:
            logger.warning(
                "Weight config contains dimension names not present in fitness evaluation "
                "(scores will default to 0): %s. Valid dimensions: %s",
                sorted(unmatched), sorted(eval_dims),
            )

    scored: list[tuple[bool, float, int, DiffusionState[T]]] = []
    for idx, (cand, ev) in enumerate(zip(candidates, evaluations)):
        # Skip dimensions with None scores; redistribute over scored dims
        scored_dims = [s for s in ev.all_scores() if s.score is not None]
        none_dims = [s for s in ev.all_scores() if s.score is None]
        if none_dims:
            logger.warning(
                "Candidate %d has %d unparseable dimensions: %s",
                idx, len(none_dims),
                [s.dimension for s in none_dims],
            )
        if scored_dims:
            raw_total = sum(
                s.score * weights.get(s.dimension, 0.0)
                for s in scored_dims
            )
            scored_weight = sum(weights.get(s.dimension, 0.0) for s in scored_dims)
            # Normalise so missing dims don't deflate the total
            total = raw_total / scored_weight if scored_weight > 0 else 0.0
        else:
            total = 0.0
        valid = ev.is_valid()
        # Sort key: valid first (True > False when negated), then by score desc
        scored.append((valid, total, idx, cand))

    # Sort: valid candidates first, then by weighted sum descending
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

    return [cand for _, _, _, cand in scored]


# ---------------------------------------------------------------------------
# Fitness Evaluator Protocol
# ---------------------------------------------------------------------------


class FitnessEvaluator(Protocol[T]):
    """Protocol for fitness evaluation of draft artefacts."""

    async def evaluate(
        self,
        draft: T,
        responses: Sequence[ExpertResponse],
        question: str,
    ) -> FitnessEvaluation:
        """Evaluate the draft on all fitness dimensions.

        Args:
            draft: The draft artefact to evaluate.
            responses: Original expert responses for context.
            question: The question being addressed.

        Returns:
            Complete fitness evaluation with scores and feedback.
        """
        ...


# ---------------------------------------------------------------------------
# LLM-as-Judge Evaluator
# ---------------------------------------------------------------------------


import asyncio
import logging
import re
import xml.etree.ElementTree as ET

from consensus.llm.client import LLMClient
from consensus.logging_utils import set_llm_context, format_llm_context
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import format_expert_responses, format_synthesis_for_template

logger = logging.getLogger(__name__)


class LLMFitnessEvaluator(Generic[T]):
    """Evaluates draft fitness using LLM-as-judge with per-dimension prompts.

    Each fitness dimension is evaluated by a separate prompt to maintain focus
    and enable parallelization. Results are assembled into a complete evaluation.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        dimension_prompt_renderers: dict[str, PromptRenderer],
        dimensions: list[str],
        evaluation_class: type[Union[GraphFitnessEvaluation, SynthesisFitnessEvaluation]],
    ) -> None:
        """Initialize the evaluator.

        Args:
            llm_client: Client for LLM calls.
            dimension_prompt_renderers: Mapping of dimension name to its prompt renderer.
            dimensions: List of dimension names in order.
            evaluation_class: Class to instantiate with results.
        """
        self._llm_client = llm_client
        self._dimension_renderers = dimension_prompt_renderers
        self._dimensions = dimensions
        self._evaluation_class = evaluation_class

        # Validate that all required dimensions have renderers
        missing = set(self._dimensions) - set(dimension_prompt_renderers.keys())
        if missing:
            raise ValueError(f"Missing prompt renderers for dimensions: {missing}")

    async def evaluate(
        self,
        draft: T,
        responses: Union[Sequence[ExpertResponse], Sequence[Synthesis]],
        question: str,
    ) -> Union[GraphFitnessEvaluation, SynthesisFitnessEvaluation]:
        """Evaluate the draft using LLM judges for each dimension.

        Each dimension is evaluated independently by its own prompt.
        Results are assembled into a complete fitness evaluation.

        Args:
            draft: The draft artefact to evaluate.
            responses: Original expert responses or Synthesis for context.
            question: The question being addressed.

        Returns:
            Complete fitness evaluation with scores and feedback.
        """
        logger.info("Starting fitness evaluation across %d dimensions", len(self._dimensions))

        # Format responses once for all dimensions
        if responses and isinstance(responses[0], Synthesis):
            formatted_responses = [format_synthesis_for_template(r) for r in responses]  # type: ignore
        else:
            formatted_responses = format_expert_responses(list(responses))

        # Create tasks with isolated context for each dimension
        tasks = []
        for dimension in self._dimensions:
            task = asyncio.create_task(
                self._evaluate_single_dimension(
                    dimension=dimension,
                    draft=draft,
                    formatted_responses=formatted_responses,
                    question=question,
                ),
                name=f"fitness_{dimension}",
            )
            tasks.append(task)

        results = await asyncio.gather(*tasks)
        dimension_scores = dict(zip(self._dimensions, results))

        # Assemble into specified evaluation class
        evaluation = self._evaluation_class(**dimension_scores)  # type: ignore

        # Log full score vector at INFO
        scores_str = " ".join(
            f"{s.dimension}={s.score}" for s in evaluation.all_scores()
        )
        logger.info("Fitness: %s", scores_str)

        return evaluation

    async def _evaluate_single_dimension(
        self,
        dimension: str,
        draft: T,
        formatted_responses: Any,
        question: str,
    ) -> FitnessScore:
        """Evaluate a single dimension asynchronously."""
        logger.debug("Evaluating dimension: %s", dimension)

        renderer = self._dimension_renderers[dimension]

        prompt = renderer.render(
            question=question,
            draft=draft,
            responses=formatted_responses,
        )

        # Set context for this dimension evaluation
        set_llm_context(phase=f"fitness:{dimension}")
        # Call LLM asynchronously
        llm_response = await self._llm_client.a_generate(prompt)

        # Parse dimension result
        score = self._parse_dimension_result(llm_response.content, dimension)

        logger.debug(
            "Dimension %s: score=%s/5",
            dimension,
            score.score,
        )
        return score

    def _parse_dimension_result(self, llm_output: str, dimension: str) -> FitnessScore:
        """Parse LLM XML output for a single dimension.

        Tries ET.fromstring first, then regex fallback for score/rationale.
        Uses None score (not 1) when parsing truly fails — callers must
        handle None via effective_score or skip the dimension.

        Args:
            llm_output: Raw LLM response text.
            dimension: Name of the dimension being evaluated.

        Returns:
            FitnessScore for the dimension. score may be None on total failure.
        """
        xml_content = self._extract_xml(llm_output)

        root = None
        try:
            root = ET.fromstring(xml_content)
        except ET.ParseError as e:
            ctx = format_llm_context()
            logger.warning(
                "%s REGEX FALLBACK: fitness %s ET parse failed (%s), trying regex",
                ctx, dimension, e,
            )
            logger.debug("Failed XML content: %s", xml_content)

        if root is not None:
            return self._extract_from_tree(root, dimension)

        # --- Regex fallback: extract score and rationale from raw text ---
        return self._extract_via_regex(xml_content, dimension)

    def _extract_from_tree(self, root: ET.Element, dimension: str) -> FitnessScore:
        """Extract FitnessScore fields from a parsed XML tree."""
        try:
            # Score — robust to non-integer text
            score_elem = root.find("score")
            score = self._parse_score_text(
                score_elem.text if score_elem is not None else None
            )

            # Rationale — recursive text handles nested <analysis> etc.
            rationale_elem = root.find("rationale")
            if rationale_elem is not None:
                rationale = ''.join(rationale_elem.itertext()).strip()
            else:
                rationale = "No rationale provided"
            if not rationale:
                rationale = "No rationale provided"

            # Suggestions
            suggestions: list[str] = []
            suggestions_elem = root.find("suggestions")
            if suggestions_elem is not None:
                for s in suggestions_elem.findall("suggestion"):
                    text = ''.join(s.itertext()).strip()
                    if text:
                        suggestions.append(text)

        except Exception as e:
            ctx = format_llm_context()
            logger.warning(
                "%s HEURISTIC FALLBACK: fitness %s extraction failed (%s)",
                ctx, dimension, e,
            )
            return self._default_score(dimension, f"Extraction error: {e}")

        return FitnessScore(
            dimension=dimension,
            score=score,
            rationale=rationale,
            suggestions=tuple(suggestions),
        )

    @staticmethod
    def _parse_score_text(text: str | None) -> int | None:
        """Parse a score from element text, with regex fallback.

        Returns an int in [1,5] or None if truly unparseable.
        """
        if not text:
            return None
        text = text.strip()
        try:
            val = int(text)
            return max(1, min(5, val))
        except ValueError:
            pass
        # Regex fallback: find first digit 1-5
        m = re.search(r'\b([1-5])\b', text)
        if m:
            return int(m.group(1))
        return None

    def _extract_via_regex(self, raw: str, dimension: str) -> FitnessScore:
        """Last-resort regex extraction from raw text."""
        # Score
        score_match = re.search(r'<score>\s*(\d+)\s*</score>', raw)
        if score_match:
            score: int | None = max(1, min(5, int(score_match.group(1))))
        else:
            # Try bare digit pattern
            bare = re.search(r'\b([1-5])\b', raw[:200])
            score = int(bare.group(1)) if bare else None

        # Rationale
        rat_match = re.search(r'<rationale>(.*?)</rationale>', raw, re.DOTALL)
        rationale = rat_match.group(1).strip() if rat_match else "No rationale (regex fallback)"

        # Suggestions
        suggestions = re.findall(r'<suggestion>(.*?)</suggestion>', raw, re.DOTALL)
        suggestions = [s.strip() for s in suggestions if s.strip()]

        if score is None:
            ctx = format_llm_context()
            logger.warning(
                "%s SENTINEL FALLBACK: fitness %s — no score extracted, using None",
                ctx, dimension,
            )

        return FitnessScore(
            dimension=dimension,
            score=score,
            rationale=rationale,
            suggestions=tuple(suggestions),
        )

    def _extract_xml(self, text: str) -> str:
        """Extract XML block from LLM response.

        Strips markdown code fences before searching for the XML envelope.
        """
        # Guard against None content (empty LLM response)
        if text is None:
            return "<fitness_evaluation><score>3</score><rationale>Empty LLM response</rationale></fitness_evaluation>"
        # Strip markdown code fences before searching
        text = re.sub(r'`{3}(?:xml)?\s*\n?', '', text)

        start_tag = "<fitness_evaluation>"
        end_tag = "</fitness_evaluation>"
        
        start = text.find(start_tag)
        if start == -1:
            return text.strip()

        end = text.find(end_tag, start)
        if end == -1:
            # If start tag exists but no end tag, take everything after start
            # Trying to be robust to truncation
            return text[start:] + end_tag
            
        return text[start : end + len(end_tag)].strip()

    def _default_score(self, dimension: str, reason: str) -> FitnessScore:
        """Return a sentinel score (None) for a dimension that failed to parse."""
        return FitnessScore(
            dimension=dimension,
            score=None,
            rationale=f"Evaluation failed: {reason}",
            suggestions=tuple(["Check LLM output format and prompt."]),
        )
