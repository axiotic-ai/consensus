"""Data models for the Committee deliberation strategy.

Frozen dataclasses matching the codebase convention. These types flow
between rounds: Round 1 produces AgentClaim tuples, Round 2 produces
CrossReviewResult tuples, and both are bundled into a DeliberationRecord
for the aggregator.
"""

from __future__ import annotations

import logging

import json
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

from consensus.domain.models import SourceReference

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Persona configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PersonaConfig:
    """Configuration for a committee agent persona.

    Attributes:
        name: Short identifier, e.g. "faithfulness".
        role_description: Injected into prompt as the agent's role.
        expertise: Task-specific framing (ExpertPrompting style).
        dimension: Quality dimension this agent owns.
        negative_constraints: What this agent CANNOT evaluate.
        guards: Anti-patterns to inject into the prompt.
    """

    name: str
    role_description: str
    expertise: str
    dimension: str
    negative_constraints: tuple[str, ...] = field(default_factory=tuple)
    guards: tuple[str, ...] = field(default_factory=tuple)

    @property
    def initial(self) -> str:
        """Single-letter initial for claim ID prefixes."""
        return self.name[0].upper()


# ---------------------------------------------------------------------------
# Round 1: Independent analysis
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentClaim:
    """A claim produced by an agent in Round 1."""

    claim_id: str
    agent: str
    text: str
    evidence: tuple[SourceReference, ...] = field(default_factory=tuple)
    confidence: Literal["high", "medium", "low"] = "medium"
    dimension: str = ""


# ---------------------------------------------------------------------------
# Round 2: Cross-review
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CrossReviewResult:
    """A review of another agent's claim in Round 2."""

    reviewer: str
    target_claim_id: str
    verdict: Literal["agree", "challenge", "refine", "irreconcilable"]
    reasoning: str = ""
    counter_evidence: tuple[SourceReference, ...] = field(default_factory=tuple)
    revised_claim: str | None = None


# ---------------------------------------------------------------------------
# Deliberation record
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeliberationRecord:
    """Complete record of committee deliberation for the aggregator."""

    round_1_claims: dict[str, tuple[AgentClaim, ...]] = field(default_factory=dict)
    round_2_reviews: dict[str, tuple[CrossReviewResult, ...]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# JSON serialisation helpers
# ---------------------------------------------------------------------------

def _source_ref_to_dict(ref: SourceReference) -> dict[str, Any]:
    d: dict[str, Any] = {"source_id": ref.source_id, "quote": ref.quote}
    if ref.confidence:
        d["confidence"] = ref.confidence
    return d


def _dict_to_source_ref(d: dict[str, Any]) -> SourceReference:
    return SourceReference(
        source_id=d.get("source_id", d.get("expert_id", "unknown")),
        quote=d.get("quote", ""),
        confidence=d.get("confidence"),
    )


def claim_to_dict(claim: AgentClaim) -> dict[str, Any]:
    return {
        "id": claim.claim_id,
        "agent": claim.agent,
        "text": claim.text,
        "evidence": [_source_ref_to_dict(e) for e in claim.evidence],
        "confidence": claim.confidence,
        "dimension": claim.dimension,
    }


def dict_to_claim(d: dict[str, Any], agent: str = "") -> AgentClaim:
    evidence = tuple(_dict_to_source_ref(e) for e in d.get("evidence", []))
    return AgentClaim(
        claim_id=d.get("id", d.get("claim_id", "UNK-000")),
        agent=d.get("agent", agent),
        text=d.get("text", ""),
        evidence=evidence,
        confidence=d.get("confidence", "medium"),
        dimension=d.get("dimension", ""),
    )


def review_to_dict(review: CrossReviewResult) -> dict[str, Any]:
    d: dict[str, Any] = {
        "target_claim_id": review.target_claim_id,
        "verdict": review.verdict,
        "reasoning": review.reasoning,
        "evidence": [_source_ref_to_dict(e) for e in review.counter_evidence],
    }
    if review.revised_claim is not None:
        d["revised_claim"] = review.revised_claim
    return d


def dict_to_review(d: dict[str, Any], reviewer: str = "") -> CrossReviewResult:
    counter_evidence = tuple(
        _dict_to_source_ref(e) for e in d.get("evidence", d.get("counter_evidence", []))
    )
    raw_verdict = d.get("verdict", "agree")
    verdict = raw_verdict.lower() if isinstance(raw_verdict, str) else "agree"
    valid_verdicts = ("agree", "challenge", "refine", "irreconcilable")
    if verdict not in valid_verdicts:
        logger.warning(
            "Unknown verdict %r for claim %s — defaulting to 'agree'",
            raw_verdict, d.get("target_claim_id", "?"),
        )
        verdict = "agree"
    return CrossReviewResult(
        reviewer=d.get("reviewer", reviewer),
        target_claim_id=d.get("target_claim_id", "UNK-000"),
        verdict=verdict,  # type: ignore[arg-type]
        reasoning=d.get("reasoning", ""),
        counter_evidence=counter_evidence,
        revised_claim=d.get("revised_claim"),
    )


def claims_to_json(claims: Sequence[AgentClaim]) -> str:
    return json.dumps([claim_to_dict(c) for c in claims], indent=2)


def reviews_to_json(reviews: Sequence[CrossReviewResult]) -> str:
    return json.dumps([review_to_dict(r) for r in reviews], indent=2)


def deliberation_to_json(record: DeliberationRecord) -> str:
    data: dict[str, Any] = {
        "round_1": {
            agent: [claim_to_dict(c) for c in claims]
            for agent, claims in record.round_1_claims.items()
        },
        "round_2": {
            agent: [review_to_dict(r) for r in reviews]
            for agent, reviews in record.round_2_reviews.items()
        },
    }
    return json.dumps(data, indent=2)
