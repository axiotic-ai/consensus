"""Unit tests for synthesis claim traceability.

Every claim in a Synthesis must trace back to source evidence
via SourceReference entries pointing to valid expert response IDs.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from consensus.domain.models import (
    ArgumentationGraph,
    Claim,
    GraphNode,
    GraphEdge,
    SCHEMA_VERSION,
    SourceReference,
    Synthesis,
)


# ---------------------------------------------------------------------------
# Traceability validation
# ---------------------------------------------------------------------------

def validate_traceability(
    synthesis: Synthesis,
    valid_source_ids: frozenset[str],
) -> list[str]:
    """Validate that every synthesis claim traces to valid sources.

    Returns a list of error strings (empty = valid).
    """
    errors: list[str] = []

    for claim in synthesis.claims:
        if not claim.sources:
            errors.append(
                f"Claim '{claim.claim_id}': has no source references"
            )
            continue

        for src in claim.sources:
            if src.source_id not in valid_source_ids:
                errors.append(
                    f"Claim '{claim.claim_id}': source '{src.source_id}' "
                    f"not in valid source IDs {sorted(valid_source_ids)}"
                )

    return errors


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthesis(claims: tuple[Claim, ...]) -> Synthesis:
    return Synthesis(
        schema_version=SCHEMA_VERSION,
        study_id="test_study",
        round_id="round_1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test-model",
        prompt_version="v1",
        code_version="abc123",
        claims=claims,
        areas_of_agreement=("Some agreement",),
        areas_of_disagreement=("Some disagreement",),
        uncertainties=(),
        narrative="Test narrative.",
    )


VALID_IDS = frozenset({"expert_1", "expert_2", "expert_3"})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTraceabilityHappyPath:
    """Claims with valid source references pass validation."""

    def test_single_claim_single_source(self) -> None:
        claim = Claim(
            claim_id="c1",
            text="Shorter weeks improve wellbeing",
            sources=(SourceReference(source_id="expert_1", quote="Iceland trials"),),
            agreement_level="consensus",
        )
        synthesis = _make_synthesis((claim,))
        errors = validate_traceability(synthesis, VALID_IDS)
        assert errors == []

    def test_multiple_claims_multiple_sources(self) -> None:
        claims = (
            Claim(
                claim_id="c1",
                text="Wellbeing improves",
                sources=(
                    SourceReference(source_id="expert_1", quote="ev1"),
                    SourceReference(source_id="expert_2", quote="ev2"),
                ),
                agreement_level="majority",
            ),
            Claim(
                claim_id="c2",
                text="Small businesses harmed",
                sources=(
                    SourceReference(source_id="expert_3", quote="ev3"),
                ),
                agreement_level="minority",
            ),
        )
        synthesis = _make_synthesis(claims)
        errors = validate_traceability(synthesis, VALID_IDS)
        assert errors == []


class TestTraceabilityFailures:
    """Claims with missing or invalid source references fail."""

    def test_orphaned_claim_no_sources(self) -> None:
        claim = Claim(
            claim_id="c1",
            text="Unsupported claim",
            sources=(),
            agreement_level="divided",
        )
        synthesis = _make_synthesis((claim,))
        errors = validate_traceability(synthesis, VALID_IDS)
        assert len(errors) == 1
        assert "no source references" in errors[0]

    def test_invalid_source_id(self) -> None:
        claim = Claim(
            claim_id="c1",
            text="Claim with bad source",
            sources=(SourceReference(source_id="expert_99", quote="phantom"),),
            agreement_level="consensus",
        )
        synthesis = _make_synthesis((claim,))
        errors = validate_traceability(synthesis, VALID_IDS)
        assert len(errors) == 1
        assert "expert_99" in errors[0]

    def test_mix_of_valid_and_invalid(self) -> None:
        claim = Claim(
            claim_id="c1",
            text="Mixed sources",
            sources=(
                SourceReference(source_id="expert_1", quote="good"),
                SourceReference(source_id="unknown", quote="bad"),
            ),
            agreement_level="majority",
        )
        synthesis = _make_synthesis((claim,))
        errors = validate_traceability(synthesis, VALID_IDS)
        assert len(errors) == 1
        assert "unknown" in errors[0]

    def test_multiple_orphaned_claims(self) -> None:
        claims = (
            Claim("c1", "No sources 1", sources=(), agreement_level="divided"),
            Claim("c2", "No sources 2", sources=(), agreement_level="minority"),
        )
        synthesis = _make_synthesis(claims)
        errors = validate_traceability(synthesis, VALID_IDS)
        assert len(errors) == 2
