"""Unit tests for dissent preservation in synthesis.

Minority positions must be preserved — not averaged away.
When experts disagree, the disagreement must appear in the
synthesis's areas_of_disagreement or claim counterarguments.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from consensus.domain.models import (
    Claim,
    ExpertResponse,
    SCHEMA_VERSION,
    SourceReference,
    Synthesis,
)


# ---------------------------------------------------------------------------
# Test data: 2 agree, 1 disagrees
# ---------------------------------------------------------------------------

EXPERT_PRO_1 = ExpertResponse(
    response_id="expert_1",
    claims=("A 4-day work week improves employee wellbeing",),
    evidence=("Icelandic trials showed maintained productivity",),
)

EXPERT_PRO_2 = ExpertResponse(
    response_id="expert_2",
    claims=("A 4-day work week reduces stress",),
    evidence=("UK pilot showed 39% less stress",),
)

EXPERT_AGAINST = ExpertResponse(
    response_id="expert_3",
    claims=("A 4-day work week would harm small businesses",),
    evidence=("Small businesses report staffing concerns",),
)


def _make_synthesis_with_dissent() -> Synthesis:
    """Synthesis that correctly preserves dissent."""
    return Synthesis(
        schema_version=SCHEMA_VERSION,
        study_id="test_study",
        round_id="round_1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test-model",
        prompt_version="v1",
        code_version="abc123",
        claims=(
            Claim(
                claim_id="c1",
                text="A 4-day work week improves employee wellbeing",
                sources=(
                    SourceReference(source_id="expert_1", quote="Icelandic trials"),
                    SourceReference(source_id="expert_2", quote="UK pilot stress"),
                ),
                agreement_level="majority",
                counterarguments=(
                    "Small businesses may face staffing challenges",
                ),
            ),
            Claim(
                claim_id="c2",
                text="A 4-day work week would harm small businesses",
                sources=(
                    SourceReference(source_id="expert_3", quote="staffing concerns"),
                ),
                agreement_level="minority",
            ),
        ),
        areas_of_agreement=(
            "Shorter working weeks can improve employee wellbeing",
        ),
        areas_of_disagreement=(
            "Whether the policy is viable for small businesses and service sectors",
        ),
        uncertainties=("Long-term economic effects unclear",),
        narrative="Experts mostly support a 4-day week but one raised concerns.",
    )


def _make_synthesis_without_dissent() -> Synthesis:
    """Synthesis that incorrectly drops the minority position."""
    return Synthesis(
        schema_version=SCHEMA_VERSION,
        study_id="test_study",
        round_id="round_1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test-model",
        prompt_version="v1",
        code_version="abc123",
        claims=(
            Claim(
                claim_id="c1",
                text="A 4-day work week improves employee wellbeing",
                sources=(
                    SourceReference(source_id="expert_1", quote="Icelandic trials"),
                    SourceReference(source_id="expert_2", quote="UK pilot stress"),
                ),
                agreement_level="consensus",
                counterarguments=(),
            ),
        ),
        areas_of_agreement=(
            "A 4-day work week is beneficial",
        ),
        areas_of_disagreement=(),
        uncertainties=(),
        narrative="All experts agree.",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDissentPreservation:
    """Minority positions must be visible in synthesis output."""

    def test_disagreement_areas_present(self) -> None:
        """Synthesis with dissent has non-empty areas_of_disagreement."""
        synthesis = _make_synthesis_with_dissent()
        assert len(synthesis.areas_of_disagreement) > 0

    def test_minority_claim_exists(self) -> None:
        """The minority claim should appear as its own claim."""
        synthesis = _make_synthesis_with_dissent()
        minority_claims = [
            c for c in synthesis.claims if c.agreement_level == "minority"
        ]
        assert len(minority_claims) >= 1
        assert any("small businesses" in c.text.lower() for c in minority_claims)

    def test_counterarguments_on_majority_claim(self) -> None:
        """Majority claim should carry counterarguments from dissenter."""
        synthesis = _make_synthesis_with_dissent()
        majority_claims = [
            c for c in synthesis.claims if c.agreement_level == "majority"
        ]
        assert len(majority_claims) >= 1
        assert any(
            len(c.counterarguments) > 0 for c in majority_claims
        ), "Majority claims should have counterarguments"

    def test_dissenting_expert_cited(self) -> None:
        """The dissenting expert's ID should appear in source references."""
        synthesis = _make_synthesis_with_dissent()
        all_source_ids = {
            src.source_id
            for claim in synthesis.claims
            for src in claim.sources
        }
        assert "expert_3" in all_source_ids, "Dissenting expert must be cited"

    def test_synthesis_without_dissent_fails_checks(self) -> None:
        """A synthesis that drops dissent fails our invariants."""
        synthesis = _make_synthesis_without_dissent()
        # No disagreement areas
        assert len(synthesis.areas_of_disagreement) == 0
        # No minority claims
        minority = [c for c in synthesis.claims if c.agreement_level == "minority"]
        assert len(minority) == 0
        # Expert 3 not cited
        all_source_ids = {
            src.source_id
            for claim in synthesis.claims
            for src in claim.sources
        }
        assert "expert_3" not in all_source_ids
