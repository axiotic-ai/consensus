"""Unit tests for domain models."""

from __future__ import annotations

from datetime import datetime, timezone

from consensus.domain import (
    Claim,
    ExpertResponse,
    SourceReference,
    Synthesis,
)
from consensus.domain.models import SCHEMA_VERSION


class TestSourceReference:
    """Tests for SourceReference model."""

    def test_create_minimal(self) -> None:
        """Create with required fields only."""
        ref = SourceReference(source_id="expert_1", quote="Sample quote")

        assert ref.source_id == "expert_1"
        assert ref.quote == "Sample quote"
        assert ref.confidence is None

    def test_create_with_confidence(self) -> None:
        """Create with optional confidence."""
        ref = SourceReference(
            source_id="expert_1",
            quote="Sample quote",
            confidence="high",
        )

        assert ref.confidence == "high"

    def test_immutable(self) -> None:
        """SourceReference should be immutable (frozen)."""
        ref = SourceReference(source_id="expert_1", quote="Sample quote")

        # Should raise because frozen=True
        try:
            ref.source_id = "expert_2"  # type: ignore[misc]
            assert False, "Should have raised"
        except AttributeError:
            pass


class TestClaim:
    """Tests for Claim model."""

    def test_create_with_sources(self) -> None:
        """Create claim with source references."""
        sources = (
            SourceReference(source_id="expert_1", quote="Quote 1"),
            SourceReference(source_id="expert_2", quote="Quote 2"),
        )
        claim = Claim(
            claim_id="claim_1",
            text="Test claim",
            sources=sources,
            agreement_level="majority",
        )

        assert claim.claim_id == "claim_1"
        assert len(claim.sources) == 2
        assert claim.agreement_level == "majority"
        assert claim.counterarguments == ()

    def test_with_counterarguments(self) -> None:
        """Create claim with counterarguments."""
        claim = Claim(
            claim_id="claim_1",
            text="Test claim",
            sources=(SourceReference(source_id="expert_1", quote="Quote"),),
            agreement_level="divided",
            counterarguments=("Dissent 1", "Dissent 2"),
        )

        assert len(claim.counterarguments) == 2


class TestExpertResponse:
    """Tests for ExpertResponse model."""

    def test_create_minimal(self) -> None:
        """Create with required fields."""
        response = ExpertResponse(
            response_id="resp_1",
            claims=("Claim 1",),
            evidence=("Evidence 1",),
        )

        assert response.response_id == "resp_1"
        assert response.uncertainties == ()
        assert response.suggestions == ()

    def test_create_full(self) -> None:
        """Create with all fields."""
        response = ExpertResponse(
            response_id="resp_1",
            claims=("Claim 1", "Claim 2"),
            evidence=("Evidence 1",),
            uncertainties=("Uncertainty 1",),
            suggestions=("Suggestion 1",),
        )

        assert len(response.claims) == 2
        assert len(response.uncertainties) == 1


class TestSynthesis:
    """Tests for Synthesis model."""

    def test_create_full_synthesis(self) -> None:
        """Create a complete synthesis artefact."""
        now = datetime.now(timezone.utc)
        claim = Claim(
            claim_id="claim_1",
            text="Test claim",
            sources=(SourceReference(source_id="expert_1", quote="Quote"),),
            agreement_level="consensus",
        )

        synthesis = Synthesis(
            schema_version=SCHEMA_VERSION,
            study_id="study_001",
            round_id="round_1",
            question_id="q_1",
            generated_at=now,
            model="openai/gpt-4",
            prompt_version="v1",
            code_version="abc123",
            claims=(claim,),
            areas_of_agreement=("Agreement 1",),
            areas_of_disagreement=("Disagreement 1",),
            uncertainties=("Uncertainty 1",),
        )

        assert synthesis.schema_version == SCHEMA_VERSION
        assert synthesis.study_id == "study_001"
        assert len(synthesis.claims) == 1
        assert synthesis.claims[0].claim_id == "claim_1"

    def test_immutable(self) -> None:
        """Synthesis should be immutable."""
        now = datetime.now(timezone.utc)
        synthesis = Synthesis(
            schema_version=SCHEMA_VERSION,
            study_id="study_001",
            round_id="round_1",
            question_id="q_1",
            generated_at=now,
            model="openai/gpt-4",
            prompt_version="v1",
            code_version="abc123",
            claims=(),
            areas_of_agreement=(),
            areas_of_disagreement=(),
        )

        try:
            synthesis.study_id = "study_002"  # type: ignore[misc]
            assert False, "Should have raised"
        except AttributeError:
            pass



