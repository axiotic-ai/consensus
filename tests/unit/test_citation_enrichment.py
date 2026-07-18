"""Tests for citation enrichment in synthesis strategies."""

from dataclasses import replace
from datetime import datetime, timezone

from consensus.domain.models import (
    Claim,
    SourceReference,
    Synthesis,
    SCHEMA_VERSION,
)
from consensus.summarise.strategies import _enrich_citations


def _make_synthesis(claims: tuple[Claim, ...]) -> Synthesis:
    """Build a minimal Synthesis for testing."""
    return Synthesis(
        schema_version=SCHEMA_VERSION,
        study_id="test",
        round_id="1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test-model",
        prompt_version="v1",
        code_version="test",
        claims=claims,
        areas_of_agreement=(),
        areas_of_disagreement=(),
        uncertainties=(),
        narrative="",
    )


class TestEnrichCitations:
    """Tests for _enrich_citations shared helper."""

    def test_citations_extracted_from_quotes(self):
        """Quotes with URLs/DOIs/refs get external_references populated."""
        claim = Claim(
            claim_id="C1",
            text="Some claim",
            sources=(
                SourceReference(
                    source_id="expert_1",
                    quote="See https://example.com and [Smith, 2020] for details.",
                ),
                SourceReference(
                    source_id="expert_2",
                    quote="Published as 10.1234/foo.2023 in Nature.",
                ),
            ),
            agreement_level="consensus",
        )
        synthesis = _make_synthesis((claim,))
        enriched = _enrich_citations(synthesis)

        src1 = enriched.claims[0].sources[0]
        assert "https://example.com" in src1.external_references
        assert "[Smith, 2020]" in src1.external_references

        src2 = enriched.claims[0].sources[1]
        assert "10.1234/foo.2023" in src2.external_references

    def test_no_citations_returns_empty_tuple(self):
        """Quotes without citations keep external_references as ()."""
        claim = Claim(
            claim_id="C1",
            text="Some claim",
            sources=(
                SourceReference(
                    source_id="expert_1",
                    quote="This is a plain quote with no references.",
                ),
            ),
            agreement_level="consensus",
        )
        synthesis = _make_synthesis((claim,))
        enriched = _enrich_citations(synthesis)

        assert enriched.claims[0].sources[0].external_references == ()

    def test_enrichment_preserves_other_fields(self):
        """Enrichment doesn't clobber other SourceReference fields."""
        claim = Claim(
            claim_id="C1",
            text="Some claim",
            sources=(
                SourceReference(
                    source_id="expert_1",
                    quote="See https://example.com for details.",
                    confidence=0.95,
                    verification_status="verified",
                    match_score=0.99,
                ),
            ),
            agreement_level="consensus",
        )
        synthesis = _make_synthesis((claim,))
        enriched = _enrich_citations(synthesis)

        src = enriched.claims[0].sources[0]
        assert src.confidence == 0.95
        assert src.verification_status == "verified"
        assert src.match_score == 0.99
        assert src.source_id == "expert_1"

    def test_serialisation_round_trip(self):
        """Synthesis with non-empty external_references survives serialize/deserialize."""
        from consensus.diffusion.state_io import serialize_artefact, deserialize_artefact

        claim = Claim(
            claim_id="C1",
            text="Some claim",
            sources=(
                SourceReference(
                    source_id="expert_1",
                    quote="See https://example.com and [Smith, 2020].",
                    external_references=("https://example.com", "[Smith, 2020]"),
                ),
            ),
            agreement_level="consensus",
        )
        synthesis = _make_synthesis((claim,))

        data = serialize_artefact(synthesis)
        restored = deserialize_artefact(data, "synthesis")

        assert isinstance(restored, Synthesis)
        src = restored.claims[0].sources[0]
        assert src.external_references == ("https://example.com", "[Smith, 2020]")

    def test_serialisation_omits_unset_optional_fields(self):
        """Unset confidence/matched_text are omitted (silence over absence) and
        restore to their defaults on deserialisation."""
        from consensus.diffusion.state_io import serialize_artefact, deserialize_artefact

        claim = Claim(
            claim_id="C1",
            text="Some claim",
            sources=(SourceReference(source_id="expert_1", quote="a quote"),),
            agreement_level="consensus",
        )
        data = serialize_artefact(_make_synthesis((claim,)))

        src_dict = data["claims"][0]["sources"][0]
        assert "confidence" not in src_dict
        assert "matched_text" not in src_dict
        assert "external_references" not in src_dict

        restored = deserialize_artefact(data, "synthesis")
        src = restored.claims[0].sources[0]
        assert src.confidence is None
        assert src.matched_text is None

    def test_pre_existing_external_references_not_overwritten(self):
        """Sources with pre-existing external_references are left unchanged."""
        existing_refs = ("https://preserved.example.com", "[Keep, 2023]")
        claim = Claim(
            claim_id="C1",
            text="Claim",
            sources=(
                SourceReference(
                    source_id="expert_1",
                    quote="See https://other.example.com and [New, 2024].",
                    external_references=existing_refs,
                ),
            ),
            agreement_level="consensus",
        )
        synthesis = _make_synthesis((claim,))
        enriched = _enrich_citations(synthesis)

        # The pre-existing refs should survive unchanged
        assert enriched.claims[0].sources[0].external_references == existing_refs

    def test_idempotent(self):
        """Running _enrich_citations twice produces same result."""
        claim = Claim(
            claim_id="C1",
            text="Claim",
            sources=(
                SourceReference(
                    source_id="e1",
                    quote="See https://example.com for details.",
                ),
            ),
            agreement_level="consensus",
        )
        synthesis = _make_synthesis((claim,))
        once = _enrich_citations(synthesis)
        twice = _enrich_citations(once)
        assert once.claims[0].sources[0].external_references == twice.claims[0].sources[0].external_references
