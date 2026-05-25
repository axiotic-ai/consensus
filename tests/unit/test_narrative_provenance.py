"""Tests for narrative provenance: NarrativeStatement, citation parsing, provenance summary."""

from datetime import datetime

from consensus.domain.models import (
    Claim,
    NarrativeStatement,
    ProvenanceSummary,
    SourceReference,
    Synthesis,
)
from consensus.diffusion.narrative_tasks import (
    parse_citation_markers,
    parse_narrative_to_statements,
)
from consensus.summarise.template_utils import format_synthesis_for_template


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthesis(claims: tuple[Claim, ...] | None = None) -> Synthesis:
    if claims is None:
        claims = (
            Claim(
                claim_id="C1",
                text="Experts agree on X.",
                sources=(SourceReference(source_id="E1", quote="X is true"),),
                agreement_level="consensus",
            ),
            Claim(
                claim_id="C2",
                text="Y is debated.",
                sources=(
                    SourceReference(source_id="E2", quote="Y might work"),
                    SourceReference(source_id="E3", quote="Y is risky"),
                ),
                agreement_level="divided",
            ),
            Claim(
                claim_id="C3",
                text="Z is uncertain.",
                sources=(SourceReference(source_id="E1", quote="Z needs more research"),),
                agreement_level="minority",
            ),
        )
    return Synthesis(
        schema_version="1.0",
        study_id="test",
        round_id="r1",
        question_id="q1",
        generated_at=datetime(2026, 2, 19),
        model="test-model",
        prompt_version="v1",
        code_version="abc123",
        claims=claims,
        areas_of_agreement=("X is important",),
        areas_of_disagreement=("Y approach",),
    )


# ---------------------------------------------------------------------------
# NarrativeStatement creation
# ---------------------------------------------------------------------------

class TestNarrativeStatement:
    def test_creation_basic(self):
        stmt = NarrativeStatement(text="Experts agree on X [C1].", claim_refs=("C1",), expert_refs=("E1",))
        assert stmt.text == "Experts agree on X [C1]."
        assert stmt.claim_refs == ("C1",)
        assert stmt.expert_refs == ("E1",)

    def test_creation_defaults(self):
        stmt = NarrativeStatement(text="A framing sentence.")
        assert stmt.claim_refs == ()
        assert stmt.expert_refs == ()

    def test_frozen(self):
        stmt = NarrativeStatement(text="test")
        try:
            stmt.text = "changed"  # type: ignore
            assert False, "Should have raised"
        except AttributeError:
            pass


# ---------------------------------------------------------------------------
# ProvenanceSummary
# ---------------------------------------------------------------------------

class TestProvenanceSummary:
    def test_citation_rate(self):
        s = ProvenanceSummary(total_statements=10, cited_count=9, uncited_count=1)
        assert s.citation_rate == 0.9

    def test_citation_rate_zero(self):
        s = ProvenanceSummary()
        assert s.citation_rate == 0.0


# ---------------------------------------------------------------------------
# Citation parser
# ---------------------------------------------------------------------------

class TestParseCitationMarkers:
    def test_single(self):
        assert parse_citation_markers("Some text [C1].") == ("C1",)

    def test_multiple_in_one_bracket(self):
        assert parse_citation_markers("Text [C1, C3].") == ("C1", "C3")

    def test_multiple_brackets(self):
        assert parse_citation_markers("A [C1]. B [C2, C3].") == ("C1", "C2", "C3")

    def test_no_citations(self):
        assert parse_citation_markers("No citations here.") == ()

    def test_compact_format(self):
        assert parse_citation_markers("[C1,C2]") == ("C1", "C2")


# ---------------------------------------------------------------------------
# Narrative-to-statements parser
# ---------------------------------------------------------------------------

class TestParseNarrativeToStatements:
    def test_basic_parsing(self):
        synth = _make_synthesis()
        narrative = "Experts agree on X [C1]. Y is debated [C2]. Z needs research [C3]."
        stmts, summary = parse_narrative_to_statements(narrative, synth)

        assert len(stmts) == 3
        assert stmts[0].claim_refs == ("C1",)
        assert stmts[1].claim_refs == ("C2",)
        assert stmts[2].claim_refs == ("C3",)
        assert summary.cited_count == 3
        assert summary.uncited_count == 0
        assert summary.citation_rate == 1.0

    def test_uncited_statements_flagged(self):
        synth = _make_synthesis()
        narrative = "This is a framing sentence. Experts agree on X [C1]."
        stmts, summary = parse_narrative_to_statements(narrative, synth)

        assert len(stmts) == 2
        assert stmts[0].claim_refs == ()  # uncited
        assert stmts[1].claim_refs == ("C1",)
        assert summary.uncited_count == 1
        assert summary.cited_count == 1

    def test_invalid_citation_ids_caught(self):
        synth = _make_synthesis()
        narrative = "Something about X [C1]. Bogus claim [C99]."
        stmts, summary = parse_narrative_to_statements(narrative, synth)

        assert stmts[1].claim_refs == ()  # C99 is invalid, not included
        assert "C99" in summary.invalid_citations

    def test_expert_refs_derived(self):
        synth = _make_synthesis()
        narrative = "Y is debated [C2]."
        stmts, _ = parse_narrative_to_statements(narrative, synth)

        assert stmts[0].expert_refs == ("E2", "E3")

    def test_empty_narrative(self):
        synth = _make_synthesis()
        stmts, summary = parse_narrative_to_statements("", synth)
        assert len(stmts) == 0
        assert summary.total_statements == 0
        assert summary.citation_rate == 0.0


# ---------------------------------------------------------------------------
# Template utils includes claim IDs
# ---------------------------------------------------------------------------

class TestFormatSynthesisIncludesClaimIds:
    def test_claims_with_ids_present(self):
        synth = _make_synthesis()
        ctx = format_synthesis_for_template(synth)

        assert "claims_with_ids" in ctx
        assert len(ctx["claims_with_ids"]) == 3
        first = ctx["claims_with_ids"][0]
        assert first["claim_id"] == "C1"
        assert first["labelled_text"] == "[C1] Experts agree on X."

    def test_original_claims_still_present(self):
        synth = _make_synthesis()
        ctx = format_synthesis_for_template(synth)
        # Backward compat: original claims list still there
        assert "claims" in ctx
        assert len(ctx["claims"]) == 3


# ---------------------------------------------------------------------------
# Suffixed claim ID parsing (citation-parser-fix)
# ---------------------------------------------------------------------------

class TestParseCitationMarkersSuffixed:
    def test_suffixed_id_alone(self):
        assert parse_citation_markers("Text [C3-alt].") == ("C3-alt",)

    def test_mixed_standard_and_suffixed(self):
        assert parse_citation_markers("Text [C1, C1-repeat].") == ("C1", "C1-repeat")

    def test_suffixed_with_new_prefix(self):
        assert parse_citation_markers("[new_C2-merged]") == ("new_C2-merged",)

    def test_multiple_suffixed(self):
        assert parse_citation_markers("[C1-a, C2-b]") == ("C1-a", "C2-b")


class TestParseNarrativeSuffixedCitations:
    def test_suffixed_id_invalid_for_synthesis(self):
        """C1-repeat parses but isn't in synthesis, so ends up invalid."""
        synth = _make_synthesis()
        narrative = "Experts agree [C1, C1-repeat]."
        stmts, summary = parse_narrative_to_statements(narrative, synth)

        assert "C1" in stmts[0].claim_refs
        assert "C1-repeat" not in stmts[0].claim_refs
        assert "C1-repeat" in summary.invalid_citations


# ---------------------------------------------------------------------------
# Sanitise narrative
# ---------------------------------------------------------------------------

from consensus.diffusion.narrative_tasks import sanitise_narrative


class TestSanitiseNarrative:
    def test_fully_hallucinated_ref_removed(self):
        """[C12] fully removed when C12 is hallucinated."""
        stmt = NarrativeStatement(
            text="Something claimed [C12].",
            claim_refs=(),
            expert_refs=(),
        )
        narrative = "Something claimed [C12]."
        cleaned_narrative, cleaned_stmts = sanitise_narrative(
            narrative, (stmt,), ("C12",)
        )
        assert "[C12]" not in cleaned_stmts[0].text
        assert "[C12]" not in cleaned_narrative
        assert cleaned_stmts[0].sanitised is True

    def test_mixed_valid_and_hallucinated(self):
        """[C1, C12] → [C1] when C12 is hallucinated but C1 is valid."""
        stmt = NarrativeStatement(
            text="Experts agree [C1, C12].",
            claim_refs=("C1",),
            expert_refs=("E1",),
        )
        narrative = "Experts agree [C1, C12]."
        cleaned_narrative, cleaned_stmts = sanitise_narrative(
            narrative, (stmt,), ("C12",)
        )
        assert cleaned_stmts[0].text == "Experts agree [C1]."
        assert cleaned_narrative == "Experts agree [C1]."
        assert cleaned_stmts[0].sanitised is True

    def test_only_hallucinated_refs_marks_sanitised(self):
        """Statement with only hallucinated refs gets sanitised=True."""
        stmt = NarrativeStatement(
            text="Bogus claim [C99].",
            claim_refs=(),
            expert_refs=(),
        )
        _, cleaned_stmts = sanitise_narrative(
            "Bogus claim [C99].", (stmt,), ("C99",)
        )
        assert cleaned_stmts[0].sanitised is True
        assert "C99" not in cleaned_stmts[0].text

    def test_narrative_text_matches_statements(self):
        """Narrative text is updated to match sanitised statements."""
        stmts = (
            NarrativeStatement(text="Good [C1].", claim_refs=("C1",), expert_refs=("E1",)),
            NarrativeStatement(text="Bad [C12].", claim_refs=(), expert_refs=()),
        )
        narrative = "Good [C1]. Bad [C12]."
        cleaned_narrative, cleaned_stmts = sanitise_narrative(
            narrative, stmts, ("C12",)
        )
        assert "[C1]" in cleaned_narrative
        assert "[C12]" not in cleaned_narrative
        assert cleaned_stmts[0].sanitised is False  # untouched
        assert cleaned_stmts[1].sanitised is True

    def test_no_invalid_citations_passthrough(self):
        """No invalid citations means no changes."""
        stmt = NarrativeStatement(text="Good [C1].", claim_refs=("C1",), expert_refs=("E1",))
        narrative = "Good [C1]."
        cleaned_narrative, cleaned_stmts = sanitise_narrative(
            narrative, (stmt,), ()
        )
        assert cleaned_narrative == narrative
        assert cleaned_stmts[0].sanitised is False


# ---------------------------------------------------------------------------
# Red-team regression tests (citation-redteam)
# ---------------------------------------------------------------------------


class TestSanitiseNarrativeEdgeCases:
    """Red-team edge cases for sanitise_narrative."""

    def test_space_before_period_collapsed(self):
        """Stripping [C12] from 'text [C12].' should not leave 'text .'."""
        stmt = NarrativeStatement(text="Something claimed [C12].", claim_refs=(), expert_refs=())
        cleaned_narr, cleaned_stmts = sanitise_narrative(
            "Something claimed [C12].", (stmt,), ("C12",)
        )
        assert cleaned_stmts[0].text == "Something claimed."
        assert cleaned_narr == "Something claimed."

    def test_space_before_comma_collapsed(self):
        """Stripping [C12] from 'text [C12], more' should not leave 'text , more'."""
        stmt = NarrativeStatement(text="Text [C12], more.", claim_refs=(), expert_refs=())
        cleaned_narr, cleaned_stmts = sanitise_narrative(
            "Text [C12], more.", (stmt,), ("C12",)
        )
        assert cleaned_stmts[0].text == "Text, more."
        assert cleaned_narr == "Text, more."

    def test_hallucinated_in_middle_of_group(self):
        """[C1, C12, C3] with C12 hallucinated → [C1, C3]."""
        stmt = NarrativeStatement(
            text="Text [C1, C12, C3].",
            claim_refs=("C1", "C3"),
            expert_refs=(),
        )
        _, cleaned_stmts = sanitise_narrative(
            "Text [C1, C12, C3].", (stmt,), ("C12",)
        )
        assert cleaned_stmts[0].text == "Text [C1, C3]."

    def test_all_hallucinated_multi_ref(self):
        """[C12, C13] all hallucinated → brackets removed entirely."""
        stmt = NarrativeStatement(text="Text [C12, C13].", claim_refs=(), expert_refs=())
        _, cleaned_stmts = sanitise_narrative(
            "Text [C12, C13].", (stmt,), ("C12", "C13")
        )
        assert "[" not in cleaned_stmts[0].text
        assert cleaned_stmts[0].text == "Text."
        assert cleaned_stmts[0].sanitised is True

    def test_multiple_bracket_groups_in_one_statement(self):
        """Multiple bracket groups, one fully hallucinated, one mixed."""
        stmt = NarrativeStatement(
            text="A [C1, C12] and B [C13].",
            claim_refs=("C1",),
            expert_refs=(),
        )
        _, cleaned_stmts = sanitise_narrative(
            "A [C1, C12] and B [C13].", (stmt,), ("C12", "C13")
        )
        assert cleaned_stmts[0].text == "A [C1] and B."

    def test_claim_refs_preserved_through_sanitisation(self):
        """claim_refs and expert_refs survive sanitisation (only text changes)."""
        stmt = NarrativeStatement(
            text="Text [C1, C12].",
            claim_refs=("C1",),
            expert_refs=("E1",),
        )
        _, cleaned_stmts = sanitise_narrative(
            "Text [C1, C12].", (stmt,), ("C12",)
        )
        assert cleaned_stmts[0].claim_refs == ("C1",)
        assert cleaned_stmts[0].expert_refs == ("E1",)


class TestSerialisationRoundTrip:
    """narrative_statements and sanitised flag survive serialisation."""

    def test_narrative_statements_serialise(self):
        from consensus.diffusion.state_io import serialize_artefact, deserialize_artefact
        from datetime import datetime

        stmts = (
            NarrativeStatement(text="Good [C1].", claim_refs=("C1",), expert_refs=("E1",), sanitised=False),
            NarrativeStatement(text="Cleaned.", claim_refs=(), expert_refs=(), sanitised=True),
        )
        synth = Synthesis(
            schema_version="1.0", study_id="t", round_id="r1", question_id="q1",
            generated_at=datetime(2026, 1, 1), model="m", prompt_version="v1", code_version="c",
            claims=(), areas_of_agreement=(), areas_of_disagreement=(),
            narrative="Good [C1]. Cleaned.",
            narrative_statements=stmts,
        )
        data = serialize_artefact(synth)
        restored = deserialize_artefact(data, "synthesis")

        assert len(restored.narrative_statements) == 2
        assert restored.narrative_statements[0].sanitised is False
        assert restored.narrative_statements[1].sanitised is True
        assert restored.narrative_statements[0].claim_refs == ("C1",)
        assert restored.narrative_statements[0].expert_refs == ("E1",)

    def test_empty_narrative_statements_roundtrip(self):
        """Backward compat: missing narrative_statements deserialises to empty tuple."""
        from consensus.diffusion.state_io import deserialize_artefact
        from datetime import datetime

        data = {
            "type": "synthesis",
            "schema_version": "1.0", "study_id": "t", "round_id": "r1",
            "question_id": "q1", "generated_at": "2026-01-01T00:00:00",
            "model": "m", "prompt_version": "v1", "code_version": "c",
            "claims": [], "areas_of_agreement": [], "areas_of_disagreement": [],
            "narrative": "Hello.",
            # no narrative_statements key — backward compat
        }
        restored = deserialize_artefact(data, "synthesis")
        assert restored.narrative_statements == ()


# ---------------------------------------------------------------------------
# SourceReference verification fields round-trip (serialisation-fix)
# ---------------------------------------------------------------------------


class TestSourceReferenceVerificationRoundTrip:
    """verification_status, match_score, matched_text survive serialise/deserialise."""

    def test_source_reference_fields_roundtrip(self):
        from consensus.diffusion.state_io import serialize_artefact, deserialize_artefact

        ref = SourceReference(
            source_id="E1", quote="exact quote", confidence="high",
            verification_status="verified", match_score=1.0, matched_text="exact quote",
        )
        synth = Synthesis(
            schema_version="1.0", study_id="t", round_id="r1", question_id="q1",
            generated_at=datetime(2026, 1, 1), model="m", prompt_version="v1", code_version="c",
            claims=(Claim(claim_id="C1", text="X", sources=(ref,), agreement_level="consensus"),),
            areas_of_agreement=(), areas_of_disagreement=(),
        )
        data = serialize_artefact(synth)
        restored = deserialize_artefact(data, "synthesis")

        rref = restored.claims[0].sources[0]
        assert rref.verification_status == "verified"
        assert rref.match_score == 1.0
        assert rref.matched_text == "exact quote"

    def test_source_reference_backward_compat(self):
        """Old checkpoint data without verification fields deserialises with defaults."""
        from consensus.diffusion.state_io import deserialize_artefact

        data = {
            "type": "synthesis",
            "schema_version": "1.0", "study_id": "t", "round_id": "r1",
            "question_id": "q1", "generated_at": "2026-01-01T00:00:00",
            "model": "m", "prompt_version": "v1", "code_version": "c",
            "claims": [{
                "claim_id": "C1", "text": "X", "agreement_level": "consensus",
                "counterarguments": [],
                "sources": [{"source_id": "E1", "quote": "old"}],
            }],
            "areas_of_agreement": [], "areas_of_disagreement": [],
        }
        restored = deserialize_artefact(data, "synthesis")
        rref = restored.claims[0].sources[0]
        assert rref.verification_status == "unverified"
        assert rref.match_score == -1.0
        assert rref.matched_text is None


class TestFullSynthesisRoundTrip:
    """Full Synthesis with all fields populated survives round-trip."""

    def test_full_roundtrip(self):
        from consensus.diffusion.state_io import serialize_artefact, deserialize_artefact

        ref1 = SourceReference(
            source_id="E1", quote="q1", confidence="high",
            verification_status="verified", match_score=0.95, matched_text="q1 matched",
        )
        ref2 = SourceReference(source_id="E2", quote="q2", confidence="low")
        synth = Synthesis(
            schema_version="1.0", study_id="study1", round_id="r2", question_id="q3",
            generated_at=datetime(2026, 2, 22, 11, 0),
            model="gpt-4", prompt_version="v2", code_version="def456",
            claims=(
                Claim(claim_id="C1", text="Claim one", sources=(ref1,), agreement_level="consensus", counterarguments=("but...",)),
                Claim(claim_id="C2", text="Claim two", sources=(ref2,), agreement_level="divided"),
            ),
            areas_of_agreement=("area1",),
            areas_of_disagreement=("area2",),
            uncertainties=("unc1",),
            narrative="Full narrative [C1]. Also [C2].",
            narrative_statements=(
                NarrativeStatement(text="Full narrative [C1].", claim_refs=("C1",), expert_refs=("E1",)),
                NarrativeStatement(text="Also [C2].", claim_refs=("C2",), expert_refs=("E2",), sanitised=True),
            ),
        )

        data = serialize_artefact(synth)
        restored = deserialize_artefact(data, "synthesis")

        assert restored.study_id == "study1"
        assert restored.uncertainties == ("unc1",)
        assert restored.narrative == "Full narrative [C1]. Also [C2]."
        assert len(restored.claims) == 2
        assert restored.claims[0].counterarguments == ("but...",)
        assert restored.claims[0].sources[0].verification_status == "verified"
        assert restored.claims[0].sources[0].match_score == 0.95
        assert restored.claims[1].sources[0].verification_status == "unverified"
        assert len(restored.narrative_statements) == 2
        assert restored.narrative_statements[1].sanitised is True


class TestAsdictBackwardCompatibility:
    """asdict-based serialisation produces same structure as old field-by-field."""

    def test_synthesis_keys_match(self):
        from consensus.diffusion.state_io import serialize_artefact

        synth = Synthesis(
            schema_version="1.0", study_id="t", round_id="r1", question_id="q1",
            generated_at=datetime(2026, 1, 1), model="m", prompt_version="v1", code_version="c",
            claims=(), areas_of_agreement=("a",), areas_of_disagreement=("b",),
        )
        data = serialize_artefact(synth)
        # Must have all expected top-level keys
        for key in ["type", "schema_version", "study_id", "round_id", "question_id",
                     "generated_at", "model", "prompt_version", "code_version",
                     "claims", "areas_of_agreement", "areas_of_disagreement",
                     "uncertainties", "narrative", "narrative_statements"]:
            assert key in data, f"Missing key: {key}"
        assert data["type"] == "synthesis"
        assert data["generated_at"] == "2026-01-01T00:00:00"
        # tuples become lists via asdict
        assert isinstance(data["areas_of_agreement"], list)
