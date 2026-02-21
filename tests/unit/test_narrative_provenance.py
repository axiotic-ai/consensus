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
