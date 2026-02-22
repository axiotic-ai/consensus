"""Tests for claim ID namespacing in SynthesisMerger."""

import pytest
from datetime import datetime, timezone

from consensus.diffusion.narrative_tasks import parse_citation_markers
from consensus.diffusion.synthesis_tasks import SynthesisMerger
from consensus.diffusion.state import DiffusionState
from consensus.domain.models import Claim, SourceReference, Synthesis


def _make_synthesis(claims: list[Claim]) -> Synthesis:
    return Synthesis(
        schema_version="1.0",
        study_id="test",
        round_id="r1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test",
        prompt_version="1",
        code_version="abc",
        claims=tuple(claims),
        areas_of_agreement=(),
        areas_of_disagreement=(),
        uncertainties=(),
        narrative="",
    )


def _make_claim(claim_id: str, text: str, source_id: str = "S1") -> Claim:
    return Claim(
        claim_id=claim_id,
        text=text,
        sources=(SourceReference(source_id=source_id, quote="q"),),
        agreement_level="majority",
    )


def _make_state(synthesis: Synthesis) -> DiffusionState[Synthesis]:
    return DiffusionState(
        current_draft=synthesis,
        initial_draft=synthesis,
        trajectory_id="t",
    )


class TestClaimNamespacing:
    @pytest.mark.asyncio
    async def test_two_trajectories_different_claims_get_prefixed(self):
        s0 = _make_synthesis([_make_claim("C1", "Apples are red", "S1")])
        s1 = _make_synthesis([_make_claim("C1", "Bananas are yellow", "S2")])

        merger = SynthesisMerger()
        result = await merger.merge([_make_state(s0), _make_state(s1)])

        claim_ids = {c.claim_id for c in result.claims}
        assert "T0_C1" in claim_ids
        assert "T1_C1" in claim_ids
        assert len(result.claims) == 2

    @pytest.mark.asyncio
    async def test_dedup_same_text_keeps_first_trajectory_id(self):
        s0 = _make_synthesis([_make_claim("C1", "Apples are red", "S1")])
        s1 = _make_synthesis([_make_claim("C1", "Apples are red", "S2")])

        merger = SynthesisMerger()
        result = await merger.merge([_make_state(s0), _make_state(s1)])

        assert len(result.claims) == 1
        assert result.claims[0].claim_id == "T0_C1"
        source_ids = {s.source_id for s in result.claims[0].sources}
        assert source_ids == {"S1", "S2"}


class TestCitationParserNamespaced:
    def test_single_prefixed(self):
        assert parse_citation_markers("[T0_C1]") == ("T0_C1",)

    def test_multiple_prefixed(self):
        assert parse_citation_markers("[T0_C1, T1_C3]") == ("T0_C1", "T1_C3")

    def test_mixed_prefixed_and_plain(self):
        assert parse_citation_markers("[T0_C1, C2]") == ("T0_C1", "C2")

    def test_prefixed_with_suffix(self):
        assert parse_citation_markers("[T0_C1-alt]") == ("T0_C1-alt",)
