"""Unit tests for synthesis patch resolver (_apply_patch)."""

from datetime import datetime, timezone

import pytest

from consensus.diffusion.synthesis_tasks import SynthesisDenoiser
from consensus.domain.models import (
    Claim,
    SourceReference,
    Synthesis,
    SCHEMA_VERSION,
)


def _make_synthesis(claims=None):
    return Synthesis(
        schema_version=SCHEMA_VERSION,
        study_id="test",
        round_id="r1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test-model",
        prompt_version="v1",
        code_version="test",
        claims=tuple(claims or []),
        areas_of_agreement=("Agreement 1",),
        areas_of_disagreement=("Disagreement 1",),
        uncertainties=("Uncertainty 1",),
        narrative="",
    )


def _make_denoiser():
    return SynthesisDenoiser.__new__(SynthesisDenoiser)


@pytest.fixture
def denoiser():
    return _make_denoiser()


@pytest.fixture
def sample_synthesis():
    claims = [
        Claim(
            claim_id="C1", text="Claim one",
            sources=(
                SourceReference(source_id="expert_1", quote="q1", verification_status="verified", match_score=1.0),
            ),
            agreement_level="consensus",
            counterarguments=("counter1",),
        ),
        Claim(
            claim_id="C2", text="Claim two",
            sources=(
                SourceReference(source_id="expert_2", quote="q2", verification_status="verified", match_score=0.9),
            ),
            agreement_level="divided",
        ),
        Claim(
            claim_id="C3", text="Claim three",
            sources=(
                SourceReference(source_id="expert_1", quote="q3", verification_status="unverified", match_score=-1.0),
            ),
            agreement_level="minority",
        ),
    ]
    return _make_synthesis(claims)


class TestSynthesisApplyPatchAddClaim:
    def test_add_claim(self, denoiser, sample_synthesis):
        patch = """<patch><add>
            <claim id="new_C1">
                <text>New claim</text>
                <sources><source id="expert_3">new quote</source></sources>
            </claim>
        </add></patch>"""
        result = denoiser._apply_patch(sample_synthesis, patch)
        assert len(result.claims) == 4
        new_c = [c for c in result.claims if c.claim_id == "new_C1"][0]
        assert new_c.text == "New claim"
        assert new_c.sources[0].verification_status == "unverified"


    def test_add_claim_dedups_sources_and_evidence(self, denoiser, sample_synthesis):
        """A quote repeated across <sources> and <evidence> yields one ref."""
        patch = """<patch><add>
            <claim id="new_C2">
                <text>New claim</text>
                <sources><source id="expert_3"><quote>same quote</quote></source></sources>
                <evidence><quote source="expert_3">same quote</quote></evidence>
            </claim>
        </add></patch>"""
        result = denoiser._apply_patch(sample_synthesis, patch)
        new_c = [c for c in result.claims if c.claim_id == "new_C2"][0]
        assert len(new_c.sources) == 1


class TestSynthesisApplyPatchModifyAddEvidence:
    def test_modify_add_evidence(self, denoiser, sample_synthesis):
        patch = """<patch><modify>
            <claim id="C1">
                <add_evidence>
                    <quote source="expert_3">additional evidence</quote>
                </add_evidence>
            </claim>
        </modify></patch>"""
        result = denoiser._apply_patch(sample_synthesis, patch)
        c1 = [c for c in result.claims if c.claim_id == "C1"][0]
        assert len(c1.sources) == 2
        assert c1.sources[0].verification_status == "verified"
        assert c1.sources[1].verification_status == "unverified"


class TestSynthesisApplyPatchModifyUpdateText:
    def test_modify_update_text(self, denoiser, sample_synthesis):
        patch = """<patch><modify>
            <claim id="C1"><update_text>Updated claim</update_text></claim>
        </modify></patch>"""
        result = denoiser._apply_patch(sample_synthesis, patch)
        c1 = [c for c in result.claims if c.claim_id == "C1"][0]
        assert c1.text == "Updated claim"
        assert c1.sources[0].verification_status == "verified"


class TestSynthesisApplyPatchRemoveClaim:
    def test_remove_claim(self, denoiser, sample_synthesis):
        patch = """<patch><remove><claim id="C3"/></remove></patch>"""
        result = denoiser._apply_patch(sample_synthesis, patch)
        assert len(result.claims) == 2
        assert all(c.claim_id != "C3" for c in result.claims)


class TestSynthesisApplyPatchPreservesVerification:
    def test_preserves_verification(self, denoiser, sample_synthesis):
        patch = """<patch>
            <add>
                <claim id="new_C1">
                    <text>New</text>
                    <sources><source id="expert_3">new q</source></sources>
                </claim>
            </add>
            <modify>
                <claim id="C1">
                    <add_evidence><quote source="expert_3">extra</quote></add_evidence>
                </claim>
            </modify>
            <remove><claim id="C3"/></remove>
        </patch>"""
        result = denoiser._apply_patch(sample_synthesis, patch)
        
        # C2 untouched
        c2 = [c for c in result.claims if c.claim_id == "C2"][0]
        assert c2.sources[0].verification_status == "verified"
        
        # C1 modified — original evidence preserved
        c1 = [c for c in result.claims if c.claim_id == "C1"][0]
        assert c1.sources[0].verification_status == "verified"
        assert c1.sources[1].verification_status == "unverified"


class TestSynthesisApplyPatchDeepCopy:
    def test_deep_copy(self, denoiser, sample_synthesis):
        patch = """<patch><modify>
            <claim id="C1"><update_text>Changed</update_text></claim>
        </modify></patch>"""
        result = denoiser._apply_patch(sample_synthesis, patch)
        assert sample_synthesis.claims[0].text == "Claim one"
        assert result.claims[0].text == "Changed"


class TestSynthesisApplyPatchInvalidRef:
    def test_invalid_modify_ref(self, denoiser, sample_synthesis):
        patch = """<patch><modify>
            <claim id="nonexistent"><update_text>X</update_text></claim>
        </modify></patch>"""
        with pytest.raises(ValueError, match="non-existent claim"):
            denoiser._apply_patch(sample_synthesis, patch)


class TestSynthesisApplyPatchEmpty:
    def test_empty_patch(self, denoiser, sample_synthesis):
        patch = """<patch/>"""
        result = denoiser._apply_patch(sample_synthesis, patch)
        assert len(result.claims) == len(sample_synthesis.claims)


class TestSynthesisApplyPatchAddCounterargument:
    def test_add_counterargument(self, denoiser, sample_synthesis):
        patch = """<patch><modify>
            <claim id="C2">
                <add_counterargument>New dissent</add_counterargument>
            </claim>
        </modify></patch>"""
        result = denoiser._apply_patch(sample_synthesis, patch)
        c2 = [c for c in result.claims if c.claim_id == "C2"][0]
        assert "New dissent" in c2.counterarguments
