"""Tests for _normalise_source_ids in strategies.py."""
from dataclasses import replace
from consensus.domain.models import (
    Claim,
    ExpertResponse,
    SourceReference,
    Synthesis,
)
from consensus.summarise.strategies import _normalise_source_ids


def _make_synthesis(claims_sources: list[list[tuple[str, str]]]) -> Synthesis:
    claims = []
    for sources in claims_sources:
        refs = tuple(SourceReference(source_id=sid, quote=q) for sid, q in sources)
        claims.append(Claim(claim_id=f"c{len(claims)}", text="claim", sources=refs, agreement_level="consensus"))
    from datetime import datetime, timezone
    return Synthesis(
        schema_version="1.0",
        study_id="test",
        round_id="1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test",
        prompt_version="1",
        code_version="test",
        claims=tuple(claims),
        areas_of_agreement=(),
        areas_of_disagreement=(),
    )


def _responses(*ids: str) -> list[ExpertResponse]:
    return [
        ExpertResponse(response_id=eid, claims=(), evidence=())
        for eid in ids
    ]


def test_strips_node_suffix():
    syn = _make_synthesis([
        [("expert_01_c001", "quote A"), ("expert_02_c006:evidence_0", "quote B")],
    ])
    responses = _responses("expert_01", "expert_02")
    result = _normalise_source_ids(syn, responses)
    ids = [s.source_id for s in result.claims[0].sources]
    assert ids == ["expert_01", "expert_02"]


def test_preserves_plain_ids():
    syn = _make_synthesis([
        [("expert_01", "quote A"), ("expert_02", "quote B")],
    ])
    responses = _responses("expert_01", "expert_02")
    result = _normalise_source_ids(syn, responses)
    ids = [s.source_id for s in result.claims[0].sources]
    assert ids == ["expert_01", "expert_02"]


def test_deduplicates_after_normalisation():
    syn = _make_synthesis([
        [
            ("expert_01_c001", "same quote"),
            ("expert_01_c002", "same quote"),
        ],
    ])
    responses = _responses("expert_01")
    result = _normalise_source_ids(syn, responses)
    assert len(result.claims[0].sources) == 1
    assert result.claims[0].sources[0].source_id == "expert_01"


def test_unknown_ids_preserved():
    syn = _make_synthesis([
        [("unknown_source", "quote")],
    ])
    responses = _responses("expert_01")
    result = _normalise_source_ids(syn, responses)
    assert result.claims[0].sources[0].source_id == "unknown_source"


def test_longer_id_matched_first():
    """expert_010 should not be matched by expert_01 prefix."""
    syn = _make_synthesis([
        [("expert_010_c001", "quote")],
    ])
    responses = _responses("expert_01", "expert_010")
    result = _normalise_source_ids(syn, responses)
    assert result.claims[0].sources[0].source_id == "expert_010"


def test_colon_separator():
    syn = _make_synthesis([
        [("expert_01:evidence_0", "quote")],
    ])
    responses = _responses("expert_01")
    result = _normalise_source_ids(syn, responses)
    assert result.claims[0].sources[0].source_id == "expert_01"


def test_new_prefix_with_expert_id():
    """new_{expert_id}_{node} should map to expert_id."""
    syn = _make_synthesis([
        [("new_expert_01_c002_a", "quote")],
    ])
    responses = _responses("expert_01", "expert_02")
    result = _normalise_source_ids(syn, responses)
    assert result.claims[0].sources[0].source_id == "expert_01"


def test_new_prefix_with_evidence_suffix():
    """new_{expert_id}_{node}:evidence_0 should map to expert_id."""
    syn = _make_synthesis([
        [("new_expert_01_c002_a:evidence_0", "quote")],
    ])
    responses = _responses("expert_01", "expert_02")
    result = _normalise_source_ids(syn, responses)
    assert result.claims[0].sources[0].source_id == "expert_01"


def test_new_prefix_no_expert_match():
    """new_{unknown} should be preserved as-is."""
    syn = _make_synthesis([
        [("new_bond_consensus_b:evidence_0", "quote")],
    ])
    responses = _responses("expert_01")
    result = _normalise_source_ids(syn, responses)
    assert result.claims[0].sources[0].source_id == "new_bond_consensus_b:evidence_0"


def test_new_prefix_non_expert_with_evidence():
    """new_c02_004b:evidence_0 - no expert match, preserved."""
    syn = _make_synthesis([
        [("new_c02_004b:evidence_0", "quote")],
    ])
    responses = _responses("expert_01")
    result = _normalise_source_ids(syn, responses)
    assert result.claims[0].sources[0].source_id == "new_c02_004b:evidence_0"
