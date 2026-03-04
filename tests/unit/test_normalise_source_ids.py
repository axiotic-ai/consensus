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


def test_new_prefix_no_expert_match_no_graph():
    """new_{unknown} without graph should be preserved as-is."""
    syn = _make_synthesis([
        [("new_bond_consensus_b:evidence_0", "quote")],
    ])
    responses = _responses("expert_01")
    result = _normalise_source_ids(syn, responses)
    assert result.claims[0].sources[0].source_id == "new_bond_consensus_b:evidence_0"


def test_new_prefix_non_expert_no_graph():
    """new_c02_004b:evidence_0 without graph - no expert match, preserved."""
    syn = _make_synthesis([
        [("new_c02_004b:evidence_0", "quote")],
    ])
    responses = _responses("expert_01")
    result = _normalise_source_ids(syn, responses)
    assert result.claims[0].sources[0].source_id == "new_c02_004b:evidence_0"


# --- Graph-based provenance resolution ---

from consensus.domain.models import ArgumentationGraph, GraphNode


def _make_graph(node_specs: list[tuple[str, tuple[str, ...]]]) -> ArgumentationGraph:
    """Build a minimal graph from (node_id, sources) pairs."""
    from datetime import datetime, timezone
    nodes = tuple(
        GraphNode(node_id=nid, node_type="claim", text="text", sources=srcs)
        for nid, srcs in node_specs
    )
    return ArgumentationGraph(
        schema_version="1.0",
        study_id="test",
        round_id="1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test",
        prompt_version="1",
        code_version="test",
        nodes=nodes,
        edges=(),
    )


def test_graph_resolves_new_bond_consensus():
    """new_bond_consensus_b resolved via graph node sources."""
    syn = _make_synthesis([
        [("new_bond_consensus_b", "quote")],
    ])
    responses = _responses("expert_01", "expert_04")
    graph = _make_graph([("new_bond_consensus_b", ("expert_04",))])
    result = _normalise_source_ids(syn, responses, graph=graph)
    assert result.claims[0].sources[0].source_id == "expert_04"


def test_graph_resolves_new_c02_004b():
    """new_c02_004b resolved via graph node sources."""
    syn = _make_synthesis([
        [("new_c02_004b", "quote")],
    ])
    responses = _responses("expert_01", "expert_02")
    graph = _make_graph([("new_c02_004b", ("expert_02",))])
    result = _normalise_source_ids(syn, responses, graph=graph)
    assert result.claims[0].sources[0].source_id == "expert_02"


def test_graph_resolves_with_evidence_suffix():
    """new_c02_004b:evidence_0 — strips suffix then resolves via graph."""
    syn = _make_synthesis([
        [("new_c02_004b:evidence_0", "quote")],
    ])
    responses = _responses("expert_02")
    graph = _make_graph([("new_c02_004b", ("expert_02",))])
    result = _normalise_source_ids(syn, responses, graph=graph)
    assert result.claims[0].sources[0].source_id == "expert_02"


def test_graph_multi_source_picks_valid():
    """Graph node with multiple sources — picks first valid expert."""
    syn = _make_synthesis([
        [("new_consensus_x", "quote")],
    ])
    responses = _responses("expert_01", "expert_03")
    graph = _make_graph([("new_consensus_x", ("expert_03", "expert_01"))])
    result = _normalise_source_ids(syn, responses, graph=graph)
    assert result.claims[0].sources[0].source_id in ("expert_01", "expert_03")


def test_graph_no_valid_source_preserved():
    """Graph node sources don't match any response — preserved as-is."""
    syn = _make_synthesis([
        [("new_orphan_node", "quote")],
    ])
    responses = _responses("expert_01")
    graph = _make_graph([("new_orphan_node", ("expert_99",))])
    result = _normalise_source_ids(syn, responses, graph=graph)
    assert result.claims[0].sources[0].source_id == "new_orphan_node"


def test_prefix_match_still_preferred_over_graph():
    """Prefix matching should still work even when graph is provided."""
    syn = _make_synthesis([
        [("new_expert_01_c002_a", "quote")],
    ])
    responses = _responses("expert_01", "expert_02")
    graph = _make_graph([("expert_01_c002_a", ("expert_02",))])  # graph says expert_02
    result = _normalise_source_ids(syn, responses, graph=graph)
    # Prefix match wins: expert_01
    assert result.claims[0].sources[0].source_id == "expert_01"
