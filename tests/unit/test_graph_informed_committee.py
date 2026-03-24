"""Tests for graph-informed committee synthesis."""

from consensus.domain.models import ArgumentationGraph, GraphNode, GraphEdge, SCHEMA_VERSION
from consensus.summarise.strategies import CommitteeStrategy
from datetime import datetime, timezone


def _make_graph(nodes=(), edges=()):
    return ArgumentationGraph(
        schema_version=SCHEMA_VERSION,
        study_id="s1",
        round_id="r1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test",
        prompt_version="v1",
        code_version="test",
        nodes=tuple(nodes),
        edges=tuple(edges),
    )


class TestCompactGraphSummary:
    def test_empty_graph_returns_none(self):
        graph = _make_graph()
        assert CommitteeStrategy._compact_graph_summary(graph) is None

    def test_no_claim_nodes_returns_none(self):
        graph = _make_graph(nodes=[
            GraphNode(node_id="E1", node_type="evidence_quote", text="some evidence", sources=("expert_01",)),
        ])
        assert CommitteeStrategy._compact_graph_summary(graph) is None

    def test_basic_claims_rendered(self):
        graph = _make_graph(nodes=[
            GraphNode(node_id="C1", node_type="claim", text="Claim one", sources=("expert_01", "expert_02")),
            GraphNode(node_id="C2", node_type="claim", text="Claim two", sources=("expert_03",)),
        ])
        result = CommitteeStrategy._compact_graph_summary(graph)
        assert result is not None
        assert "Claim one" in result
        assert "Claim two" in result
        assert "experts 1, 2" in result
        assert "2 claims" in result
        assert "SINGLE-EXPERT" in result  # Claim two has only 1 source

    def test_edges_rendered(self):
        graph = _make_graph(
            nodes=[
                GraphNode(node_id="C1", node_type="claim", text="Attacker claim", sources=("e1",)),
                GraphNode(node_id="C2", node_type="claim", text="Target claim", sources=("e2",)),
            ],
            edges=[
                GraphEdge(edge_id="E1", edge_type="attacks", from_node="C1", to_node="C2", sources=("e1",)),
            ],
        )
        result = CommitteeStrategy._compact_graph_summary(graph)
        assert "Challenged by" in result
        assert "Attacker claim" in result
        assert "1 conflicts" in result

    def test_corroboration_summary(self):
        graph = _make_graph(nodes=[
            GraphNode(node_id="C1", node_type="claim", text="Popular", sources=("e1", "e2", "e3")),
            GraphNode(node_id="C2", node_type="claim", text="Solo", sources=("e4",)),
        ])
        result = CommitteeStrategy._compact_graph_summary(graph)
        assert "Popular" in result
        assert "3/" in result  # 3 out of total
        assert "SINGLE-EXPERT" in result
        assert "Solo" in result
