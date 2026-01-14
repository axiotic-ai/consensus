"""Unit tests for argumentation graph models."""

from __future__ import annotations

from datetime import datetime, timezone

from consensus.domain import (
    ArgumentationGraph,
    GraphEdge,
    GraphNode,
    SourceReference,
)
from consensus.domain.models import SCHEMA_VERSION


class TestGraphNode:
    """Tests for GraphNode model."""

    def test_create_claim_node(self) -> None:
        """Create a claim node."""
        node = GraphNode(
            node_id="c001",
            node_type="claim",
            text="Test claim",
            sources=("r1", "r2"),
            evidence=(
                SourceReference(source_id="r1", quote="Supporting quote"),
            ),
        )

        assert node.node_id == "c001"
        assert node.node_type == "claim"
        assert len(node.sources) == 2
        assert len(node.evidence) == 1

    def test_create_evidence_node(self) -> None:
        """Create an evidence quote node."""
        node = GraphNode(
            node_id="e001",
            node_type="evidence_quote",
            text="Verbatim evidence text",
            sources=("r1",),
        )

        assert node.node_type == "evidence_quote"
        assert node.evidence == ()  # Default empty

    def test_immutable(self) -> None:
        """GraphNode should be immutable."""
        node = GraphNode(
            node_id="c001",
            node_type="claim",
            text="Test",
            sources=("r1",),
        )

        try:
            node.text = "Modified"  # type: ignore[misc]
            assert False, "Should have raised"
        except AttributeError:
            pass


class TestGraphEdge:
    """Tests for GraphEdge model."""

    def test_create_support_edge(self) -> None:
        """Create a support edge."""
        edge = GraphEdge(
            edge_id="x001",
            edge_type="supports",
            from_node="e001",
            to_node="c001",
            sources=("r1",),
        )

        assert edge.edge_type == "supports"
        assert edge.from_node == "e001"
        assert edge.to_node == "c001"

    def test_create_attack_edge(self) -> None:
        """Create an attack edge."""
        edge = GraphEdge(
            edge_id="x002",
            edge_type="attacks",
            from_node="c002",
            to_node="c001",
            sources=("r2",),
            evidence=(
                SourceReference(source_id="r2", quote="Contradicting evidence"),
            ),
        )

        assert edge.edge_type == "attacks"
        assert len(edge.evidence) == 1

    def test_immutable(self) -> None:
        """GraphEdge should be immutable."""
        edge = GraphEdge(
            edge_id="x001",
            edge_type="supports",
            from_node="e001",
            to_node="c001",
            sources=("r1",),
        )

        try:
            edge.edge_type = "attacks"  # type: ignore[misc]
            assert False, "Should have raised"
        except AttributeError:
            pass


class TestArgumentationGraph:
    """Tests for ArgumentationGraph model."""

    def test_create_full_graph(self) -> None:
        """Create a complete argumentation graph."""
        nodes = (
            GraphNode(
                node_id="c001",
                node_type="claim",
                text="Claim 1",
                sources=("r1",),
            ),
            GraphNode(
                node_id="e001",
                node_type="evidence_quote",
                text="Evidence 1",
                sources=("r1",),
            ),
        )
        edges = (
            GraphEdge(
                edge_id="x001",
                edge_type="supports",
                from_node="e001",
                to_node="c001",
                sources=("r1",),
            ),
        )

        graph = ArgumentationGraph(
            schema_version=SCHEMA_VERSION,
            study_id="study_001",
            round_id="round_1",
            question_id="q_1",
            generated_at=datetime.now(timezone.utc),
            model="test-model",
            prompt_version="v1",
            code_version="abc123",
            nodes=nodes,
            edges=edges,
        )

        assert graph.schema_version == SCHEMA_VERSION
        assert len(graph.nodes) == 2
        assert len(graph.edges) == 1

    def test_empty_graph(self) -> None:
        """Can create an empty graph."""
        graph = ArgumentationGraph(
            schema_version=SCHEMA_VERSION,
            study_id="study_001",
            round_id="round_1",
            question_id="q_1",
            generated_at=datetime.now(timezone.utc),
            model="test-model",
            prompt_version="v1",
            code_version="abc123",
            nodes=(),
            edges=(),
        )

        assert len(graph.nodes) == 0
        assert len(graph.edges) == 0

    def test_immutable(self) -> None:
        """ArgumentationGraph should be immutable."""
        graph = ArgumentationGraph(
            schema_version=SCHEMA_VERSION,
            study_id="study_001",
            round_id="round_1",
            question_id="q_1",
            generated_at=datetime.now(timezone.utc),
            model="test-model",
            prompt_version="v1",
            code_version="abc123",
            nodes=(),
            edges=(),
        )

        try:
            graph.study_id = "study_002"  # type: ignore[misc]
            assert False, "Should have raised"
        except AttributeError:
            pass



