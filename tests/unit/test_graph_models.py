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





class TestEvidenceTypeRoundTrip:
    """Verify evidence_type annotations survive serialisation round-trip."""

    def test_serialize_injects_evidence_type_on_nodes(self):
        from consensus.diffusion.state_io import serialize_artefact
        g = ArgumentationGraph(
            schema_version=SCHEMA_VERSION,
            study_id="s", round_id="r", question_id="q",
            generated_at=datetime.now(timezone.utc),
            model="m", prompt_version="v1", code_version="c",
            nodes=(GraphNode(node_id="N1", node_type="evidence_quote", text="t", sources=("s1",)),),
            edges=(),
            node_annotations=(("N1", "evidence_type", "research_finding"),),
        )
        d = serialize_artefact(g)
        node = [n for n in d["nodes"] if n["node_id"] == "N1"][0]
        assert node["evidence_type"] == "research_finding"

    def test_round_trip_preserves_annotations(self):
        from consensus.diffusion.state_io import serialize_artefact, deserialize_artefact
        annotations = (
            ("N1", "evidence_type", "case_study"),
            ("E1", "edge_strength", "strong"),
        )
        g = ArgumentationGraph(
            schema_version=SCHEMA_VERSION,
            study_id="s", round_id="r", question_id="q",
            generated_at=datetime.now(timezone.utc),
            model="m", prompt_version="v1", code_version="c",
            nodes=(GraphNode(node_id="N1", node_type="evidence_quote", text="t", sources=("s1",)),),
            edges=(GraphEdge(edge_id="E1", edge_type="supports", from_node="N1", to_node="N1", sources=("s1",)),),
            node_annotations=annotations,
        )
        d = serialize_artefact(g)
        g2 = deserialize_artefact(d, "graph")
        assert g2.node_annotations == annotations

    def test_verify_graph_quotes_preserves_annotations(self):
        from consensus.diffusion.graph_tasks import verify_graph_quotes
        from consensus.domain.models import ExpertResponse
        annotations = (("N1", "evidence_type", "expert_opinion"),)
        g = ArgumentationGraph(
            schema_version=SCHEMA_VERSION,
            study_id="s", round_id="r", question_id="q",
            generated_at=datetime.now(timezone.utc),
            model="m", prompt_version="v1", code_version="c",
            nodes=(GraphNode(node_id="N1", node_type="evidence_quote", text="t", sources=("e1",)),),
            edges=(),
            node_annotations=annotations,
        )
        resp = ExpertResponse(response_id="e1", claims=(), evidence=())
        verified, _ = verify_graph_quotes(g, [resp])
        assert verified.node_annotations == annotations
