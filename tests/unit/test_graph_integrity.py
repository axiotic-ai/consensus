"""Unit tests for argumentation graph referential integrity.

Validates that graphs maintain structural invariants:
- Edge references point to valid nodes
- No orphaned nodes (except root claims)
- No self-referencing edges
- Edge types are from the allowed set
- Source references point to valid expert response IDs
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from consensus.domain.models import (
    ArgumentationGraph,
    GraphEdge,
    GraphNode,
    SourceReference,
    SCHEMA_VERSION,
)
from consensus.domain.errors import ValidationError


# ---------------------------------------------------------------------------
# Graph validation helpers (tested here, could be promoted to domain layer)
# ---------------------------------------------------------------------------

VALID_EDGE_TYPES = {"supports", "attacks", "refines", "about", "depends_on"}


def validate_graph_integrity(
    graph: ArgumentationGraph,
    valid_response_ids: frozenset[str] | None = None,
) -> list[str]:
    """Validate graph referential integrity. Returns list of error strings."""
    errors: list[str] = []
    node_ids = {n.node_id for n in graph.nodes}

    # 1. Every edge references valid source and target node IDs
    for edge in graph.edges:
        if edge.from_node not in node_ids:
            errors.append(f"Edge {edge.edge_id}: from_node '{edge.from_node}' not in graph nodes")
        if edge.to_node not in node_ids:
            errors.append(f"Edge {edge.edge_id}: to_node '{edge.to_node}' not in graph nodes")

    # 2. No orphaned nodes (every node connected to at least one edge, or is a root claim)
    connected_nodes: set[str] = set()
    for edge in graph.edges:
        connected_nodes.add(edge.from_node)
        connected_nodes.add(edge.to_node)
    for node in graph.nodes:
        if node.node_id not in connected_nodes and node.node_type != "claim":
            errors.append(f"Node {node.node_id}: orphaned (type={node.node_type}, not connected to any edge)")

    # 3. No self-referencing edges
    for edge in graph.edges:
        if edge.from_node == edge.to_node:
            errors.append(f"Edge {edge.edge_id}: self-referencing ({edge.from_node} -> {edge.to_node})")

    # 4. Edge types are valid
    for edge in graph.edges:
        if edge.edge_type not in VALID_EDGE_TYPES:
            errors.append(f"Edge {edge.edge_id}: invalid edge_type '{edge.edge_type}'")

    # 5. Source references in nodes point to valid expert response IDs
    if valid_response_ids is not None:
        for node in graph.nodes:
            for src in node.sources:
                if src not in valid_response_ids:
                    errors.append(f"Node {node.node_id}: source '{src}' not in valid response IDs")

    return errors


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_graph(
    nodes: tuple[GraphNode, ...],
    edges: tuple[GraphEdge, ...],
) -> ArgumentationGraph:
    return ArgumentationGraph(
        schema_version=SCHEMA_VERSION,
        study_id="test_study",
        round_id="round_1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test-model",
        prompt_version="v1",
        code_version="abc123",
        nodes=nodes,
        edges=edges,
    )


# ---------------------------------------------------------------------------
# Valid graph tests
# ---------------------------------------------------------------------------

class TestValidGraphs:
    """Graphs that should pass all integrity checks."""

    def test_simple_valid_graph(self) -> None:
        """Two nodes connected by one edge."""
        nodes = (
            GraphNode("c1", "claim", "Claim 1", ("r1",)),
            GraphNode("e1", "evidence_quote", "Evidence 1", ("r1",)),
        )
        edges = (
            GraphEdge("x1", "supports", "e1", "c1", ("r1",)),
        )
        graph = _make_graph(nodes, edges)
        errors = validate_graph_integrity(graph, frozenset({"r1"}))
        assert errors == []

    def test_standalone_root_claim_is_valid(self) -> None:
        """A claim node with no edges is valid (root claim)."""
        nodes = (
            GraphNode("c1", "claim", "Standalone claim", ("r1",)),
        )
        graph = _make_graph(nodes, edges=())
        errors = validate_graph_integrity(graph, frozenset({"r1"}))
        assert errors == []

    def test_complex_valid_graph(self) -> None:
        """Multiple nodes and edges with various edge types."""
        nodes = (
            GraphNode("c1", "claim", "Claim 1", ("r1",)),
            GraphNode("c2", "claim", "Claim 2", ("r2",)),
            GraphNode("e1", "evidence_quote", "Evidence 1", ("r1",)),
            GraphNode("cc1", "counterclaim", "Counter 1", ("r2",)),
        )
        edges = (
            GraphEdge("x1", "supports", "e1", "c1", ("r1",)),
            GraphEdge("x2", "attacks", "cc1", "c1", ("r2",)),
            GraphEdge("x3", "refines", "c2", "c1", ("r1", "r2")),
        )
        graph = _make_graph(nodes, edges)
        errors = validate_graph_integrity(graph, frozenset({"r1", "r2"}))
        assert errors == []

    def test_all_valid_edge_types(self) -> None:
        """Every valid edge type passes."""
        nodes = (
            GraphNode("c1", "claim", "Claim", ("r1",)),
            GraphNode("e1", "evidence_quote", "Ev1", ("r1",)),
            GraphNode("e2", "evidence_quote", "Ev2", ("r1",)),
            GraphNode("e3", "evidence_quote", "Ev3", ("r1",)),
            GraphNode("e4", "evidence_quote", "Ev4", ("r1",)),
            GraphNode("e5", "evidence_quote", "Ev5", ("r1",)),
        )
        edges = tuple(
            GraphEdge(f"x{i}", etype, f"e{i}", "c1", ("r1",))
            for i, etype in enumerate(VALID_EDGE_TYPES, 1)
        )
        graph = _make_graph(nodes, edges)
        errors = validate_graph_integrity(graph)
        assert errors == []

    def test_empty_graph_is_valid(self) -> None:
        """Empty graph passes validation."""
        graph = _make_graph(nodes=(), edges=())
        assert validate_graph_integrity(graph) == []


# ---------------------------------------------------------------------------
# Broken graph tests
# ---------------------------------------------------------------------------

class TestBrokenGraphs:
    """Graphs with integrity violations."""

    def test_edge_references_missing_source_node(self) -> None:
        """Edge from_node doesn't exist."""
        nodes = (
            GraphNode("c1", "claim", "Claim 1", ("r1",)),
        )
        edges = (
            GraphEdge("x1", "supports", "MISSING", "c1", ("r1",)),
        )
        graph = _make_graph(nodes, edges)
        errors = validate_graph_integrity(graph)
        assert len(errors) == 1
        assert "from_node 'MISSING'" in errors[0]

    def test_edge_references_missing_target_node(self) -> None:
        """Edge to_node doesn't exist."""
        nodes = (
            GraphNode("e1", "evidence_quote", "Evidence", ("r1",)),
        )
        edges = (
            GraphEdge("x1", "supports", "e1", "MISSING", ("r1",)),
        )
        graph = _make_graph(nodes, edges)
        errors = validate_graph_integrity(graph)
        assert any("to_node 'MISSING'" in e for e in errors)

    def test_orphaned_evidence_node(self) -> None:
        """Evidence node not connected to any edge."""
        nodes = (
            GraphNode("c1", "claim", "Claim", ("r1",)),
            GraphNode("e1", "evidence_quote", "Orphan evidence", ("r1",)),
        )
        graph = _make_graph(nodes, edges=())
        errors = validate_graph_integrity(graph)
        assert len(errors) == 1
        assert "orphaned" in errors[0]
        assert "e1" in errors[0]

    def test_orphaned_counterclaim(self) -> None:
        """Counterclaim node not connected to any edge is orphaned."""
        nodes = (
            GraphNode("cc1", "counterclaim", "Lone counter", ("r1",)),
        )
        graph = _make_graph(nodes, edges=())
        errors = validate_graph_integrity(graph)
        assert len(errors) == 1
        assert "orphaned" in errors[0]

    def test_self_referencing_edge(self) -> None:
        """Edge where from_node == to_node."""
        nodes = (
            GraphNode("c1", "claim", "Self-ref", ("r1",)),
        )
        edges = (
            GraphEdge("x1", "supports", "c1", "c1", ("r1",)),
        )
        graph = _make_graph(nodes, edges)
        errors = validate_graph_integrity(graph)
        assert any("self-referencing" in e for e in errors)

    def test_invalid_edge_type(self) -> None:
        """Edge type not in the valid set."""
        nodes = (
            GraphNode("c1", "claim", "A", ("r1",)),
            GraphNode("c2", "claim", "B", ("r1",)),
        )
        # "qualifies" is not a valid type — valid ones are supports, attacks, refines, about, depends_on
        edges = (
            GraphEdge("x1", "qualifies", "c1", "c2", ("r1",)),  # type: ignore[arg-type]
        )
        graph = _make_graph(nodes, edges)
        errors = validate_graph_integrity(graph)
        assert any("invalid edge_type" in e for e in errors)

    def test_invalid_source_reference(self) -> None:
        """Node source ID not in valid response IDs."""
        nodes = (
            GraphNode("c1", "claim", "Claim", ("r999",)),
        )
        graph = _make_graph(nodes, edges=())
        errors = validate_graph_integrity(graph, frozenset({"r1", "r2"}))
        assert any("r999" in e for e in errors)

    def test_multiple_errors_detected(self) -> None:
        """Multiple integrity violations detected at once."""
        nodes = (
            GraphNode("c1", "claim", "Claim", ("r1",)),
            GraphNode("e1", "evidence_quote", "Orphan", ("r_bad",)),
        )
        edges = (
            GraphEdge("x1", "supports", "c1", "c1", ("r1",)),  # self-ref
            GraphEdge("x2", "attacks", "GHOST", "c1", ("r1",)),  # missing node
        )
        graph = _make_graph(nodes, edges)
        errors = validate_graph_integrity(graph, frozenset({"r1"}))
        # Should find: self-ref, missing from_node, orphaned e1, bad source r_bad
        assert len(errors) >= 3
