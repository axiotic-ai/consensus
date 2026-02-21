"""Unit tests for graph patch resolver (_apply_patch)."""

from datetime import datetime, timezone

import pytest

from consensus.diffusion.graph_tasks import GraphDenoiser
from consensus.domain.models import (
    ArgumentationGraph,
    GraphEdge,
    GraphNode,
    SourceReference,
    SCHEMA_VERSION,
)


def _make_graph(nodes=None, edges=None):
    """Helper to create a test graph."""
    return ArgumentationGraph(
        schema_version=SCHEMA_VERSION,
        study_id="test",
        round_id="r1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test-model",
        prompt_version="v1",
        code_version="test",
        nodes=tuple(nodes or []),
        edges=tuple(edges or []),
    )


def _make_denoiser():
    """Create a GraphDenoiser with mocked dependencies (only _apply_patch needs no LLM)."""
    return GraphDenoiser.__new__(GraphDenoiser)


@pytest.fixture
def denoiser():
    return _make_denoiser()


@pytest.fixture
def sample_graph():
    """Graph with 3 nodes (2 verified, 1 unverified) and 2 edges."""
    nodes = [
        GraphNode(
            node_id="n1", node_type="claim", text="Claim one",
            sources=("expert_1",),
            evidence=(
                SourceReference(source_id="expert_1", quote="quote1", verification_status="verified", match_score=1.0),
            ),
        ),
        GraphNode(
            node_id="n2", node_type="claim", text="Claim two",
            sources=("expert_2",),
            evidence=(
                SourceReference(source_id="expert_2", quote="quote2", verification_status="verified", match_score=0.95),
            ),
        ),
        GraphNode(
            node_id="n3", node_type="evidence_quote", text="Evidence three",
            sources=("expert_1",),
            evidence=(
                SourceReference(source_id="expert_1", quote="quote3", verification_status="unverified", match_score=-1.0),
            ),
        ),
    ]
    edges = [
        GraphEdge(edge_id="e1", edge_type="supports", from_node="n3", to_node="n1", sources=("expert_1",)),
        GraphEdge(edge_id="e2", edge_type="attacks", from_node="n2", to_node="n1", sources=("expert_2",)),
    ]
    return _make_graph(nodes, edges)


class TestApplyPatchAddNode:
    def test_add_node(self, denoiser, sample_graph):
        patch = """<patch><add>
            <node id="new_n1" type="claim">
                <text>New claim</text>
                <sources><source>expert_3</source></sources>
                <evidence><quote source="expert_3">new quote</quote></evidence>
            </node>
        </add></patch>"""
        result = denoiser._apply_patch(sample_graph, patch)
        assert len(result.nodes) == 4
        new_node = [n for n in result.nodes if n.node_id == "new_n1"][0]
        assert new_node.text == "New claim"
        assert new_node.evidence[0].verification_status == "unverified"
        assert new_node.evidence[0].match_score == -1.0


class TestApplyPatchAddEdge:
    def test_add_edge(self, denoiser, sample_graph):
        patch = """<patch><add>
            <edge id="new_e1" type="supports" from="n2" to="n1"/>
        </add></patch>"""
        result = denoiser._apply_patch(sample_graph, patch)
        assert len(result.edges) == 3
        new_edge = [e for e in result.edges if e.edge_id == "new_e1"][0]
        assert new_edge.from_node == "n2"

    def test_add_edge_to_new_node(self, denoiser, sample_graph):
        """Edge can reference a node added in the same patch."""
        patch = """<patch><add>
            <node id="new_n1" type="claim"><text>X</text><sources><source>e1</source></sources></node>
            <edge id="new_e1" type="supports" from="new_n1" to="n1"/>
        </add></patch>"""
        result = denoiser._apply_patch(sample_graph, patch)
        assert len(result.nodes) == 4
        assert len(result.edges) == 3


class TestApplyPatchModifyAddEvidence:
    def test_modify_add_evidence(self, denoiser, sample_graph):
        patch = """<patch><modify>
            <node id="n1">
                <add_evidence>
                    <quote source="expert_2">additional quote</quote>
                </add_evidence>
            </node>
        </modify></patch>"""
        result = denoiser._apply_patch(sample_graph, patch)
        n1 = [n for n in result.nodes if n.node_id == "n1"][0]
        assert len(n1.evidence) == 2
        # Original evidence preserved
        assert n1.evidence[0].verification_status == "verified"
        assert n1.evidence[0].match_score == 1.0
        # New evidence is unverified
        assert n1.evidence[1].verification_status == "unverified"


class TestApplyPatchModifyUpdateText:
    def test_modify_update_text(self, denoiser, sample_graph):
        patch = """<patch><modify>
            <node id="n1">
                <update_text>Updated claim text</update_text>
            </node>
        </modify></patch>"""
        result = denoiser._apply_patch(sample_graph, patch)
        n1 = [n for n in result.nodes if n.node_id == "n1"][0]
        assert n1.text == "Updated claim text"
        # Evidence unchanged
        assert n1.evidence[0].verification_status == "verified"


class TestApplyPatchRemoveNode:
    def test_remove_node(self, denoiser, sample_graph):
        patch = """<patch><remove>
            <node id="n3"/>
        </remove></patch>"""
        result = denoiser._apply_patch(sample_graph, patch)
        assert len(result.nodes) == 2
        assert all(n.node_id != "n3" for n in result.nodes)
        # Edge e1 (n3->n1) should also be removed
        assert len(result.edges) == 1
        assert result.edges[0].edge_id == "e2"


class TestApplyPatchRemoveEdge:
    def test_remove_edge(self, denoiser, sample_graph):
        patch = """<patch><remove>
            <edge id="e1"/>
        </remove></patch>"""
        result = denoiser._apply_patch(sample_graph, patch)
        assert len(result.edges) == 1
        assert len(result.nodes) == 3  # Nodes untouched


class TestApplyPatchPreservesVerification:
    def test_preserves_verification(self, denoiser, sample_graph):
        """R8 scenario: add 1 node, modify 1 verified node, remove 1 unverified node."""
        patch = """<patch>
            <add>
                <node id="new_n1" type="claim">
                    <text>Brand new</text>
                    <sources><source>expert_3</source></sources>
                    <evidence><quote source="expert_3">new evidence</quote></evidence>
                </node>
            </add>
            <modify>
                <node id="n1">
                    <add_evidence>
                        <quote source="expert_3">extra quote for n1</quote>
                    </add_evidence>
                </node>
            </modify>
            <remove>
                <node id="n3"/>
            </remove>
        </patch>"""
        result = denoiser._apply_patch(sample_graph, patch)
        
        # n2 untouched — verified status preserved
        n2 = [n for n in result.nodes if n.node_id == "n2"][0]
        assert n2.evidence[0].verification_status == "verified"
        assert n2.evidence[0].match_score == 0.95
        
        # n1 modified — original evidence preserved, new evidence unverified
        n1 = [n for n in result.nodes if n.node_id == "n1"][0]
        assert n1.evidence[0].verification_status == "verified"
        assert n1.evidence[1].verification_status == "unverified"
        
        # new_n1 — all evidence unverified
        new_n1 = [n for n in result.nodes if n.node_id == "new_n1"][0]
        assert new_n1.evidence[0].verification_status == "unverified"
        
        # n3 removed
        assert all(n.node_id != "n3" for n in result.nodes)


class TestApplyPatchDeepCopy:
    def test_deep_copy(self, denoiser, sample_graph):
        patch = """<patch><modify>
            <node id="n1"><update_text>Changed</update_text></node>
        </modify></patch>"""
        result = denoiser._apply_patch(sample_graph, patch)
        # Original unchanged
        assert sample_graph.nodes[0].text == "Claim one"
        assert result.nodes[0].text == "Changed"


class TestApplyPatchInvalidNodeRef:
    def test_invalid_modify_ref(self, denoiser, sample_graph):
        patch = """<patch><modify>
            <node id="nonexistent"><update_text>X</update_text></node>
        </modify></patch>"""
        with pytest.raises(ValueError, match="non-existent node"):
            denoiser._apply_patch(sample_graph, patch)

    def test_invalid_remove_ref(self, denoiser, sample_graph):
        patch = """<patch><remove><node id="nonexistent"/></remove></patch>"""
        with pytest.raises(ValueError, match="non-existent node"):
            denoiser._apply_patch(sample_graph, patch)

    def test_invalid_edge_ref(self, denoiser, sample_graph):
        patch = """<patch><add>
            <edge id="bad_e" type="supports" from="n1" to="nonexistent"/>
        </add></patch>"""
        with pytest.raises(ValueError, match="non-existent"):
            denoiser._apply_patch(sample_graph, patch)


class TestApplyPatchEmpty:
    def test_empty_patch(self, denoiser, sample_graph):
        patch = """<patch/>"""
        # Empty patch (self-closing) has no children, which means _apply_patch 
        # should handle it. Let's test via the parsed path.
        result = denoiser._apply_patch(sample_graph, patch)
        assert len(result.nodes) == len(sample_graph.nodes)
        assert len(result.edges) == len(sample_graph.edges)


class TestApplyPatchMalformedXml:
    def test_malformed_xml(self, denoiser, sample_graph):
        patch = """<patch><add><node id="x"><broken"""
        with pytest.raises(Exception):
            denoiser._apply_patch(sample_graph, patch)


class TestApplyPatchFullGraphFallback:
    def test_full_graph_root(self, denoiser, sample_graph):
        """A <graph> root should be caught by _resolve_patch, not _apply_patch.
        But _apply_patch on <graph> XML would just produce empty result (no add/modify/remove)."""
        patch = """<graph><nodes><node id="x" type="claim"><text>Y</text></node></nodes></graph>"""
        # _apply_patch doesn't validate root tag — that's _resolve_patch's job.
        # It just sees no add/modify/remove sections and returns graph unchanged.
        result = denoiser._apply_patch(sample_graph, patch)
        assert len(result.nodes) == len(sample_graph.nodes)


class TestApplyPatchUnrecognisedModify:
    def test_unrecognised_modify_ops(self, denoiser, sample_graph):
        """Modify with no recognised sub-operations should be rejected."""
        patch = """<patch><modify>
            <node id="n1"><unknown_op>something</unknown_op></node>
        </modify></patch>"""
        with pytest.raises(ValueError, match="no recognised sub-operations"):
            denoiser._apply_patch(sample_graph, patch)
