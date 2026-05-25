"""Integration tests for patch-based denoising."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from consensus.config import SamplingConfig
from consensus.diffusion.graph_tasks import GraphDenoiser
from consensus.diffusion.protocols import IdentifiedGap, RetrievalResult
from consensus.domain.models import (
    ArgumentationGraph,
    GraphEdge,
    GraphNode,
    SourceReference,
    SCHEMA_VERSION,
)
from consensus.summarise.prompts import PromptRenderer


def _make_graph(nodes=None, edges=None):
    return ArgumentationGraph(
        schema_version=SCHEMA_VERSION,
        study_id="test", round_id="r1", question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test", prompt_version="v1", code_version="test",
        nodes=tuple(nodes or []), edges=tuple(edges or []),
    )


def _make_denoiser(llm_response_content: str, incremental: bool = True) -> GraphDenoiser:
    """Create a GraphDenoiser with mocked LLM that returns given content."""
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.content = llm_response_content
    mock_response.model = "test-model"
    mock_client.a_generate.return_value = mock_response

    # Use actual prompt renderer pointed at real templates
    import os
    prompts_dir = os.path.join(os.path.dirname(__file__), "..", "..", "prompts", "diffusion", "v1", "graph")
    renderer = PromptRenderer(os.path.join(prompts_dir, "extraction_single.mustache"))

    denoiser = GraphDenoiser(
        llm_client=mock_client,
        prompt_renderer=renderer,
        incremental_resolve=incremental,
    )
    return denoiser


@pytest.fixture
def verified_graph():
    nodes = [
        GraphNode(
            node_id="n1", node_type="claim", text="Claim one",
            sources=("expert_1",),
            evidence=(SourceReference(source_id="expert_1", quote="q1",
                                      verification_status="verified", match_score=1.0),),
        ),
        GraphNode(
            node_id="n2", node_type="claim", text="Claim two",
            sources=("expert_2",),
            evidence=(SourceReference(source_id="expert_2", quote="q2",
                                      verification_status="verified", match_score=0.95),),
        ),
    ]
    edges = [
        GraphEdge(edge_id="e1", edge_type="supports", from_node="n1", to_node="n2", sources=("expert_1",)),
    ]
    return _make_graph(nodes, edges)


@pytest.fixture
def gaps():
    return [IdentifiedGap(description="Missing evidence", query="find evidence")]


@pytest.fixture
def retrieved():
    return [RetrievalResult(source_id="expert_3", source_type="response", content="New content")]


class TestDenoiseStepPreservesVerification:
    @pytest.mark.asyncio
    async def test_patch_preserves_verification(self, verified_graph, gaps, retrieved):
        patch_xml = """<patch>
            <add>
                <node id="new_n1" type="claim">
                    <text>New claim from patch</text>
                    <sources><source>expert_3</source></sources>
                    <evidence><quote source="expert_3">New content</quote></evidence>
                </node>
            </add>
        </patch>"""
        denoiser = _make_denoiser(patch_xml)
        result = await denoiser.resolve(verified_graph, gaps, retrieved)

        # Existing verified nodes preserved
        n1 = [n for n in result.nodes if n.node_id == "n1"][0]
        assert n1.evidence[0].verification_status == "verified"
        n2 = [n for n in result.nodes if n.node_id == "n2"][0]
        assert n2.evidence[0].verification_status == "verified"
        # New node is unverified
        new_n = [n for n in result.nodes if n.node_id == "new_n1"][0]
        assert new_n.evidence[0].verification_status == "unverified"


class TestDenoiseStepFallbackOnBadPatch:
    @pytest.mark.asyncio
    async def test_fallback_on_malformed(self, verified_graph, gaps, retrieved, caplog):
        denoiser = _make_denoiser("<patch><add><node id='x'><broken")
        with caplog.at_level(logging.WARNING):
            result = await denoiser.resolve(verified_graph, gaps, retrieved)
        assert "PATCH FALLBACK" in caplog.text
        # Should still return a valid graph (from heuristic fallback)
        assert isinstance(result, ArgumentationGraph)


class TestFeatureFlagDisablesPatch:
    @pytest.mark.asyncio
    async def test_disabled_uses_full_regen(self, verified_graph, gaps, retrieved):
        """With incremental_resolve=False, full-regen path is used."""
        full_graph_xml = """<graph>
            <nodes>
                <node id="n1" type="claim">
                    <text>Claim one</text>
                    <sources><source>expert_1</source></sources>
                    <evidence><quote source="expert_1">q1</quote></evidence>
                </node>
            </nodes>
            <edges/>
        </graph>"""
        denoiser = _make_denoiser(full_graph_xml, incremental=False)
        result = await denoiser.resolve(verified_graph, gaps, retrieved)
        # Full regen creates new objects — verification status reset
        assert isinstance(result, ArgumentationGraph)
        n1 = [n for n in result.nodes if n.node_id == "n1"][0]
        # Full regen path creates fresh SourceReference with defaults
        assert n1.evidence[0].verification_status == "unverified"


class TestMultiStepDenoiseVerification:
    @pytest.mark.asyncio
    async def test_three_steps_preserve_verification(self, verified_graph, gaps, retrieved):
        """Verification status from step 0 survives through 3 denoise steps."""
        patches = [
            '<patch><add><node id="s1_n" type="claim"><text>Step 1</text><sources><source>e3</source></sources></node></add></patch>',
            '<patch><add><node id="s2_n" type="claim"><text>Step 2</text><sources><source>e4</source></sources></node></add></patch>',
            '<patch><modify><node id="n1"><add_evidence><quote source="e5">extra</quote></add_evidence></node></modify></patch>',
        ]
        
        graph = verified_graph
        for patch_xml in patches:
            denoiser = _make_denoiser(patch_xml)
            graph = await denoiser.resolve(graph, gaps, retrieved)
        
        # Original n1 verified evidence survives all 3 steps
        n1 = [n for n in graph.nodes if n.node_id == "n1"][0]
        assert n1.evidence[0].verification_status == "verified"
        assert n1.evidence[0].match_score == 1.0
        # n2 completely untouched
        n2 = [n for n in graph.nodes if n.node_id == "n2"][0]
        assert n2.evidence[0].verification_status == "verified"
        # Total nodes: 2 original + 2 added
        assert len(graph.nodes) == 4
