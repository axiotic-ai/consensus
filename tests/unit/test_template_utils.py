"""Tests for template utility functions."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from consensus.domain.models import (
    ArgumentationGraph,
    Claim,
    ExpertResponse,
    GraphEdge,
    GraphNode,
    SourceReference,
    Synthesis,
)
from consensus.summarise.template_utils import (
    format_claim,
    format_expert_response,
    format_expert_responses,
    format_graph_edge,
    format_graph_for_template,
    format_graph_node,
    format_source_reference,
    format_synthesis_for_template,
)


class TestFormatSourceReference:
    """Tests for format_source_reference."""

    def test_format_basic_reference(self) -> None:
        """Format a basic source reference without confidence."""
        ref = SourceReference(source_id="r1", quote="Test quote")
        result = format_source_reference(ref)

        assert result["source_id"] == "r1"
        assert result["quote"] == "Test quote"
        assert "confidence" not in result

    def test_format_reference_with_confidence(self) -> None:
        """Format a source reference with confidence level."""
        ref = SourceReference(source_id="r1", quote="Test quote", confidence="high")
        result = format_source_reference(ref)

        assert result["confidence"] == "high"


class TestFormatExpertResponse:
    """Tests for format_expert_response."""

    def test_format_basic_response(self) -> None:
        """Format a basic expert response."""
        response = ExpertResponse(
            response_id="r1",
            claims=("Claim 1", "Claim 2"),
            evidence=("Evidence 1",),
            uncertainties=("Uncertainty 1",),
            suggestions=("Suggestion 1",),
        )
        result = format_expert_response(response)

        assert result["id"] == "r1"
        assert result["claims"] == ["Claim 1", "Claim 2"]
        assert result["evidence"] == ["Evidence 1"]
        assert result["uncertainties"] == ["Uncertainty 1"]
        assert result["suggestions"] == ["Suggestion 1"]

    def test_format_empty_fields(self) -> None:
        """Format a response with empty optional fields."""
        response = ExpertResponse(
            response_id="r1",
            claims=("Claim 1",),
            evidence=(),
            uncertainties=(),
            suggestions=(),
        )
        result = format_expert_response(response)

        assert result["evidence"] == []
        assert result["uncertainties"] == []
        assert result["suggestions"] == []


class TestFormatExpertResponses:
    """Tests for format_expert_responses."""

    def test_format_multiple_responses(self) -> None:
        """Format a list of expert responses."""
        responses = [
            ExpertResponse(
                response_id="r1",
                claims=("Claim 1",),
                evidence=(),
            ),
            ExpertResponse(
                response_id="r2",
                claims=("Claim 2",),
                evidence=(),
            ),
        ]
        result = format_expert_responses(responses)

        assert len(result) == 2
        assert result[0]["id"] == "r1"
        assert result[1]["id"] == "r2"

    def test_format_empty_list(self) -> None:
        """Format an empty list of responses."""
        result = format_expert_responses([])
        assert result == []


class TestFormatClaim:
    """Tests for format_claim."""

    def test_format_claim_with_all_fields(self) -> None:
        """Format a claim with all fields populated."""
        claim = Claim(
            claim_id="c1",
            text="This is a claim",
            sources=(
                SourceReference(source_id="r1", quote="Supporting quote"),
            ),
            agreement_level="consensus",
            counterarguments=("Counter 1", "Counter 2"),
        )
        result = format_claim(claim)

        assert result["claim_id"] == "c1"
        assert result["text"] == "This is a claim"
        assert len(result["sources"]) == 1
        assert result["sources"][0]["source_id"] == "r1"
        assert result["agreement_level"] == "consensus"
        assert result["counterarguments"] == ["Counter 1", "Counter 2"]


class TestFormatGraphNode:
    """Tests for format_graph_node."""

    def test_format_claim_node(self) -> None:
        """Format a claim-type graph node."""
        node = GraphNode(
            node_id="n1",
            node_type="claim",
            text="Test claim",
            sources=("r1", "r2"),
            evidence=(
                SourceReference(source_id="r1", quote="Evidence quote"),
            ),
        )
        result = format_graph_node(node)

        assert result["node_id"] == "n1"
        assert result["node_type"] == "claim"
        assert result["text"] == "Test claim"
        assert result["sources"] == ["r1", "r2"]
        assert len(result["evidence"]) == 1

    def test_format_evidence_node(self) -> None:
        """Format an evidence-type graph node."""
        node = GraphNode(
            node_id="n2",
            node_type="evidence_quote",
            text="Evidence text",
            sources=("r1",),
        )
        result = format_graph_node(node)

        assert result["node_type"] == "evidence_quote"
        assert result["evidence"] == []


class TestFormatGraphEdge:
    """Tests for format_graph_edge."""

    def test_format_support_edge(self) -> None:
        """Format a support-type graph edge."""
        edge = GraphEdge(
            edge_id="e1",
            edge_type="supports",
            from_node="n1",
            to_node="n2",
            sources=("r1",),
        )
        result = format_graph_edge(edge)

        assert result["edge_id"] == "e1"
        assert result["edge_type"] == "supports"
        assert result["from_node"] == "n1"
        assert result["to_node"] == "n2"
        assert result["sources"] == ["r1"]


class TestFormatGraphForTemplate:
    """Tests for format_graph_for_template."""

    def test_format_full_graph(self) -> None:
        """Format a complete argumentation graph."""
        now = datetime.now(timezone.utc)
        graph = ArgumentationGraph(
            schema_version="1.0",
            study_id="study1",
            round_id="round1",
            question_id="q1",
            generated_at=now,
            model="test-model",
            prompt_version="v1",
            code_version="abc123",
            nodes=(
                GraphNode(
                    node_id="n1",
                    node_type="claim",
                    text="Test claim",
                    sources=("r1",),
                ),
            ),
            edges=(
                GraphEdge(
                    edge_id="e1",
                    edge_type="supports",
                    from_node="n1",
                    to_node="n2",
                    sources=("r1",),
                ),
            ),
        )
        result = format_graph_for_template(graph)

        assert result["schema_version"] == "1.0"
        assert result["study_id"] == "study1"
        assert result["generated_at"] == now.isoformat()
        assert len(result["nodes"]) == 1
        assert len(result["edges"]) == 1
        assert result["nodes"][0]["node_id"] == "n1"
        assert result["edges"][0]["edge_id"] == "e1"


class TestFormatSynthesisForTemplate:
    """Tests for format_synthesis_for_template."""

    def test_format_full_synthesis(self) -> None:
        """Format a complete synthesis."""
        now = datetime.now(timezone.utc)
        synthesis = Synthesis(
            schema_version="1.0",
            study_id="study1",
            round_id="round1",
            question_id="q1",
            generated_at=now,
            model="test-model",
            prompt_version="v1",
            code_version="abc123",
            claims=(
                Claim(
                    claim_id="c1",
                    text="Test claim",
                    sources=(SourceReference(source_id="r1", quote="quote"),),
                    agreement_level="consensus",
                ),
            ),
            areas_of_agreement=("Agreement 1",),
            areas_of_disagreement=("Disagreement 1",),
            uncertainties=("Uncertainty 1",),
        )
        result = format_synthesis_for_template(synthesis)

        assert result["schema_version"] == "1.0"
        assert result["study_id"] == "study1"
        assert result["generated_at"] == now.isoformat()
        assert len(result["claims"]) == 1
        assert result["claims"][0]["claim_id"] == "c1"
        assert result["areas_of_agreement"] == ["Agreement 1"]
        assert result["areas_of_disagreement"] == ["Disagreement 1"]
        assert result["uncertainties"] == ["Uncertainty 1"]


