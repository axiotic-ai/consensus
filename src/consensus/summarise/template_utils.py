"""Utilities for preparing template context from domain models.

These helper functions convert frozen dataclasses to mutable dicts
suitable for Mustache template rendering. This keeps formatting logic
separate from the PromptRenderer class (separation of concerns).

Example usage:
    >>> from consensus.summarise.template_utils import (
    ...     format_expert_response,
    ...     format_graph_for_template,
    ... )
    >>> context = {
    ...     "question": "What is the impact?",
    ...     "responses": [format_expert_response(r) for r in responses],
    ... }
    >>> prompt = renderer.render(**context)
"""

from __future__ import annotations

from typing import Any

from consensus.domain.models import (
    ArgumentationGraph,
    Claim,
    ExpertResponse,
    GraphEdge,
    GraphNode,
    SourceReference,
    Synthesis,
)

__all__ = [
    "format_expert_response",
    "format_expert_responses",
    "format_graph_for_template",
    "format_synthesis_for_template",
    "format_source_reference",
    "format_claim",
    "format_graph_node",
    "format_graph_edge",
]


def format_source_reference(ref: SourceReference) -> dict[str, Any]:
    """Format a SourceReference for template context.

    Args:
        ref: The source reference to format.

    Returns:
        Dict with source_id, quote, and optional confidence.
    """
    result: dict[str, Any] = {
        "source_id": ref.source_id,
        "quote": ref.quote,
    }
    if ref.confidence:
        result["confidence"] = ref.confidence
    return result


def format_expert_response(response: ExpertResponse | Any) -> dict[str, Any]:
    """Format an ExpertResponse (or ProseResponse) for template context.

    Args:
        response: The expert response to format.

    Returns:
        Dict suitable for Mustache template rendering.
    """
    # Handle ProseResponse (duck typing)
    if hasattr(response, "response") and hasattr(response, "expert_id"):
        return {
            "expert_id": response.expert_id,
            "response": response.response,
            # Add these to satisfy structured templates if needed (empty defaults)
            "id": response.expert_id,
            "response_id": response.expert_id,  # Some templates use response_id
            "claims": [],
            "evidence": [],
            "uncertainties": [],
            "suggestions": [],
        }

    # Handle structured ExpertResponse
    return {
        "id": response.response_id,
        "response_id": response.response_id,
        "claims": list(response.claims),
        "evidence": list(response.evidence),
        "uncertainties": list(response.uncertainties),
        "suggestions": list(response.suggestions),
    }


def format_expert_responses(
    responses: list[ExpertResponse] | tuple[ExpertResponse, ...] | list[Any],
) -> list[dict[str, Any]]:
    """Format multiple expert responses for template context.

    Convenience function for formatting a list of responses.

    Args:
        responses: List or tuple of expert responses.

    Returns:
        List of formatted response dicts.
    """
    return [format_expert_response(r) for r in responses]


def format_claim(claim: Claim) -> dict[str, Any]:
    """Format a Claim for template context.

    Args:
        claim: The claim to format.

    Returns:
        Dict with claim_id, text, sources, agreement_level, counterarguments.
    """
    return {
        "claim_id": claim.claim_id,
        "text": claim.text,
        "sources": [format_source_reference(s) for s in claim.sources],
        "agreement_level": claim.agreement_level,
        "counterarguments": list(claim.counterarguments),
    }


def format_graph_node(node: GraphNode) -> dict[str, Any]:
    """Format a GraphNode for template context.

    Args:
        node: The graph node to format.

    Returns:
        Dict with node_id, node_type, text, sources, evidence.
    """
    return {
        "node_id": node.node_id,
        "node_type": node.node_type,
        "text": node.text,
        "sources": list(node.sources),
        "evidence": [format_source_reference(e) for e in node.evidence],
    }


def format_graph_edge(edge: GraphEdge) -> dict[str, Any]:
    """Format a GraphEdge for template context.

    Args:
        edge: The graph edge to format.

    Returns:
        Dict with edge_id, edge_type, from_node, to_node, sources, evidence.
    """
    return {
        "edge_id": edge.edge_id,
        "edge_type": edge.edge_type,
        "from_node": edge.from_node,
        "to_node": edge.to_node,
        "sources": list(edge.sources),
        "evidence": [format_source_reference(e) for e in edge.evidence],
    }


def format_graph_for_template(graph: ArgumentationGraph) -> dict[str, Any]:
    """Format an ArgumentationGraph for template context.

    Converts the frozen dataclass to a mutable dict structure
    suitable for Mustache template rendering.

    Args:
        graph: The argumentation graph to format.

    Returns:
        Dict with nodes and edges as lists of dicts, plus metadata.

    Example:
        >>> ctx = format_graph_for_template(graph)
        >>> prompt = renderer.render(draft=ctx)
    """
    return {
        "schema_version": graph.schema_version,
        "study_id": graph.study_id,
        "round_id": graph.round_id,
        "question_id": graph.question_id,
        "generated_at": graph.generated_at.isoformat(),
        "model": graph.model,
        "prompt_version": graph.prompt_version,
        "code_version": graph.code_version,
        "nodes": [format_graph_node(n) for n in graph.nodes],
        "edges": [format_graph_edge(e) for e in graph.edges],
    }


def format_synthesis_for_template(synthesis: Synthesis) -> dict[str, Any]:
    """Format a Synthesis for template context.

    Converts the frozen dataclass to a mutable dict structure
    suitable for Mustache template rendering.

    Args:
        synthesis: The synthesis to format.

    Returns:
        Dict with claims, areas_of_agreement, areas_of_disagreement,
        uncertainties as lists, plus metadata.

    Example:
        >>> ctx = format_synthesis_for_template(synthesis)
        >>> prompt = renderer.render(draft=ctx)
    """
    return {
        "schema_version": synthesis.schema_version,
        "study_id": synthesis.study_id,
        "round_id": synthesis.round_id,
        "question_id": synthesis.question_id,
        "generated_at": synthesis.generated_at.isoformat(),
        "model": synthesis.model,
        "prompt_version": synthesis.prompt_version,
        "code_version": synthesis.code_version,
        "claims": [format_claim(c) for c in synthesis.claims],
        "claims_with_ids": [
            {
                **format_claim(c),
                "labelled_text": f"[{c.claim_id}] {c.text}",
            }
            for c in synthesis.claims
        ],
        "areas_of_agreement": list(synthesis.areas_of_agreement),
        "areas_of_disagreement": list(synthesis.areas_of_disagreement),
        "uncertainties": list(synthesis.uncertainties),
    }

