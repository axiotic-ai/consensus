"""Utilities for serializing and deserializing ArgumentationGraph, Synthesis, and narrative artefacts."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from consensus.domain.models import (
    ArgumentationGraph,
    Claim,
    GraphEdge,
    GraphNode,
    SourceReference,
    Synthesis,
)


def serialize_artefact(artefact: object) -> dict[str, Any]:
    """Serialize ArgumentationGraph, Synthesis, or narrative (str) to a dict."""
    if isinstance(artefact, str):
        return {"type": "narrative", "text": artefact}

    if isinstance(artefact, ArgumentationGraph):
        return {
            "type": "graph",
            "schema_version": artefact.schema_version,
            "study_id": artefact.study_id,
            "round_id": artefact.round_id,
            "question_id": artefact.question_id,
            "generated_at": artefact.generated_at.isoformat(),
            "model": artefact.model,
            "prompt_version": artefact.prompt_version,
            "code_version": artefact.code_version,
            "nodes": [
                {
                    "node_id": n.node_id,
                    "node_type": n.node_type,
                    "text": n.text,
                    "sources": list(n.sources),
                    "evidence": [
                        {
                            "source_id": e.source_id,
                            "quote": e.quote,
                            "confidence": e.confidence,
                        }
                        for e in n.evidence
                    ],
                }
                for n in artefact.nodes
            ],
            "edges": [
                {
                    "edge_id": e.edge_id,
                    "edge_type": e.edge_type,
                    "from_node": e.from_node,
                    "to_node": e.to_node,
                    "sources": list(e.sources),
                    "evidence": [
                        {
                            "source_id": ev.source_id,
                            "quote": ev.quote,
                            "confidence": ev.confidence,
                        }
                        for ev in e.evidence
                    ],
                }
                for e in artefact.edges
            ],
        }

    if isinstance(artefact, Synthesis):
        return {
            "type": "synthesis",
            "schema_version": artefact.schema_version,
            "study_id": artefact.study_id,
            "round_id": artefact.round_id,
            "question_id": artefact.question_id,
            "generated_at": artefact.generated_at.isoformat(),
            "model": artefact.model,
            "prompt_version": artefact.prompt_version,
            "code_version": artefact.code_version,
            "claims": [
                {
                    "claim_id": c.claim_id,
                    "text": c.text,
                    "sources": [
                        {
                            "source_id": s.source_id,
                            "quote": s.quote,
                            "confidence": s.confidence,
                        }
                        for s in c.sources
                    ],
                    "agreement_level": c.agreement_level,
                    "counterarguments": list(c.counterarguments),
                }
                for c in artefact.claims
            ],
            "areas_of_agreement": list(artefact.areas_of_agreement),
            "areas_of_disagreement": list(artefact.areas_of_disagreement),
            "uncertainties": list(artefact.uncertainties),
            "narrative": artefact.narrative,
        }

    raise TypeError(f"Unsupported artefact type: {type(artefact)}")


def deserialize_artefact(data: dict[str, Any], expected_type: str) -> object:
    """Deserialize ArgumentationGraph, Synthesis, or narrative (str) from a dict."""
    if expected_type == "narrative":
        return str(data.get("text", ""))

    if expected_type == "graph":
        return ArgumentationGraph(
            schema_version=data["schema_version"],
            study_id=data["study_id"],
            round_id=data["round_id"],
            question_id=data["question_id"],
            generated_at=datetime.fromisoformat(data["generated_at"]),
            model=data["model"],
            prompt_version=data["prompt_version"],
            code_version=data["code_version"],
            nodes=tuple(
                GraphNode(
                    node_id=n["node_id"],
                    node_type=n["node_type"],
                    text=n["text"],
                    sources=tuple(n["sources"]),
                    evidence=tuple(
                        SourceReference(
                            source_id=e["source_id"],
                            quote=e["quote"],
                            confidence=e.get("confidence"),
                        )
                        for e in n["evidence"]
                    ),
                )
                for n in data["nodes"]
            ),
            edges=tuple(
                GraphEdge(
                    edge_id=e["edge_id"],
                    edge_type=e["edge_type"],
                    from_node=e["from_node"],
                    to_node=e["to_node"],
                    sources=tuple(e["sources"]),
                    evidence=tuple(
                        SourceReference(
                            source_id=ev["source_id"],
                            quote=ev["quote"],
                            confidence=ev.get("confidence"),
                        )
                        for ev in e["evidence"]
                    ),
                )
                for e in data["edges"]
            ),
        )

    if expected_type == "synthesis":
        return Synthesis(
            schema_version=data["schema_version"],
            study_id=data["study_id"],
            round_id=data["round_id"],
            question_id=data["question_id"],
            generated_at=datetime.fromisoformat(data["generated_at"]),
            model=data["model"],
            prompt_version=data["prompt_version"],
            code_version=data["code_version"],
            claims=tuple(
                Claim(
                    claim_id=c["claim_id"],
                    text=c["text"],
                    sources=tuple(
                        SourceReference(
                            source_id=s["source_id"],
                            quote=s["quote"],
                            confidence=s.get("confidence"),
                        )
                        for s in c["sources"]
                    ),
                    agreement_level=c["agreement_level"],
                    counterarguments=tuple(c["counterarguments"]),
                )
                for c in data["claims"]
            ),
            areas_of_agreement=tuple(data["areas_of_agreement"]),
            areas_of_disagreement=tuple(data["areas_of_disagreement"]),
            uncertainties=tuple(data.get("uncertainties", [])),
            narrative=data.get("narrative", ""),
        )

    raise ValueError(f"Unknown expected_type: {expected_type}")


def serialize_stage_state(state: "TTDStageState[object]") -> dict[str, Any]:
    """Serialize a stage state to a dict."""
    return state.to_dict()


def deserialize_stage_state(data: dict[str, Any]) -> "TTDStageState[object]":
    """Deserialize a stage state from a dict."""
    from consensus.diffusion.state import TTDStageState
    return TTDStageState.from_dict(data)
