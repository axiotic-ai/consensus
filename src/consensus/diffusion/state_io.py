"""Utilities for serializing and deserializing ArgumentationGraph, Synthesis, and narrative artefacts."""

from __future__ import annotations

import dataclasses
from datetime import datetime
from typing import Any

from consensus.domain.errors import ValidationError
from consensus.domain.models import (
    MinorityReport,
    NarrativeStatement,
    ArgumentationGraph,
    Claim,
    GraphEdge,
    GraphNode,
    SourceReference,
    Synthesis,
)


def _asdict_factory(obj: list[tuple[str, Any]]) -> dict[str, Any]:
    """Custom dict factory for dataclasses.asdict that handles datetime and tuple."""
    result = {}
    for k, v in obj:
        if isinstance(v, datetime):
            result[k] = v.isoformat()
        else:
            result[k] = v
    return result


def _convert_tuples(obj: Any) -> Any:
    """Recursively convert tuples to lists for YAML compatibility."""
    if isinstance(obj, (tuple, list)):
        return [_convert_tuples(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _convert_tuples(v) for k, v in obj.items()}
    return obj


# Keys omitted from serialised output when unset (silence over absence).
_OPTIONAL_EMPTY_KEYS = ("external_references", "confidence", "matched_text")


def _strip_empty_optional_fields(obj: Any) -> Any:
    """Remove optional keys when empty (silence over absence)."""
    if isinstance(obj, dict):
        return {
            k: _strip_empty_optional_fields(v)
            for k, v in obj.items()
            if not (k in _OPTIONAL_EMPTY_KEYS and (v is None or v == [] or v == ()))
        }
    if isinstance(obj, list):
        return [_strip_empty_optional_fields(item) for item in obj]
    return obj


def inject_evidence_density(claim_dict: dict[str, Any]) -> dict[str, Any]:
    """Add evidence_density to a serialised claim dict.

    Computes per-expert passage count and word count from existing sources.
    Pure presentation-layer annotation — does not modify the domain model.
    Returns the claim_dict (mutated in place) for chaining convenience.
    """
    density: dict[str, dict[str, int]] = {}
    for src in claim_dict.get("sources", []):
        sid = src.get("source_id", "")
        if sid in ("system", "system_resolution"):
            continue
        entry = density.setdefault(sid, {"passage_count": 0, "word_count": 0})
        entry["passage_count"] += 1
        quote = src.get("quote", "")
        entry["word_count"] += len(quote.split())
    if density:
        claim_dict["evidence_density"] = density
    return claim_dict


def inject_evidence_types(graph_dict: dict[str, Any]) -> dict[str, Any]:
    """Annotate serialised evidence_quote nodes with their extracted type.

    Presentation-layer only. Skips nodes without type annotation
    (silence over absence).
    """
    # Build lookup from node_annotations
    type_map: dict[str, str] = {}
    for ann in graph_dict.get("node_annotations", []):
        if len(ann) == 3 and ann[1] == "evidence_type":
            type_map[ann[0]] = ann[2]
    if type_map:
        for node in graph_dict.get("nodes", []):
            node_id = node.get("node_id")
            if node_id and node_id in type_map:
                node["evidence_type"] = type_map[node_id]
    # Also inject edge strengths
    strength_map: dict[str, str] = {}
    for ann in graph_dict.get("node_annotations", []):
        if len(ann) == 3 and ann[1] == "edge_strength":
            strength_map[ann[0]] = ann[2]
    if strength_map:
        for edge in graph_dict.get("edges", []):
            edge_id = edge.get("edge_id")
            if edge_id and edge_id in strength_map:
                edge["strength"] = strength_map[edge_id]
    return graph_dict


def inject_evidence_types_to_synthesis(synth_dict: dict[str, Any]) -> dict[str, Any]:
    """Annotate serialised claims with evidence type summaries from claim_annotations.

    Presentation-layer only. Adds an evidence_types dict to each claim
    summarising evidence type counts (e.g. {"research_finding": 2, "case_study": 1}).
    """
    annotations = synth_dict.get("claim_annotations", [])
    if not annotations:
        return synth_dict
    # Build per-claim evidence type counts
    type_counts: dict[str, dict[str, int]] = {}
    for ann in annotations:
        if len(ann) == 3 and ann[1] == "evidence_type":
            claim_id, _, ev_type = ann
            counts = type_counts.setdefault(claim_id, {})
            counts[ev_type] = counts.get(ev_type, 0) + 1
    if type_counts:
        for claim in synth_dict.get("claims", []):
            claim_id = claim.get("claim_id")
            if claim_id and claim_id in type_counts:
                claim["evidence_types"] = type_counts[claim_id]
    return synth_dict


def serialize_artefact(artefact: object) -> dict[str, Any]:
    """Serialize ArgumentationGraph, Synthesis, or narrative (str) to a dict."""
    if isinstance(artefact, str):
        return {"type": "narrative", "text": artefact}

    if isinstance(artefact, ArgumentationGraph):
        d = _convert_tuples(dataclasses.asdict(artefact, dict_factory=_asdict_factory))
        d = _strip_empty_optional_fields(d)
        inject_evidence_types(d)
        d["type"] = "graph"
        return d

    if isinstance(artefact, Synthesis):
        d = _convert_tuples(dataclasses.asdict(artefact, dict_factory=_asdict_factory))
        d = _strip_empty_optional_fields(d)
        d["type"] = "synthesis"
        for claim in d.get("claims", []):
            inject_evidence_density(claim)
        inject_evidence_types_to_synthesis(d)
        return d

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
                        _deserialize_source_reference(e)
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
                        _deserialize_source_reference(ev)
                        for ev in e["evidence"]
                    ),
                )
                for e in data["edges"]
            ),
            node_annotations=tuple(
                tuple(ann) for ann in data.get("node_annotations", [])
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
                        _deserialize_source_reference(s)
                        for s in c["sources"]
                    ),
                    agreement_level=c["agreement_level"],
                    counterarguments=tuple(c["counterarguments"]),
                    corroboration_count=c.get("corroboration_count"),
                    panel_size=c.get("panel_size"),
                )
                for c in data["claims"]
            ),
            areas_of_agreement=tuple(data["areas_of_agreement"]),
            areas_of_disagreement=tuple(data["areas_of_disagreement"]),
            uncertainties=tuple(data.get("uncertainties", [])),
            minority_reports=tuple(
                MinorityReport(
                    expert_ids=tuple(mr.get("expert_ids", ())),
                    position=mr.get("position", ""),
                    reasoning=mr.get("reasoning", ""),
                )
                for mr in data.get("minority_reports", [])
            ),
            narrative=data.get("narrative", ""),
            narrative_statements=tuple(
                NarrativeStatement(
                    text=ns["text"],
                    claim_refs=tuple(ns.get("claim_refs", [])),
                    expert_refs=tuple(ns.get("expert_refs", [])),
                    sanitised=ns.get("sanitised", False),
                )
                for ns in data.get("narrative_statements", [])
            ),
            claim_annotations=tuple(
                tuple(ann) for ann in data.get("claim_annotations", [])
            ),
        )

    raise ValidationError(f"Unknown expected_type: {expected_type}", field="expected_type")


def _deserialize_source_reference(data: dict[str, Any]) -> SourceReference:
    """Deserialize a SourceReference with backward-compatible defaults."""
    # Backward compat: map legacy "near_match" status to "paraphrased"
    raw_status = data.get("verification_status", "unverified")
    status = "paraphrased" if raw_status == "near_match" else raw_status
    return SourceReference(
        source_id=data["source_id"],
        quote=data["quote"],
        confidence=data.get("confidence"),
        verification_status=status,
        match_score=data.get("match_score", -1.0),
        matched_text=data.get("matched_text"),
        external_references=tuple(data.get("external_references", ())),
    )


def serialize_stage_state(state: "TTDStageState[object]") -> dict[str, Any]:
    """Serialize a stage state to a dict."""
    return state.to_dict()


def deserialize_stage_state(data: dict[str, Any]) -> "TTDStageState[object]":
    """Deserialize a stage state from a dict."""
    from consensus.diffusion.state import TTDStageState
    return TTDStageState.from_dict(data)
