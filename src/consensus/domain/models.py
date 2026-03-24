"""Core domain models for Delphi synthesis.

These models are designed to:
- Preserve useful disagreement (not averaged away)
- Separate claims from evidence and uncertainty
- Support iterative, versionable synthesis
- Enforce explicit traceability (claim -> source_id -> evidence quote)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional, Protocol, runtime_checkable


@runtime_checkable
class ProseResponse(Protocol):
    """Protocol for prose-style expert responses (duck-typed).

    Used by the expert generator to produce free-form text responses,
    as opposed to the structured ExpertResponse dataclass.
    """

    expert_id: str
    response: str


# Current schema version for output artefacts
SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class SourceReference:
    """A reference to source evidence supporting a claim.

    Attributes:
        source_id: Identifier of the expert response (anonymised).
        quote: Direct quote or paraphrase from the source.
        confidence: Optional confidence level expressed by the source.
    """

    source_id: str
    quote: str
    confidence: Optional[Literal["low", "medium", "high"]] = None
    verification_status: str = "unverified"  # verified | paraphrased | failed | absent | unverified
    match_score: float = -1.0
    matched_text: Optional[str] = None
    external_references: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class MinorityReport:
    """A minority report preserving a dissenting expert's distinctive position.

    Attributes:
        expert_ids: Identifiers of the expert(s) holding this position.
        position: The distinctive position or claim.
        reasoning: Why this position wasn't adopted by the majority.
    """

    expert_ids: tuple[str, ...] = field(default_factory=tuple)
    position: str = ""
    reasoning: str = ""


@dataclass(frozen=True)
class Claim:
    """A synthesised claim with explicit traceability.

    Claims must always be traceable to their sources. The synthesis
    layer does not generate novel claims.

    Attributes:
        claim_id: Stable identifier for diffing across rounds.
        text: The claim statement.
        sources: References to supporting evidence.
        agreement_level: Level of expert agreement on this claim.
        counterarguments: Explicit dissenting views (first-class artefact).
    """

    claim_id: str
    text: str
    sources: tuple[SourceReference, ...]
    agreement_level: Literal["consensus", "majority", "divided", "minority"]
    counterarguments: tuple[str, ...] = field(default_factory=tuple)
    corroboration_count: int | None = None
    panel_size: int | None = None


@dataclass(frozen=True)
class ExpertResponse:
    """A structured response from an expert contributor.

    Attributes:
        response_id: Anonymised identifier.
        claims: Claims made by the expert.
        evidence: Supporting evidence provided.
        uncertainties: Explicit uncertainties flagged.
        suggestions: Suggestions for other experts to consider.
    """

    response_id: str
    claims: tuple[str, ...]
    evidence: tuple[str, ...]
    uncertainties: tuple[str, ...] = field(default_factory=tuple)
    suggestions: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class NarrativeStatement:
    """A single statement in the narrative with provenance back-links.

    Attributes:
        text: The statement text (may include inline citation markers).
        claim_refs: Claim IDs referenced by this statement (e.g. ('C1', 'C3')).
        expert_refs: Expert/source IDs derived from the claim→source chain.
    """

    text: str
    claim_refs: tuple[str, ...] = field(default_factory=tuple)
    expert_refs: tuple[str, ...] = field(default_factory=tuple)
    sanitised: bool = False


@dataclass(frozen=True)
class ProvenanceSummary:
    """Summary statistics for narrative provenance coverage.

    Attributes:
        total_statements: Total narrative statements parsed.
        cited_count: Statements with at least one valid claim reference.
        uncited_count: Statements with no claim references.
        citation_rate: Fraction of statements that are cited.
        invalid_citations: Citation IDs that don't map to real claims.
    """

    total_statements: int = 0
    cited_count: int = 0
    uncited_count: int = 0
    invalid_citations: tuple[str, ...] = field(default_factory=tuple)

    @property
    def citation_rate(self) -> float:
        if self.total_statements == 0:
            return 0.0
        return self.cited_count / self.total_statements


@dataclass(frozen=True)
class Synthesis:
    """A complete synthesis artefact with provenance.

    Treated as an immutable artefact. Written to versioned paths
    and supports diffing between versions.

    Attributes:
        schema_version: Version of this schema.
        study_id: Identifier for the study/consultation.
        round_id: Delphi round number.
        question_id: Identifier for the question being synthesised.
        generated_at: ISO-8601 timestamp.
        model: LLM model identifier used for synthesis.
        prompt_version: Version of the prompt template used.
        code_version: Git commit hash of the code.
        claims: Synthesised claims with traceability.
        areas_of_agreement: Summary of consensus areas.
        areas_of_disagreement: Summary of disagreements (preserved).
        uncertainties: Explicit uncertainties surfaced.
    """

    schema_version: str
    study_id: str
    round_id: str
    question_id: str
    generated_at: datetime
    model: str
    prompt_version: str
    code_version: str
    claims: tuple[Claim, ...]
    areas_of_agreement: tuple[str, ...]
    areas_of_disagreement: tuple[str, ...]
    uncertainties: tuple[str, ...] = field(default_factory=tuple)
    minority_reports: tuple[MinorityReport, ...] = field(default_factory=tuple)
    narrative: str = ""
    narrative_statements: tuple[NarrativeStatement, ...] = field(default_factory=tuple)
    claim_annotations: tuple[tuple[str, str, str], ...] = field(default_factory=tuple)  # (claim_id, key, value)



@dataclass(frozen=True)
class GraphNode:
    """A node in the argumentation graph.

    Nodes represent atomic units extracted from expert responses:
    claims, evidence quotes, or counterclaims.

    Attributes:
        node_id: Stable identifier for the node.
        node_type: Type of node (claim, evidence_quote, counterclaim).
        text: The text content of the node.
        sources: Source response IDs this node was extracted from.
        evidence: Supporting evidence quotes with provenance.
    """

    node_id: str
    node_type: Literal["claim", "evidence_quote", "counterclaim"]
    text: str
    sources: tuple[str, ...]
    evidence: tuple[SourceReference, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class GraphEdge:
    """An edge in the argumentation graph.

    Edges represent relations between nodes: support, attack,
    refinement, or dependency relationships.

    Attributes:
        edge_id: Stable identifier for the edge.
        edge_type: Type of relation.
        from_node: Source node ID.
        to_node: Target node ID.
        sources: Source response IDs justifying this edge.
        evidence: Evidence quotes justifying the relation.
    """

    edge_id: str
    edge_type: Literal["supports", "attacks", "refines", "about", "depends_on"]
    from_node: str
    to_node: str
    sources: tuple[str, ...]
    evidence: tuple[SourceReference, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ArgumentationGraph:
    """Provenance-preserving argumentation graph.

    Represents the extracted structure of expert responses as a graph
    of claims, evidence, and their relationships. Used as a retrieval
    source during synthesis and for traceability validation.

    See Protocol Section 5.2 for design rationale.

    Attributes:
        schema_version: Version of this schema.
        study_id: Identifier for the study/consultation.
        round_id: Delphi round identifier.
        question_id: Identifier for the question.
        generated_at: ISO-8601 timestamp.
        model: LLM model identifier used for extraction.
        prompt_version: Version of the prompt template used.
        code_version: Git commit hash of the code.
        nodes: Graph nodes (claims, evidence, counterclaims).
        edges: Graph edges (support, attack, refinement relations).
    """

    schema_version: str
    study_id: str
    round_id: str
    question_id: str
    generated_at: datetime
    model: str
    prompt_version: str
    code_version: str
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    node_annotations: tuple[tuple[str, str, str], ...] = field(default_factory=tuple)  # (node_id, key, value)


@dataclass(frozen=True)
class VerificationSummary:
    """Summary of quote verification across a graph or pipeline run.

    Attributes:
        total_quotes: Total number of quotes checked.
        verified_count: Exact substring matches.
        near_match_count: Legacy alias for paraphrased (≤40% edit distance).
        failed_count: Beyond 40% edit distance.
        verification_rate: Fraction verified or paraphrased.
    """

    total_quotes: int = 0
    verified_count: int = 0
    near_match_count: int = 0
    failed_count: int = 0
    absent_count: int = 0

    @property
    def verification_rate(self) -> float:
        """Fraction of quotes that are verified or paraphrased (absent excluded)."""
        effective = self.total_quotes - self.absent_count
        if effective == 0:
            return 0.0
        return (self.verified_count + self.near_match_count) / effective


@dataclass(frozen=True)
class PipelineResult:
    """Result from a full pipeline run.

    Contains both the argumentation graph and final synthesis,
    supporting audit and traceability requirements.

    Attributes:
        graph: The extracted argumentation graph.
        synthesis: The final synthesis artefact.
        graph_path: Path where graph was saved (if emitted).
        synthesis_path: Path where synthesis was saved (if emitted).
    """

    graph: ArgumentationGraph
    synthesis: Synthesis
    graph_path: Path | None = None
    synthesis_path: Path | None = None
    verification_summary: Optional[VerificationSummary] = None
    provenance_summary: Optional[ProvenanceSummary] = None
    cost_summary: Optional[dict] = None
    deliberation: Any = None
