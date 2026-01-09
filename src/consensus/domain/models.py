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
from typing import Literal, Optional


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

