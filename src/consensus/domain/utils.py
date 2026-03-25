"""Shared domain utilities."""

from __future__ import annotations

from typing import Sequence

from consensus.domain.models import ExpertResponse, ProseResponse, SourceReference


def get_response_text(response: ExpertResponse | ProseResponse) -> str:
    """Extract full text from a response (handles both ProseResponse and ExpertResponse)."""
    if hasattr(response, "response"):  # ProseResponse or compatible duck type
        return response.response  # type: ignore[union-attr]
    parts = list(response.claims) + list(response.evidence)
    if response.uncertainties:
        parts.extend(response.uncertainties)
    return "\n".join(parts)


def deduplicate_sources(
    sources: Sequence[SourceReference],
    normalise_id: bool = True,
) -> tuple[SourceReference, ...]:
    """Deduplicate SourceReferences by (expert_id, normalised_quote).

    Args:
        sources: SourceReference objects to deduplicate
        normalise_id: If True, strip graph-node compound suffixes
                      (e.g. expert_01_c003 -> expert_01)

    Returns:
        Deduplicated tuple preserving first-seen order.
    """
    seen: set[tuple[str, str]] = set()
    result: list[SourceReference] = []
    for s in sources:
        base_id = s.source_id.split("_c")[0] if normalise_id and "_c" in s.source_id else s.source_id
        norm_quote = (s.quote or "").strip().lower()[:200]
        key = (base_id, norm_quote)
        if key not in seen:
            seen.add(key)
            result.append(s)
    return tuple(result)
