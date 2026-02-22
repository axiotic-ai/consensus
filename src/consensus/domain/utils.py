"""Shared domain utilities."""

from __future__ import annotations

from consensus.domain.models import ExpertResponse


def get_response_text(response: ExpertResponse) -> str:
    """Extract full text from a response (handles ProseResponse duck-typing)."""
    if hasattr(response, "response"):  # ProseResponse
        return response.response  # type: ignore[attr-defined]
    parts = list(response.claims) + list(response.evidence)
    if response.uncertainties:
        parts.extend(response.uncertainties)
    return "\n".join(parts)
