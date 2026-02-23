"""Shared domain utilities."""

from __future__ import annotations

from consensus.domain.models import ExpertResponse, ProseResponse


def get_response_text(response: ExpertResponse | ProseResponse) -> str:
    """Extract full text from a response (handles both ProseResponse and ExpertResponse)."""
    if hasattr(response, "response"):  # ProseResponse or compatible duck type
        return response.response  # type: ignore[union-attr]
    parts = list(response.claims) + list(response.evidence)
    if response.uncertainties:
        parts.extend(response.uncertainties)
    return "\n".join(parts)
