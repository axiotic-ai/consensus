"""Domain-specific error types.

Errors are specific and actionable. Validation fails closed when
traceability cannot be established.
"""

from __future__ import annotations


class ConsensusError(Exception):
    """Base exception for all consensus library errors."""

    pass


class ValidationError(ConsensusError):
    """Raised when input data fails validation.

    Attributes:
        field: The field that failed validation (if applicable).
        message: Human-readable error description.
    """

    def __init__(self, message: str, field: str | None = None) -> None:
        self.field = field
        self.message = message
        super().__init__(f"{field}: {message}" if field else message)


class TraceabilityError(ConsensusError):
    """Raised when a claim cannot be traced to its source.

    This is a critical error: synthesis outputs must have explicit
    traceability (claim -> source_id -> evidence quote).
    """

    def __init__(self, claim_id: str, reason: str) -> None:
        self.claim_id = claim_id
        self.reason = reason
        super().__init__(f"Claim '{claim_id}' is not traceable: {reason}")



