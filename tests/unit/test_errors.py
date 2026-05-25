"""Unit tests for domain errors."""

from __future__ import annotations

from consensus.domain import (
    ConsensusError,
    TraceabilityError,
    ValidationError,
)


class TestValidationError:
    """Tests for ValidationError."""

    def test_message_only(self) -> None:
        """Create with message only."""
        err = ValidationError("Something went wrong")

        assert str(err) == "Something went wrong"
        assert err.field is None
        assert err.message == "Something went wrong"

    def test_with_field(self) -> None:
        """Create with field context."""
        err = ValidationError("must be positive", field="count")

        assert str(err) == "count: must be positive"
        assert err.field == "count"

    def test_is_consensus_error(self) -> None:
        """ValidationError inherits from ConsensusError."""
        err = ValidationError("test")

        assert isinstance(err, ConsensusError)


class TestTraceabilityError:
    """Tests for TraceabilityError."""

    def test_message_format(self) -> None:
        """Error message includes claim_id and reason."""
        err = TraceabilityError(
            claim_id="claim_1",
            reason="no source references provided",
        )

        assert "claim_1" in str(err)
        assert "no source references provided" in str(err)
        assert err.claim_id == "claim_1"
        assert err.reason == "no source references provided"

    def test_is_consensus_error(self) -> None:
        """TraceabilityError inherits from ConsensusError."""
        err = TraceabilityError("claim_1", "reason")

        assert isinstance(err, ConsensusError)



