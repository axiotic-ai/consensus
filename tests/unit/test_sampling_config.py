"""Unit tests for SamplingConfig."""

from __future__ import annotations

import random

import pytest

from consensus.config import SamplingConfig


class TestSamplingConfigValidation:
    """Tests for SamplingConfig validation."""

    def test_default_values(self) -> None:
        """Default config should use neutral sampling parameters."""
        config = SamplingConfig()
        assert config.temperature == 1.0
        assert config.top_p == 1.0
        assert config.top_k == 0

    def test_valid_temperature_range(self) -> None:
        """Temperature at boundaries should be valid."""
        low = SamplingConfig(temperature=0.0)
        high = SamplingConfig(temperature=2.0)
        assert low.temperature == 0.0
        assert high.temperature == 2.0

    def test_invalid_temperature_below_zero(self) -> None:
        """Temperature below 0 should raise ValueError."""
        with pytest.raises(ValueError, match="temperature must be in"):
            SamplingConfig(temperature=-0.1)

    def test_invalid_temperature_above_two(self) -> None:
        """Temperature above 2 should raise ValueError."""
        with pytest.raises(ValueError, match="temperature must be in"):
            SamplingConfig(temperature=2.1)

    def test_valid_top_p_range(self) -> None:
        """top_p at boundaries should be valid."""
        low = SamplingConfig(top_p=0.0)
        high = SamplingConfig(top_p=1.0)
        assert low.top_p == 0.0
        assert high.top_p == 1.0

    def test_invalid_top_p_below_zero(self) -> None:
        """top_p below 0 should raise ValueError."""
        with pytest.raises(ValueError, match="top_p must be in"):
            SamplingConfig(top_p=-0.1)

    def test_invalid_top_p_above_one(self) -> None:
        """top_p above 1 should raise ValueError."""
        with pytest.raises(ValueError, match="top_p must be in"):
            SamplingConfig(top_p=1.1)

    def test_valid_top_k_zero(self) -> None:
        """top_k=0 (disabled) should be valid."""
        config = SamplingConfig(top_k=0)
        assert config.top_k == 0

    def test_valid_top_k_positive(self) -> None:
        """Positive top_k should be valid."""
        config = SamplingConfig(top_k=50)
        assert config.top_k == 50

    def test_invalid_top_k_negative(self) -> None:
        """Negative top_k should raise ValueError."""
        with pytest.raises(ValueError, match="top_k must be >= 0"):
            SamplingConfig(top_k=-1)


class TestSamplingConfigRandom:
    """Tests for SamplingConfig.random() factory."""

    def test_random_generates_valid_config(self) -> None:
        """random() should produce a valid config within bounds."""
        config = SamplingConfig.random()
        # Check defaults: temp [0.8, 1.6], top_p [0.8, 1.0]
        assert 0.8 <= config.temperature <= 1.6
        assert 0.8 <= config.top_p <= 1.0
        assert config.top_k in (0, 20, 40, 100)

    def test_random_with_custom_ranges(self) -> None:
        """random() should respect custom ranges."""
        config = SamplingConfig.random(
            temp_range=(0.1, 0.2),
            top_p_range=(0.9, 0.95),
            top_k_choices=(10, 30),
        )
        assert 0.1 <= config.temperature <= 0.2
        assert 0.9 <= config.top_p <= 0.95
        assert config.top_k in (10, 30)

    def test_random_produces_variance(self) -> None:
        """Multiple random() calls should produce different configs."""
        random.seed(42)  # Deterministic seed for reproducibility
        configs = [SamplingConfig.random() for _ in range(10)]

        # Check that we got some variance in temperature
        temperatures = {c.temperature for c in configs}
        assert len(temperatures) > 1, "Expected variance in temperature"

        # Check that we got some variance in top_p
        top_ps = {c.top_p for c in configs}
        assert len(top_ps) > 1, "Expected variance in top_p"

    def test_random_distribution_coverage(self) -> None:
        """random() should cover the full range over many samples."""
        random.seed(123)
        configs = [SamplingConfig.random() for _ in range(100)]

        temps = [c.temperature for c in configs]
        top_ps = [c.top_p for c in configs]
        top_ks = [c.top_k for c in configs]

        # Temperature should span most of [0.8, 1.6] (the default range)
        assert min(temps) < 0.9, "Expected some low temperatures"
        assert max(temps) > 1.5, "Expected some high temperatures"

        # top_p should span most of [0.8, 1.0]
        assert min(top_ps) < 0.85, "Expected some low top_p values"
        assert max(top_ps) > 0.95, "Expected some high top_p values"

        # All top_k choices should appear
        top_k_set = set(top_ks)
        assert top_k_set == {0, 20, 40, 100}, "Expected all top_k choices to appear"


class TestSamplingConfigDeterministic:
    """Tests for SamplingConfig.deterministic() factory."""

    def test_deterministic_has_zero_temperature(self) -> None:
        """deterministic() should use temperature=0 for greedy decoding."""
        config = SamplingConfig.deterministic()
        assert config.temperature == 0.0

    def test_deterministic_has_neutral_top_p(self) -> None:
        """deterministic() should use top_p=1.0 (no nucleus sampling)."""
        config = SamplingConfig.deterministic()
        assert config.top_p == 1.0

    def test_deterministic_has_disabled_top_k(self) -> None:
        """deterministic() should have top_k=0 (disabled)."""
        config = SamplingConfig.deterministic()
        assert config.top_k == 0


class TestSamplingConfigFrozen:
    """Tests for SamplingConfig immutability."""

    def test_config_is_frozen(self) -> None:
        """SamplingConfig should be immutable (frozen=True)."""
        config = SamplingConfig(temperature=0.7)
        with pytest.raises(AttributeError):
            config.temperature = 1.0  # type: ignore[misc]

