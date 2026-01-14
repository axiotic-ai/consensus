"""Pytest configuration and shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def fixtures_dir() -> Path:
    """Return path to the fixtures directory."""
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def prompts_dir() -> Path:
    """Return path to the prompts directory."""
    return Path(__file__).parent.parent / "prompts"



