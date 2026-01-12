"""Configuration management via environment variables.

All secrets and runtime configuration are loaded from environment variables.
No secrets are committed to the repository.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for LLM providers.

    Attributes:
        model: Model identifier (e.g., "openai/gpt-4", "google/gemini-pro").
        timeout_seconds: Request timeout in seconds.
        max_retries: Maximum number of retry attempts.
        max_tokens: Maximum tokens in response.
        openrouter_api_key: API key for OpenRouter (loaded from env).
    """

    model: str
    timeout_seconds: int = 60
    max_retries: int = 3
    max_tokens: int = 4096
    openrouter_api_key: Optional[str] = None

    @classmethod
    def from_env(cls) -> LLMConfig:
        """Load configuration from environment variables.

        Environment variables:
            CONSENSUS_MODEL: Model identifier (required).
            CONSENSUS_TIMEOUT: Timeout in seconds (default: 60).
            CONSENSUS_MAX_RETRIES: Max retries (default: 3).
            CONSENSUS_MAX_TOKENS: Max response tokens (default: 4096).
            OPENROUTER_API_KEY: OpenRouter API key.
        """
        model = os.environ.get("CONSENSUS_MODEL")
        if not model:
            raise ValueError("CONSENSUS_MODEL environment variable is required")

        return cls(
            model=model,
            timeout_seconds=int(os.environ.get("CONSENSUS_TIMEOUT", "60")),
            max_retries=int(os.environ.get("CONSENSUS_MAX_RETRIES", "3")),
            max_tokens=int(os.environ.get("CONSENSUS_MAX_TOKENS", "4096")),
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY"),
        )


@dataclass(frozen=True)
class OutputConfig:
    """Configuration for output artefact paths.

    Attributes:
        artefacts_dir: Base directory for synthesis artefacts.
    """

    artefacts_dir: str = "artefacts"


