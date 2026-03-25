"""Configuration management via environment variables.

All secrets and runtime configuration are loaded from environment variables.
No secrets are committed to the repository.
"""

from __future__ import annotations

import os
import random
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
    max_tokens: int = 126000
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
            max_tokens=int(os.environ.get("CONSENSUS_MAX_TOKENS", "128000")),
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY"),
        )


@dataclass(frozen=True)
class OutputConfig:
    """Configuration for output artefact paths.

    Attributes:
        artefacts_dir: Base directory for synthesis artefacts.
    """

    artefacts_dir: str = "artefacts"


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for embedding providers.

    Attributes:
        model: Model identifier (e.g., "jina-embeddings-v3").
        timeout_seconds: Request timeout in seconds.
        max_retries: Maximum number of retry attempts.
        batch_size: Maximum texts per API request.
        similarity_threshold: Default threshold for deduplication (0-1).
        jina_api_key: API key for Jina (loaded from env).
    """

    model: str = "jina-embeddings-v3"
    timeout_seconds: int = 30
    max_retries: int = 3
    batch_size: int = 128
    similarity_threshold: float = 0.85
    jina_api_key: Optional[str] = None

    @classmethod
    def from_env(cls) -> EmbeddingConfig:
        """Load configuration from environment variables.

        Environment variables:
            JINA_EMBEDDING_MODEL: Model identifier (default: jina-embeddings-v3).
            JINA_EMBEDDING_TIMEOUT: Timeout in seconds (default: 30).
            JINA_EMBEDDING_BATCH_SIZE: Batch size (default: 128).
            JINA_SIMILARITY_THRESHOLD: Deduplication threshold (default: 0.85).
            JINA_API_KEY: Jina API key.
        """
        return cls(
            model=os.environ.get("JINA_EMBEDDING_MODEL", "jina-embeddings-v3"),
            timeout_seconds=int(os.environ.get("JINA_EMBEDDING_TIMEOUT", "30")),
            batch_size=int(os.environ.get("JINA_EMBEDDING_BATCH_SIZE", "128")),
            similarity_threshold=float(
                os.environ.get("JINA_SIMILARITY_THRESHOLD", "0.85")
            ),
            jina_api_key=os.environ.get("JINA_API_KEY"),
        )


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling parameters for LLM generation.

    Used to introduce variance in evolutionary candidates as recommended
    by the TTD-DR paper. Each trajectory can have different sampling
    parameters to explore diverse solution spaces.

    Attributes:
        temperature: Controls randomness (0.0-2.0). Higher = more random.
        top_p: Nucleus sampling threshold (0.0-1.0).
        top_k: Top-k sampling (0 = disabled, else limits to k tokens).
    """

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0  # 0 means disabled

    def __post_init__(self) -> None:
        """Validate sampling parameters."""
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"temperature must be in [0.0, 2.0], got {self.temperature}")
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError(f"top_p must be in [0.0, 1.0], got {self.top_p}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")

    @classmethod
    def random(
        cls,
        temp_range: tuple[float, float] = (0.8, 1.6),
        top_p_range: tuple[float, float] = (0.8, 1.0),
        top_k_choices: tuple[int, ...] = (0, 20, 40, 100),
        rng: random.Random | None = None,
    ) -> SamplingConfig:
        """Generate random sampling config for evolutionary diversity.

        Args:
            temp_range: (min, max) temperature values to sample from.
            top_p_range: (min, max) top_p values to sample from.
            top_k_choices: Discrete top_k values to choose from.
            rng: Optional seeded Random instance for reproducibility.
                If None, uses the global random module (non-deterministic).

        Returns:
            SamplingConfig with randomized parameters.
        """
        _rng = rng or random
        return cls(
            temperature=_rng.uniform(*temp_range),
            top_p=_rng.uniform(*top_p_range),
            top_k=_rng.choice(top_k_choices),
        )

    @classmethod
    def deterministic(cls) -> SamplingConfig:
        """Create a deterministic config (temperature=0, greedy decoding)."""
        return cls(temperature=0.0, top_p=1.0, top_k=0)


@dataclass(frozen=True)
class LoggingConfig:
    """Configuration for application logging.

    Attributes:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    """

    level: str = "INFO"

    @classmethod
    def from_env(cls) -> LoggingConfig:
        """Load logging configuration from environment variables.

        Environment variables:
            LOG_LEVEL: Logging level (default: INFO).
        """
        return cls(level=os.environ.get("LOG_LEVEL", "INFO").upper())


