"""Provider-agnostic LLM client interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from consensus.config import SamplingConfig


@dataclass(frozen=True)
class LLMResponse:
    """Response from an LLM call.

    Attributes:
        content: The generated text content.
        model: The model that generated the response.
        prompt_tokens: Number of tokens in the prompt (if available).
        completion_tokens: Number of tokens in the completion (if available).
        truncated: True if the response was cut off due to max_tokens limit.
        finish_reason: Raw finish_reason from API (e.g., "stop", "length").
    """

    content: str
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    truncated: bool = False
    finish_reason: Optional[str] = None


class LLMClient(ABC):
    """Abstract base class for LLM clients.

    Implementations must provide a `generate` method that takes a prompt
    and returns the generated text, optionally with sampling parameters.
    """

    @abstractmethod
    async def a_generate(
        self,
        prompt: str,
        sampling: SamplingConfig | None = None,
    ) -> LLMResponse:
        """Asynchronously generate a response for the given prompt.

        Args:
            prompt: The input prompt.
            sampling: Optional sampling parameters (temperature, top_p, top_k).
                If None, uses provider defaults.

        Returns:
            LLMResponse containing the generated content.

        Raises:
            ConsensusError: If the request fails after retries.
        """
        ...

    def generate(
        self,
        prompt: str,
        sampling: SamplingConfig | None = None,
    ) -> LLMResponse:
        """Generate a response for the given prompt (synchronous wrapper)."""
        import asyncio

        return asyncio.run(self.a_generate(prompt, sampling))
