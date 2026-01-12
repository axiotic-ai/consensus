"""Provider-agnostic LLM client interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class LLMResponse:
    """Response from an LLM call.

    Attributes:
        content: The generated text content.
        model: The model that generated the response.
        prompt_tokens: Number of tokens in the prompt (if available).
        completion_tokens: Number of tokens in the completion (if available).
    """

    content: str
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class LLMClient(ABC):
    """Abstract base class for LLM clients.

    Implementations must provide a `generate` method that takes a prompt
    and returns the generated text.
    """

    @abstractmethod
    def generate(self, prompt: str) -> LLMResponse:
        """Generate a response for the given prompt.

        Args:
            prompt: The input prompt.

        Returns:
            LLMResponse containing the generated content.

        Raises:
            ConsensusError: If the request fails after retries.
        """
        ...


