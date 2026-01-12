"""OpenRouter adapter for LLM access.

OpenRouter provides a unified gateway to multiple LLM providers
(OpenAI, Google, Anthropic, etc.) via a single API.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from consensus.config import LLMConfig, SamplingConfig
from consensus.domain.errors import ConsensusError
from consensus.llm.client import LLMClient, LLMResponse


class OpenRouterError(ConsensusError):
    """Raised when OpenRouter API calls fail."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class OpenRouterClient(LLMClient):
    """OpenRouter LLM client.

    Uses the OpenRouter API to access multiple LLM providers through
    a single interface. Supports optional sampling parameters for
    evolutionary diversity.
    """

    API_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, config: LLMConfig) -> None:
        """Initialize the OpenRouter client.

        Args:
            config: LLM configuration including API key and model.

        Raises:
            ValueError: If API key is not provided.
        """
        if not config.openrouter_api_key:
            raise ValueError("OpenRouter API key is required")

        self._config = config

    def generate(
        self,
        prompt: str,
        sampling: SamplingConfig | None = None,
    ) -> LLMResponse:
        """Generate a response using OpenRouter.

        Implements retry logic with exponential backoff.

        Args:
            prompt: The input prompt.
            sampling: Optional sampling parameters (temperature, top_p, top_k).
                If None, uses provider defaults.

        Returns:
            LLMResponse containing the generated content.

        Raises:
            OpenRouterError: If the request fails after all retries.
        """
        last_error: Exception | None = None

        for attempt in range(self._config.max_retries):
            try:
                return self._make_request(prompt, sampling)
            except OpenRouterError as e:
                last_error = e
                # Don't retry on client errors (4xx)
                if e.status_code and 400 <= e.status_code < 500:
                    raise
                # Exponential backoff for retryable errors
                if attempt < self._config.max_retries - 1:
                    time.sleep(2**attempt)

        raise OpenRouterError(
            f"Request failed after {self._config.max_retries} attempts: {last_error}"
        )

    def _make_request(
        self,
        prompt: str,
        sampling: SamplingConfig | None = None,
    ) -> LLMResponse:
        """Make a single request to OpenRouter.

        Args:
            prompt: The input prompt.
            sampling: Optional sampling parameters.

        Returns:
            LLMResponse containing the generated content.
        """
        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self._config.max_tokens,
        }

        # Add sampling parameters if provided
        if sampling is not None:
            payload["temperature"] = sampling.temperature
            payload["top_p"] = sampling.top_p
            # top_k is only added if non-zero (0 means disabled)
            if sampling.top_k > 0:
                payload["top_k"] = sampling.top_k

        headers = {
            "Authorization": f"Bearer {self._config.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/axiotic/consensus",
        }

        request = urllib.request.Request(
            self.API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request, timeout=self._config.timeout_seconds
            ) as response:
                data: dict[str, Any] = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise OpenRouterError(
                f"HTTP {e.code}: {e.reason}", status_code=e.code
            ) from e
        except urllib.error.URLError as e:
            raise OpenRouterError(f"Network error: {e.reason}") from e

        # Parse response
        choices = data.get("choices", [])
        if not choices:
            raise OpenRouterError("No choices in response")

        content = choices[0].get("message", {}).get("content", "")
        usage = data.get("usage", {})

        return LLMResponse(
            content=content,
            model=data.get("model", self._config.model),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
