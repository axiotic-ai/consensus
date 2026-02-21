"""OpenRouter adapter for LLM access.

OpenRouter provides a unified gateway to multiple LLM providers
(OpenAI, Google, Anthropic, etc.) via a single API.
"""

from __future__ import annotations

import http.client
import json
import logging
import socket
import time
import urllib.error
import urllib.request
from typing import Any

from consensus.config import LLMConfig, SamplingConfig
from consensus.llm.cost_tracker import CostTracker
from consensus.domain.errors import ConsensusError
from consensus.llm.client import LLMClient, LLMResponse

logger = logging.getLogger(__name__)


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

    def __init__(
        self,
        config: LLMConfig,
        cost_tracker: "CostTracker | None" = None,
    ) -> None:
        """Initialize the OpenRouter client.

        Args:
            config: LLM configuration including API key and model.
            cost_tracker: Optional cost tracker for recording token usage.

        Raises:
            ValueError: If API key is not provided.
        """
        if not config.openrouter_api_key:
            raise ValueError("OpenRouter API key is required")

        self._config = config
        self._cost_tracker = cost_tracker
        if self._cost_tracker is not None and not self._cost_tracker.model_name:
            self._cost_tracker.model_name = config.model

    async def a_generate(
        self,
        prompt: str,
        sampling: SamplingConfig | None = None,
    ) -> LLMResponse:
        """Asynchronously generate a response using OpenRouter.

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
        import asyncio

        last_error: Exception | None = None

        for attempt in range(self._config.max_retries):
            try:
                # Use to_thread for the blocking urllib call
                return await asyncio.to_thread(self._make_request, prompt, sampling)
            except OpenRouterError as e:
                last_error = e
                # Don't retry on client errors (4xx) — except 429 (rate limit)
                if e.status_code and 400 <= e.status_code < 500 and e.status_code != 429:
                    raise
                # Longer backoff for 429 rate limiting
                if e.status_code == 429 and attempt < self._config.max_retries - 1:
                    import random
                    retry_after = 30 + random.uniform(0, 10)
                    logger.warning("Rate limited (429), backing off %.1fs (attempt %d)", retry_after, attempt + 1)
                    await asyncio.sleep(retry_after)
                # Exponential backoff for other retryable errors
                elif attempt < self._config.max_retries - 1:
                    await asyncio.sleep(2**attempt)

        raise OpenRouterError(
            f"Request failed after {self._config.max_retries} attempts: {last_error}"
        )

    def generate(
        self,
        prompt: str,
        sampling: SamplingConfig | None = None,
    ) -> LLMResponse:
        """Generate a response using OpenRouter (synchronous wrapper)."""
        import asyncio

        return asyncio.run(self.a_generate(prompt, sampling))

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

        logger.debug(
            "LLM Request: model=%s, max_tokens=%d, temp=%s, top_p=%s, top_k=%s",
            self._config.model,
            self._config.max_tokens,
            payload.get("temperature"),
            payload.get("top_p"),
            payload.get("top_k"),
        )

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

        start_time = time.perf_counter()
        try:
            with urllib.request.urlopen(
                request, timeout=self._config.timeout_seconds
            ) as response:
                data: dict[str, Any] = json.loads(response.read().decode("utf-8"))
        except (TimeoutError, socket.timeout) as e:
            logger.warning("LLM Request timed out: %s", e)
            raise OpenRouterError(
                f"Request timed out after {self._config.timeout_seconds}s"
            ) from e
        except urllib.error.HTTPError as e:
            logger.error("LLM Request failed: %s", e)
            raise OpenRouterError(
                f"HTTP {e.code}: {e.reason}", status_code=e.code
            ) from e
        except urllib.error.URLError as e:
            logger.error("LLM Network error: %s", e)
            raise OpenRouterError(f"Network error: {e.reason}") from e
        except http.client.IncompleteRead as e:
            # Connection dropped mid-stream (transient, will be retried)
            logger.warning("LLM Connection dropped: %s", e)
            raise OpenRouterError(f"Connection dropped: {e}") from e
        except (ConnectionResetError, BrokenPipeError) as e:
            # Other transient connection errors
            logger.warning("LLM Connection error: %s", e)
            raise OpenRouterError(f"Connection error: {e}") from e

        duration = time.perf_counter() - start_time

        # Parse response
        choices = data.get("choices", [])
        if not choices:
            logger.error("LLM Empty response: %s", data)
            raise OpenRouterError("No choices in response")

        choice = choices[0]
        content = choice.get("message", {}).get("content", "")
        finish_reason = choice.get("finish_reason")
        truncated = finish_reason == "length"
        usage = data.get("usage", {})
        model_used = data.get("model", self._config.model)

        # Log response with context (trajectory/phase) and truncation
        from consensus.logging_utils import format_llm_context, truncate_response

        ctx_prefix = format_llm_context()
        # Include sampling params if used
        sampling_info = ""
        if sampling is not None:
            sampling_info = f" | temp={sampling.temperature:.2f}, top_p={sampling.top_p:.2f}, top_k={sampling.top_k}"
        logger.info(
            "%s LLM Response: model=%s, duration=%.2fs, tokens=%s/%s%s",
            ctx_prefix,
            model_used,
            duration,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            sampling_info,
        )
        # Uncomment to see truncated response content:
        # truncated = truncate_response(content, max_lines=20)
        # logger.info("%s Response:\n%s", ctx_prefix, truncated)

        if truncated:
            logger.warning(
                "%s Response TRUNCATED (finish_reason=length, %d completion tokens)",
                ctx_prefix,
                usage.get("completion_tokens", 0),
            )

        # Record call in cost tracker if available
        if self._cost_tracker is not None:
            from consensus.logging_utils import get_llm_context
            ctx = get_llm_context()
            stage = ctx.get("stage", "unknown")
            self._cost_tracker.record_call(
                stage=stage,
                input_tokens=usage.get("prompt_tokens", 0) or 0,
                output_tokens=usage.get("completion_tokens", 0) or 0,
            )

        return LLMResponse(
            content=content,
            model=model_used,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            truncated=truncated,
            finish_reason=finish_reason,
        )
