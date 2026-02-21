"""Unit tests for the OpenRouter client."""

from __future__ import annotations

import socket

import pytest

from consensus.config import LLMConfig, SamplingConfig
from consensus.llm.client import LLMResponse
from consensus.llm.openrouter import OpenRouterClient, OpenRouterError
from consensus.llm import openrouter as openrouter_module


class TestOpenRouterClient:
    """Tests for OpenRouterClient error handling and retries."""

    def test_make_request_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Socket timeouts should be wrapped in OpenRouterError."""

        def raise_timeout(*args: object, **kwargs: object) -> None:
            raise socket.timeout("timed out")

        monkeypatch.setattr(openrouter_module.urllib.request, "urlopen", raise_timeout)

        client = OpenRouterClient(
            LLMConfig(
                model="test-model",
                timeout_seconds=1,
                max_retries=1,
                openrouter_api_key="test-key",
            )
        )

        with pytest.raises(OpenRouterError, match="Request timed out after 1s"):
            client._make_request("prompt")

    @pytest.mark.asyncio
    async def test_a_generate_retries_on_openrouter_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Retry logic should recover from a transient error."""
        client = OpenRouterClient(
            LLMConfig(
                model="test-model",
                timeout_seconds=1,
                max_retries=2,
                openrouter_api_key="test-key",
            )
        )
        expected = LLMResponse(content="ok", model="test-model")
        call_count = 0

        def stub_request(
            self, prompt: str, sampling: SamplingConfig | None = None
        ) -> LLMResponse:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise OpenRouterError("Request timed out after 1s")
            return expected

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub_request)

        result = await client.a_generate("prompt")

        assert result == expected
        assert call_count == 2
