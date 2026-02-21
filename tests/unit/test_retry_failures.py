"""Unit tests for OpenRouter retry/failure logic.

Tests the retry behaviour of OpenRouterClient.a_generate:
- 429 triggers retry with backoff
- 500 triggers retry
- 400 (non-429) does NOT retry
- Retries succeed when server recovers
- Retries give up after max attempts
- Exponential backoff timing verified
"""

from __future__ import annotations

import asyncio

import pytest

from consensus.config import LLMConfig, SamplingConfig
from consensus.llm.client import LLMResponse
from consensus.llm.openrouter import OpenRouterClient, OpenRouterError


def _make_client(max_retries: int = 3) -> OpenRouterClient:
    return OpenRouterClient(
        LLMConfig(
            model="test-model",
            timeout_seconds=1,
            max_retries=max_retries,
            openrouter_api_key="test-key",
        )
    )


def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


class TestRetryOn429:
    """429 responses trigger retry with backoff."""

    def test_429_triggers_retry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _make_client(max_retries=2)
        call_count = 0
        expected = LLMResponse(content="ok", model="test-model")

        def stub(self, prompt, sampling=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise OpenRouterError("Rate limited", status_code=429)
            return expected

        async def fast_sleep(seconds):
            pass

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub)
        monkeypatch.setattr(asyncio, "sleep", fast_sleep)

        result = _run(client.a_generate("test"))
        assert result == expected
        assert call_count == 2

    def test_429_backoff_is_longer_than_normal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _make_client(max_retries=2)
        sleep_durations: list[float] = []

        def stub(self, prompt, sampling=None):
            raise OpenRouterError("Rate limited", status_code=429)

        async def tracking_sleep(seconds):
            sleep_durations.append(seconds)

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub)
        monkeypatch.setattr(asyncio, "sleep", tracking_sleep)

        with pytest.raises(OpenRouterError, match="failed after 2 attempts"):
            _run(client.a_generate("test"))

        assert len(sleep_durations) == 1
        assert sleep_durations[0] >= 30  # 429 uses 30 + random(0,10)


class TestRetryOn500:
    """500 responses trigger retry."""

    def test_500_triggers_retry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _make_client(max_retries=2)
        call_count = 0
        expected = LLMResponse(content="recovered", model="test-model")

        def stub(self, prompt, sampling=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise OpenRouterError("Server error", status_code=500)
            return expected

        async def fast_sleep(seconds):
            pass

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub)
        monkeypatch.setattr(asyncio, "sleep", fast_sleep)

        result = _run(client.a_generate("test"))
        assert result == expected
        assert call_count == 2


class TestNoRetryOn400:
    """400 (non-429) client errors do NOT retry."""

    def test_400_raises_immediately(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _make_client(max_retries=3)
        call_count = 0

        def stub(self, prompt, sampling=None):
            nonlocal call_count
            call_count += 1
            raise OpenRouterError("Bad request", status_code=400)

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub)

        with pytest.raises(OpenRouterError, match="Bad request"):
            _run(client.a_generate("test"))
        assert call_count == 1

    def test_401_raises_immediately(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _make_client(max_retries=3)
        call_count = 0

        def stub(self, prompt, sampling=None):
            nonlocal call_count
            call_count += 1
            raise OpenRouterError("Unauthorized", status_code=401)

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub)

        with pytest.raises(OpenRouterError, match="Unauthorized"):
            _run(client.a_generate("test"))
        assert call_count == 1

    def test_422_raises_immediately(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _make_client(max_retries=3)
        call_count = 0

        def stub(self, prompt, sampling=None):
            nonlocal call_count
            call_count += 1
            raise OpenRouterError("Unprocessable", status_code=422)

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub)

        with pytest.raises(OpenRouterError, match="Unprocessable"):
            _run(client.a_generate("test"))
        assert call_count == 1


class TestRetryRecovery:
    """Retries eventually succeed when server recovers."""

    def test_recover_after_two_failures(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _make_client(max_retries=4)
        call_count = 0
        expected = LLMResponse(content="finally", model="test-model")

        def stub(self, prompt, sampling=None):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise OpenRouterError("Server error", status_code=500)
            return expected

        async def fast_sleep(seconds):
            pass

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub)
        monkeypatch.setattr(asyncio, "sleep", fast_sleep)

        result = _run(client.a_generate("test"))
        assert result == expected
        assert call_count == 3


class TestRetryExhaustion:
    """Retries give up after max attempts."""

    def test_gives_up_after_max_retries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _make_client(max_retries=3)
        call_count = 0

        def stub(self, prompt, sampling=None):
            nonlocal call_count
            call_count += 1
            raise OpenRouterError("Always failing", status_code=500)

        async def fast_sleep(seconds):
            pass

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub)
        monkeypatch.setattr(asyncio, "sleep", fast_sleep)

        with pytest.raises(OpenRouterError, match="failed after 3 attempts"):
            _run(client.a_generate("test"))
        assert call_count == 3

    def test_max_retries_1_means_no_retry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _make_client(max_retries=1)
        call_count = 0

        def stub(self, prompt, sampling=None):
            nonlocal call_count
            call_count += 1
            raise OpenRouterError("Fail", status_code=500)

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub)

        with pytest.raises(OpenRouterError, match="failed after 1 attempts"):
            _run(client.a_generate("test"))
        assert call_count == 1


class TestExponentialBackoff:
    """Verify backoff timing for non-429 errors."""

    def test_exponential_backoff_durations(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _make_client(max_retries=4)
        sleep_durations: list[float] = []

        def stub(self, prompt, sampling=None):
            raise OpenRouterError("Server error", status_code=500)

        async def tracking_sleep(seconds):
            sleep_durations.append(seconds)

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub)
        monkeypatch.setattr(asyncio, "sleep", tracking_sleep)

        with pytest.raises(OpenRouterError):
            _run(client.a_generate("test"))

        # 4 attempts = 3 sleeps: 2^0=1, 2^1=2, 2^2=4
        assert sleep_durations == [1, 2, 4]


class TestNoStatusCode:
    """Errors without status_code (network errors) should retry."""

    def test_network_error_retries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _make_client(max_retries=2)
        call_count = 0
        expected = LLMResponse(content="ok", model="test-model")

        def stub(self, prompt, sampling=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise OpenRouterError("Network error")
            return expected

        async def fast_sleep(seconds):
            pass

        monkeypatch.setattr(OpenRouterClient, "_make_request", stub)
        monkeypatch.setattr(asyncio, "sleep", fast_sleep)

        result = _run(client.a_generate("test"))
        assert result == expected
        assert call_count == 2
