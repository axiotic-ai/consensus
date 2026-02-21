"""Embedding client interface and Jina implementation.

Provides embedding generation for semantic search and deduplication.
Follows the same adapter pattern as the LLM client.
"""

from __future__ import annotations

import http.client
import json
import logging
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from consensus.config import EmbeddingConfig

from consensus.domain.errors import ConsensusError

logger = logging.getLogger(__name__)


class EmbeddingError(ConsensusError):
    """Raised when embedding API calls fail."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


@dataclass(frozen=True)
class EmbeddingResponse:
    """Response from an embedding call.

    Attributes:
        embeddings: List of embedding vectors (one per input text).
        model: The model that generated the embeddings.
        total_tokens: Total tokens processed (if available).
    """

    embeddings: tuple[tuple[float, ...], ...]
    model: str
    total_tokens: int | None = None


class EmbeddingClient(ABC):
    """Abstract base class for embedding clients.

    Implementations must provide an `embed` method that takes a list of texts
    and returns their embedding vectors.
    """

    @abstractmethod
    async def a_embed(
        self,
        texts: Sequence[str],
    ) -> EmbeddingResponse:
        """Asynchronously generate embeddings for the given texts.

        Args:
            texts: The input texts to embed.

        Returns:
            EmbeddingResponse containing the embedding vectors.

        Raises:
            EmbeddingError: If the request fails after retries.
        """
        ...

    def embed(self, texts: Sequence[str]) -> EmbeddingResponse:
        """Generate embeddings for the given texts (synchronous wrapper)."""
        import asyncio

        return asyncio.run(self.a_embed(texts))


class JinaEmbeddingClient(EmbeddingClient):
    """Jina AI embedding client.

    Uses the Jina Embeddings API for high-quality multilingual embeddings.
    Supports batching for efficient processing of multiple texts.
    """

    API_URL = "https://api.jina.ai/v1/embeddings"

    def __init__(self, config: EmbeddingConfig) -> None:
        """Initialize the Jina embedding client.

        Args:
            config: Embedding configuration including API key and model.

        Raises:
            ValueError: If API key is not provided.
        """
        if not config.jina_api_key:
            raise ValueError("Jina API key is required")

        self._config = config

    async def a_embed(
        self,
        texts: Sequence[str],
    ) -> EmbeddingResponse:
        """Asynchronously generate embeddings using Jina API.

        Implements retry logic with exponential backoff.
        Handles batching automatically for large input lists.

        Args:
            texts: The input texts to embed.

        Returns:
            EmbeddingResponse containing the embedding vectors.

        Raises:
            EmbeddingError: If the request fails after all retries.
        """
        import asyncio

        if not texts:
            return EmbeddingResponse(embeddings=(), model=self._config.model)

        # Convert to list for batching
        text_list = list(texts)

        # Batch if needed (Jina supports up to 2048 per request)
        batch_size = self._config.batch_size
        if len(text_list) <= batch_size:
            return await self._embed_batch(text_list)

        # Process in batches
        all_embeddings: list[tuple[float, ...]] = []
        total_tokens = 0

        for i in range(0, len(text_list), batch_size):
            batch = text_list[i : i + batch_size]
            response = await self._embed_batch(batch)
            all_embeddings.extend(response.embeddings)
            if response.total_tokens:
                total_tokens += response.total_tokens

        return EmbeddingResponse(
            embeddings=tuple(all_embeddings),
            model=self._config.model,
            total_tokens=total_tokens if total_tokens else None,
        )

    async def _embed_batch(self, texts: list[str]) -> EmbeddingResponse:
        """Embed a single batch of texts with retry logic."""
        import asyncio

        last_error: Exception | None = None

        for attempt in range(self._config.max_retries):
            try:
                return await asyncio.to_thread(self._make_request, texts)
            except EmbeddingError as e:
                last_error = e
                # Don't retry on client errors (4xx)
                if e.status_code and 400 <= e.status_code < 500:
                    raise
                # Exponential backoff for retryable errors
                if attempt < self._config.max_retries - 1:
                    await asyncio.sleep(2**attempt)

        raise EmbeddingError(
            f"Request failed after {self._config.max_retries} attempts: {last_error}"
        )

    def _make_request(self, texts: list[str]) -> EmbeddingResponse:
        """Make a single request to Jina Embeddings API.

        Args:
            texts: The input texts to embed.

        Returns:
            EmbeddingResponse containing the embedding vectors.
        """
        payload = {
            "model": self._config.model,
            "input": texts,
        }

        logger.debug(
            "Embedding Request: model=%s, texts=%d",
            self._config.model,
            len(texts),
        )

        headers = {
            "User-Agent": "consensus/1.0",
            "Authorization": f"Bearer {self._config.jina_api_key}",
            "Content-Type": "application/json",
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
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            logger.error("Embedding Request failed: %s", e)
            raise EmbeddingError(
                f"HTTP {e.code}: {e.reason}", status_code=e.code
            ) from e
        except urllib.error.URLError as e:
            logger.error("Embedding Network error: %s", e)
            raise EmbeddingError(f"Network error: {e.reason}") from e
        except http.client.IncompleteRead as e:
            logger.warning("Embedding Connection dropped: %s", e)
            raise EmbeddingError(f"Connection dropped: {e}") from e
        except (ConnectionResetError, BrokenPipeError) as e:
            logger.warning("Embedding Connection error: %s", e)
            raise EmbeddingError(f"Connection error: {e}") from e

        duration = time.perf_counter() - start_time

        # Parse response
        embedding_data = data.get("data", [])
        if not embedding_data:
            logger.error("Embedding Empty response: %s", data)
            raise EmbeddingError("No embeddings in response")

        # Sort by index to ensure correct order
        embedding_data.sort(key=lambda x: x.get("index", 0))
        embeddings = tuple(
            tuple(item["embedding"]) for item in embedding_data
        )

        usage = data.get("usage", {})
        model_used = data.get("model", self._config.model)

        logger.info(
            "Embedding Response: model=%s, duration=%.2fs, texts=%d, tokens=%s",
            model_used,
            duration,
            len(texts),
            usage.get("total_tokens"),
        )

        return EmbeddingResponse(
            embeddings=embeddings,
            model=model_used,
            total_tokens=usage.get("total_tokens"),
        )
