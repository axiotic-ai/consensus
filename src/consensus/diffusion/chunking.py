"""Text chunking utilities for embedding-based retrieval.

Provides sentence-aware chunking that preserves semantic units
while respecting token limits for embedding models.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TextChunk:
    """A chunk of text with source metadata.

    Attributes:
        text: The chunk content.
        source_id: Identifier of the source (e.g., expert_id).
        chunk_index: Index of this chunk within the source.
        metadata: Additional metadata (source_type, etc.).
    """

    text: str
    source_id: str
    chunk_index: int
    metadata: dict[str, Any]


# Sentence boundary pattern: period/exclamation/question followed by
# whitespace and capital letter, or end of string
_SENTENCE_PATTERN = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])$",
    re.MULTILINE,
)


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, preserving sentence boundaries.

    Uses a simple regex-based approach that handles common cases.
    Not perfect for edge cases (abbreviations, etc.) but sufficient
    for expert response text.

    Args:
        text: Input text to split.

    Returns:
        List of sentences (may include empty strings).
    """
    # Split on sentence boundaries
    parts = _SENTENCE_PATTERN.split(text)

    # Clean up: strip whitespace and filter empty
    sentences = []
    for part in parts:
        stripped = part.strip()
        if stripped:
            sentences.append(stripped)

    return sentences


def _estimate_tokens(text: str) -> int:
    """Estimate token count using simple word-based heuristic.

    Roughly 1 token per ~4 characters or ~0.75 tokens per word.
    This is a conservative estimate for English text.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    # Simple heuristic: ~4 characters per token on average
    return max(1, len(text) // 4)


def chunk_text(
    text: str,
    source_id: str,
    target_tokens: int = 300,
    overlap_sentences: int = 1,
    source_type: str = "response_chunk",
) -> list[TextChunk]:
    """Split text into chunks suitable for embedding.

    Chunks are created by accumulating sentences until the target
    token count is reached. Overlap ensures context continuity
    across chunk boundaries.

    Args:
        text: Input text to chunk.
        source_id: Identifier for the source (e.g., expert_id).
        target_tokens: Target token count per chunk (default: 300).
        overlap_sentences: Number of sentences to overlap between
            consecutive chunks for context continuity (default: 1).
        source_type: Type label for metadata (default: "response_chunk").

    Returns:
        List of TextChunk objects with metadata.
    """
    sentences = _split_sentences(text)

    if not sentences:
        return []

    # If text is short enough, return as single chunk
    if _estimate_tokens(text) <= target_tokens:
        return [
            TextChunk(
                text=text.strip(),
                source_id=source_id,
                chunk_index=0,
                metadata={"source_type": source_type},
            )
        ]

    chunks: list[TextChunk] = []
    current_sentences: list[str] = []
    current_tokens = 0
    chunk_index = 0

    for sentence in sentences:
        sentence_tokens = _estimate_tokens(sentence)

        # Check if adding this sentence would exceed target
        if current_tokens + sentence_tokens > target_tokens and current_sentences:
            # Emit current chunk
            chunk_text = " ".join(current_sentences)
            chunks.append(
                TextChunk(
                    text=chunk_text,
                    source_id=source_id,
                    chunk_index=chunk_index,
                    metadata={"source_type": source_type},
                )
            )
            chunk_index += 1

            # Keep overlap sentences for next chunk
            if overlap_sentences > 0 and len(current_sentences) >= overlap_sentences:
                current_sentences = current_sentences[-overlap_sentences:]
                current_tokens = sum(_estimate_tokens(s) for s in current_sentences)
            else:
                current_sentences = []
                current_tokens = 0

        # Add sentence to current chunk
        current_sentences.append(sentence)
        current_tokens += sentence_tokens

    # Emit final chunk if not empty
    if current_sentences:
        chunk_text = " ".join(current_sentences)
        chunks.append(
            TextChunk(
                text=chunk_text,
                source_id=source_id,
                chunk_index=chunk_index,
                metadata={"source_type": source_type},
            )
        )

    return chunks


def chunk_responses(
    responses: list[Any],
    target_tokens: int = 300,
    overlap_sentences: int = 1,
) -> list[TextChunk]:
    """Chunk multiple expert responses for indexing.

    Handles both ProseResponse (with .response attribute) and
    ExpertResponse (with .claims, .evidence attributes).

    Args:
        responses: List of expert response objects.
        target_tokens: Target token count per chunk.
        overlap_sentences: Sentence overlap between chunks.

    Returns:
        List of TextChunk objects from all responses.
    """
    all_chunks: list[TextChunk] = []

    for response in responses:
        # Get source ID
        source_id = getattr(
            response,
            "expert_id",
            getattr(response, "response_id", "unknown"),
        )

        # Get text content
        if hasattr(response, "response"):
            # ProseResponse
            text = response.response
        else:
            # ExpertResponse - combine claims and evidence
            parts = []
            if hasattr(response, "claims"):
                parts.extend(response.claims)
            if hasattr(response, "evidence"):
                parts.extend(response.evidence)
            if hasattr(response, "uncertainties"):
                parts.extend(response.uncertainties)
            text = " ".join(parts)

        if text:
            chunks = chunk_text(
                text=text,
                source_id=source_id,
                target_tokens=target_tokens,
                overlap_sentences=overlap_sentences,
            )
            all_chunks.extend(chunks)

    return all_chunks
