"""In-memory embedding index for semantic search and deduplication.

Provides vector storage with cosine similarity search, designed for
the scale of Delphi consultations (~100s of chunks).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from consensus.llm.embedding import EmbeddingClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResult:
    """Result from a semantic search query.

    Attributes:
        content: The text content that matched.
        metadata: Associated metadata (source_id, source_type, etc.).
        similarity: Cosine similarity score (0-1).
    """

    content: str
    metadata: dict[str, Any]
    similarity: float


@dataclass(frozen=True)
class ClusterGroup:
    """A group of semantically similar items for deduplication.

    Attributes:
        canonical_idx: Index of the canonical (representative) item.
        duplicate_indices: Indices of items similar to the canonical.
        max_similarity: Highest similarity score in the cluster.
    """

    canonical_idx: int
    duplicate_indices: tuple[int, ...]
    max_similarity: float


class EmbeddingIndex:
    """In-memory vector index with cosine similarity search.

    Stores embeddings and metadata, supports incremental addition
    and efficient nearest-neighbor search.

    Example:
        >>> index = EmbeddingIndex(embedding_client)
        >>> await index.add(["text1", "text2"], [{"id": "a"}, {"id": "b"}])
        >>> results = await index.search("query text", top_k=5)
    """

    def __init__(self, embedding_client: EmbeddingClient) -> None:
        """Initialize the index.

        Args:
            embedding_client: Client for generating embeddings.
        """
        self._client = embedding_client
        self._embeddings: NDArray[np.float32] | None = None
        self._texts: list[str] = []
        self._metadata: list[dict[str, Any]] = []

    @property
    def size(self) -> int:
        """Return the number of items in the index."""
        return len(self._texts)

    def clear(self) -> None:
        """Clear all items from the index."""
        self._embeddings = None
        self._texts = []
        self._metadata = []

    async def add(
        self,
        texts: Sequence[str],
        metadata: Sequence[dict[str, Any]],
    ) -> None:
        """Add texts with metadata to the index.

        Args:
            texts: Texts to embed and store.
            metadata: Metadata for each text (must match length of texts).

        Raises:
            ValueError: If texts and metadata lengths don't match.
        """
        if len(texts) != len(metadata):
            raise ValueError(
                f"texts and metadata must have same length: {len(texts)} != {len(metadata)}"
            )

        if not texts:
            return

        # Generate embeddings
        response = await self._client.a_embed(texts)

        # Convert to numpy array
        new_embeddings = np.array(response.embeddings, dtype=np.float32)

        # Normalize for cosine similarity (dot product of normalized = cosine)
        norms = np.linalg.norm(new_embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
        new_embeddings = new_embeddings / norms

        # Append to existing
        if self._embeddings is None:
            self._embeddings = new_embeddings
        else:
            self._embeddings = np.vstack([self._embeddings, new_embeddings])

        self._texts.extend(texts)
        self._metadata.extend(metadata)

        logger.debug("Added %d items to index (total: %d)", len(texts), self.size)

    async def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[SearchResult]:
        """Search for most similar items to the query.

        Args:
            query: Query text to search for.
            top_k: Maximum number of results to return.

        Returns:
            List of SearchResult ordered by descending similarity.
        """
        if self._embeddings is None or self.size == 0:
            return []

        # Embed query
        response = await self._client.a_embed([query])
        query_embedding = np.array(response.embeddings[0], dtype=np.float32)

        # Normalize query
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm

        # Compute cosine similarities (dot product of normalized vectors)
        similarities = self._embeddings @ query_embedding

        # Get top-k indices
        k = min(top_k, len(similarities))
        top_indices = np.argpartition(similarities, -k)[-k:]
        top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]

        # Build results
        results = []
        for idx in top_indices:
            results.append(
                SearchResult(
                    content=self._texts[idx],
                    metadata=self._metadata[idx],
                    similarity=float(similarities[idx]),
                )
            )

        return results


async def find_duplicates(
    embedding_client: EmbeddingClient,
    texts: Sequence[str],
    threshold: float = 0.85,
) -> list[ClusterGroup]:
    """Find groups of semantically similar texts for deduplication.

    Uses single-linkage clustering: texts are grouped if they exceed
    the similarity threshold with any member of the group.

    Args:
        embedding_client: Client for generating embeddings.
        texts: Texts to check for duplicates.
        threshold: Cosine similarity threshold (0-1) for considering
            texts as duplicates.

    Returns:
        List of ClusterGroups, each containing indices of similar texts.
        Only groups with duplicates (len > 1) are returned.
    """
    if len(texts) < 2:
        return []

    # Embed all texts
    response = await embedding_client.a_embed(texts)
    embeddings = np.array(response.embeddings, dtype=np.float32)

    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    embeddings = embeddings / norms

    # Compute pairwise similarities
    similarities = embeddings @ embeddings.T

    # Find clusters using union-find
    n = len(texts)
    parent = list(range(n))

    def find(x: int) -> int:
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x: int, y: int) -> None:
        px, py = find(x), find(y)
        if px != py:
            # Use lower index as canonical
            if px < py:
                parent[py] = px
            else:
                parent[px] = py

    # Union items above threshold
    for i in range(n):
        for j in range(i + 1, n):
            if similarities[i, j] >= threshold:
                union(i, j)

    # Group by canonical representative
    clusters: dict[int, list[int]] = {}
    for i in range(n):
        root = find(i)
        if root not in clusters:
            clusters[root] = []
        clusters[root].append(i)

    # Build result (only clusters with duplicates)
    result = []
    for canonical_idx, members in clusters.items():
        if len(members) > 1:
            # Find max similarity within cluster
            max_sim = 0.0
            for i, m1 in enumerate(members):
                for m2 in members[i + 1 :]:
                    max_sim = max(max_sim, float(similarities[m1, m2]))

            duplicate_indices = tuple(m for m in members if m != canonical_idx)
            result.append(
                ClusterGroup(
                    canonical_idx=canonical_idx,
                    duplicate_indices=duplicate_indices,
                    max_similarity=max_sim,
                )
            )

    logger.debug(
        "Found %d duplicate clusters from %d texts (threshold=%.2f)",
        len(result),
        len(texts),
        threshold,
    )

    return result


@dataclass(frozen=True)
class MergeCandidate:
    """A pair of items identified as potential duplicates.

    Attributes:
        canonical_idx: Index of the canonical (keep) item.
        duplicate_idx: Index of the duplicate (merge) item.
        similarity: Cosine similarity between the items.
    """

    canonical_idx: int
    duplicate_idx: int
    similarity: float


class SemanticDeduplicator:
    """High-level deduplication for graph nodes and claims.

    Provides a simpler interface than find_duplicates(), designed
    for use in GraphMerger and resolution steps.

    Example:
        >>> dedup = SemanticDeduplicator(embedding_client, threshold=0.85)
        >>> merges = await dedup.find_merge_candidates(
        ...     [node.text for node in graph.nodes]
        ... )
        >>> for m in merges:
        ...     print(f"Merge {m.duplicate_idx} into {m.canonical_idx}")
    """

    def __init__(
        self,
        embedding_client: EmbeddingClient,
        threshold: float = 0.85,
    ) -> None:
        """Initialize the deduplicator.

        Args:
            embedding_client: Client for generating embeddings.
            threshold: Cosine similarity threshold for duplicates (0-1).
        """
        self._client = embedding_client
        self._threshold = threshold

    async def find_merge_candidates(
        self,
        texts: Sequence[str],
    ) -> list[MergeCandidate]:
        """Find pairs of texts that should be merged.

        Returns a flat list of (canonical, duplicate) pairs. Each duplicate
        appears in at most one pair. The canonical item is the one with
        the lower index (appears first in the input).

        Args:
            texts: Texts to check for duplicates.

        Returns:
            List of MergeCandidate pairs.
        """
        clusters = await find_duplicates(
            self._client,
            texts,
            threshold=self._threshold,
        )

        candidates: list[MergeCandidate] = []
        for cluster in clusters:
            # Each duplicate in the cluster should be merged into canonical
            for dup_idx in cluster.duplicate_indices:
                candidates.append(
                    MergeCandidate(
                        canonical_idx=cluster.canonical_idx,
                        duplicate_idx=dup_idx,
                        similarity=cluster.max_similarity,
                    )
                )

        return candidates

    async def deduplicate_with_ids(
        self,
        items: Sequence[tuple[str, str]],
    ) -> dict[str, str]:
        """Find duplicates and return ID remapping.

        Convenience method for graph node deduplication where items
        have associated IDs.

        Args:
            items: Sequence of (node_id, text) tuples.

        Returns:
            Dict mapping duplicate IDs to their canonical IDs.
            IDs not in the dict should be kept as-is.
        """
        if len(items) < 2:
            return {}

        texts = [text for _, text in items]
        candidates = await self.find_merge_candidates(texts)

        remap: dict[str, str] = {}
        for c in candidates:
            dup_id = items[c.duplicate_idx][0]
            canonical_id = items[c.canonical_idx][0]
            remap[dup_id] = canonical_id

        logger.info(
            "Deduplication: %d items -> %d merges (threshold=%.2f)",
            len(items),
            len(remap),
            self._threshold,
        )

        return remap
