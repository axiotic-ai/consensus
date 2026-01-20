"""Retrieval implementations for Test-Time Diffusion.

Provides retrieval from the argumentation graph, raw expert responses,
or both (hybrid retrieval) for use during denoising steps.

Includes:
- HybridRetriever: Keyword-based (Jaccard similarity)
- SemanticRetriever: Embedding-based (cosine similarity via Jina)
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from consensus.diffusion.protocols import RetrievalResult
from consensus.domain.models import ArgumentationGraph, ExpertResponse

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Retrieves from both argumentation graph and raw responses.

    Implements a simple keyword-based retrieval. For production use,
    consider replacing with embedding-based semantic search.
    """

    def __init__(
        self,
        graph_weight: float = 0.6,
        response_weight: float = 0.4,
    ) -> None:
        """Initialize the hybrid retriever.

        Args:
            graph_weight: Weight for graph-sourced results (0-1).
            response_weight: Weight for response-sourced results (0-1).
        """
        if not (0 <= graph_weight <= 1 and 0 <= response_weight <= 1):
            raise ValueError("Weights must be between 0 and 1")

        self._graph_weight = graph_weight
        self._response_weight = response_weight

    async def retrieve(
        self,
        query: str,
        top_k: int,
        graph: ArgumentationGraph | None = None,
        responses: Sequence[ExpertResponse] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve relevant content from graph and/or responses.

        Uses simple keyword overlap scoring. Results are ranked by
        relevance score and limited to top_k.

        Args:
            query: The retrieval query.
            top_k: Maximum results to return.
            graph: Optional argumentation graph to search.
            responses: Optional raw responses to search.

        Returns:
            Ranked list of retrieval results.
        """
        results: list[RetrievalResult] = []

        # Retrieve from graph nodes
        if graph is not None:
            graph_results = self._retrieve_from_graph(query, graph)
            for r in graph_results:
                if r.relevance_score is not None:
                    r.relevance_score *= self._graph_weight
            results.extend(graph_results)

        # Retrieve from raw responses
        if responses is not None and responses:
            # Check if we have Synthesis objects (from Narrative stage)
            if hasattr(responses[0], "claims") and hasattr(responses[0], "areas_of_agreement"):
                # Handle Synthesis objects (treat claims as searchable text)
                response_results = []
                query_terms = set(query.lower().split())
                for synthesis in responses:
                    # Search claims
                    for i, claim in enumerate(synthesis.claims): # type: ignore
                        text = claim.text
                        score = self._compute_overlap_score(query_terms, text)
                        if score > 0:
                            response_results.append(
                                RetrievalResult(
                                    content=text,
                                    source_id=f"synthesis:claim_{i}",
                                    source_type="synthesis_claim",
                                    relevance_score=score,
                                )
                            )
                    # Search areas of agreement
                    for i, area in enumerate(synthesis.areas_of_agreement): # type: ignore
                        score = self._compute_overlap_score(query_terms, area)
                        if score > 0:
                            response_results.append(
                                RetrievalResult(
                                    content=area,
                                    source_id=f"synthesis:agreement_{i}",
                                    source_type="synthesis_agreement",
                                    relevance_score=score,
                                )
                            )
                    # Search areas of disagreement
                    for i, area in enumerate(synthesis.areas_of_disagreement): # type: ignore
                        score = self._compute_overlap_score(query_terms, area)
                        if score > 0:
                            response_results.append(
                                RetrievalResult(
                                    content=area,
                                    source_id=f"synthesis:disagreement_{i}",
                                    source_type="synthesis_disagreement",
                                    relevance_score=score,
                                )
                            )
                results.extend(response_results)

            # Check if we have ProseResponse-like objects (duck typing)
            elif hasattr(responses[0], "response") and not hasattr(responses[0], "claims"):
                # Handle ProseResponse objects
                response_results = []
                query_terms = set(query.lower().split())
                for response in responses:
                    # Simple chunking or full text search
                    # For now, treat the whole response as one chunk
                    text = response.response # type: ignore
                    score = self._compute_overlap_score(query_terms, text)
                    if score > 0:
                        response_results.append(
                            RetrievalResult(
                                content=text[:500] + "...", # Truncate for display/context
                                source_id=response.expert_id, # type: ignore
                                source_type="prose_response",
                                relevance_score=score,
                            )
                        )
                results.extend(response_results)
            else:
                # Handle structured ExpertResponse objects
                response_results = self._retrieve_from_responses(query, responses)
                for r in response_results:
                    if r.relevance_score is not None:
                        r.relevance_score *= self._response_weight
                results.extend(response_results)

        # Sort by relevance and return top_k
        results.sort(
            key=lambda r: r.relevance_score if r.relevance_score else 0,
            reverse=True,
        )

        return results[:top_k]

    def _retrieve_from_graph(
        self,
        query: str,
        graph: ArgumentationGraph,
    ) -> list[RetrievalResult]:
        """Retrieve relevant nodes from the argumentation graph."""
        results: list[RetrievalResult] = []
        query_terms = set(query.lower().split())

        for node in graph.nodes:
            score = self._compute_overlap_score(query_terms, node.text)
            if score > 0:
                results.append(
                    RetrievalResult(
                        content=node.text,
                        source_id=node.node_id,
                        source_type="graph_node",
                        relevance_score=score,
                    )
                )

            # Also consider evidence attached to nodes
            for evidence in node.evidence:
                ev_score = self._compute_overlap_score(query_terms, evidence.quote)
                if ev_score > 0:
                    results.append(
                        RetrievalResult(
                            content=evidence.quote,
                            source_id=f"{node.node_id}:{evidence.source_id}",
                            source_type="graph_evidence",
                            relevance_score=ev_score,
                        )
                    )

        return results

    def _retrieve_from_responses(
        self,
        query: str,
        responses: Sequence[ExpertResponse],
    ) -> list[RetrievalResult]:
        """Retrieve relevant content from raw expert responses."""
        results: list[RetrievalResult] = []
        query_terms = set(query.lower().split())

        for response in responses:
            # Search claims
            for i, claim in enumerate(response.claims):
                score = self._compute_overlap_score(query_terms, claim)
                if score > 0:
                    results.append(
                        RetrievalResult(
                            content=claim,
                            source_id=f"{response.response_id}:claim_{i}",
                            source_type="response_claim",
                            relevance_score=score,
                        )
                    )

            # Search evidence
            for i, evidence in enumerate(response.evidence):
                score = self._compute_overlap_score(query_terms, evidence)
                if score > 0:
                    results.append(
                        RetrievalResult(
                            content=evidence,
                            source_id=f"{response.response_id}:evidence_{i}",
                            source_type="response_evidence",
                            relevance_score=score,
                        )
                    )

            # Search uncertainties
            for i, uncertainty in enumerate(response.uncertainties):
                score = self._compute_overlap_score(query_terms, uncertainty)
                if score > 0:
                    results.append(
                        RetrievalResult(
                            content=uncertainty,
                            source_id=f"{response.response_id}:uncertainty_{i}",
                            source_type="response_uncertainty",
                            relevance_score=score,
                        )
                    )

        return results

    def _compute_overlap_score(self, query_terms: set[str], text: str) -> float:
        """Compute simple keyword overlap score.

        Returns Jaccard-like score between query terms and text terms.
        """
        if not text:
            return 0.0

        text_terms = set(text.lower().split())
        if not text_terms:
            return 0.0

        intersection = query_terms & text_terms
        union = query_terms | text_terms

        return len(intersection) / len(union) if union else 0.0


class GraphOnlyRetriever:
    """Retrieves only from the argumentation graph."""

    async def retrieve(
        self,
        query: str,
        top_k: int,
        graph: ArgumentationGraph | None = None,
        responses: Sequence[ExpertResponse] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve from graph only."""
        if graph is None:
            return []

        hybrid = HybridRetriever(graph_weight=1.0, response_weight=0.0)
        return hybrid._retrieve_from_graph(query, graph)[:top_k]


class ResponseOnlyRetriever:
    """Retrieves only from raw expert responses."""

    async def retrieve(
        self,
        query: str,
        top_k: int,
        graph: ArgumentationGraph | None = None,
        responses: Sequence[ExpertResponse] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve from responses only."""
        if responses is None:
            return []

        # Check for ProseResponse-like objects (duck typing)
        if responses and hasattr(responses[0], "response") and not hasattr(responses[0], "claims"):
            # Use HybridRetriever logic for prose responses directly
            # since _retrieve_from_responses expects structured ExpertResponse
            hybrid = HybridRetriever(graph_weight=0.0, response_weight=1.0)
            return await hybrid.retrieve(query, top_k, graph=None, responses=responses)

        # Check for Synthesis objects (duck typing or isinstance check)
        # Synthesis has claims but they are Claim objects, not strings
        if responses and hasattr(responses[0], "claims") and hasattr(responses[0], "areas_of_agreement"):
            hybrid = HybridRetriever(graph_weight=0.0, response_weight=1.0)
            return await hybrid.retrieve(query, top_k, graph=None, responses=responses)

        hybrid = HybridRetriever(graph_weight=0.0, response_weight=1.0)
        return hybrid._retrieve_from_responses(query, list(responses))[:top_k]


class SemanticRetriever:
    """Embedding-based semantic retrieval using Jina embeddings.

    Maintains two indices:
    - response_index: Chunked expert responses (indexed once at pipeline start)
    - graph_index: Graph nodes (indexed after graph extraction completes)

    Results from both indices are merged and ranked by cosine similarity.

    Example:
        >>> from consensus.llm.embedding import JinaEmbeddingClient
        >>> from consensus.config import EmbeddingConfig
        >>>
        >>> client = JinaEmbeddingClient(EmbeddingConfig.from_env())
        >>> retriever = SemanticRetriever(client)
        >>> await retriever.index_responses(responses)
        >>> results = await retriever.retrieve("query", top_k=10)
    """

    def __init__(
        self,
        embedding_client: Any,  # EmbeddingClient - use Any to avoid circular import
        chunk_size: int = 300,
        graph_weight: float = 0.5,
    ) -> None:
        """Initialize the semantic retriever.

        Args:
            embedding_client: Client for generating embeddings.
            chunk_size: Target token count for response chunks.
            graph_weight: Weight for graph results when merging (0-1).
                Response weight is (1 - graph_weight).
        """
        from consensus.diffusion.embedding_index import EmbeddingIndex

        self._client = embedding_client
        self._chunk_size = chunk_size
        self._graph_weight = graph_weight

        # Two separate indices
        self._response_index = EmbeddingIndex(embedding_client)
        self._graph_index = EmbeddingIndex(embedding_client)

        # Track indexed state
        self._responses_indexed = False
        self._graph_indexed = False

    @property
    def responses_indexed(self) -> bool:
        """Whether responses have been indexed."""
        return self._responses_indexed

    @property
    def graph_indexed(self) -> bool:
        """Whether the graph has been indexed."""
        return self._graph_indexed

    async def index_responses(
        self,
        responses: Sequence[Any],
    ) -> int:
        """Index expert responses with chunking.

        Clears any existing response index and rebuilds from scratch.
        Handles both ProseResponse and ExpertResponse objects.

        Args:
            responses: Expert responses to index.

        Returns:
            Number of chunks indexed.
        """
        from consensus.diffusion.chunking import chunk_responses

        self._response_index.clear()

        if not responses:
            self._responses_indexed = True
            return 0

        # Chunk responses
        chunks = chunk_responses(
            list(responses),
            target_tokens=self._chunk_size,
        )

        if not chunks:
            self._responses_indexed = True
            return 0

        # Build texts and metadata for indexing
        texts = [c.text for c in chunks]
        metadata = [
            {
                "source_id": c.source_id,
                "source_type": c.metadata.get("source_type", "response_chunk"),
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]

        await self._response_index.add(texts, metadata)
        self._responses_indexed = True

        logger.info(
            "Indexed %d response chunks from %d responses",
            len(chunks),
            len(responses),
        )

        return len(chunks)

    async def index_graph(
        self,
        graph: ArgumentationGraph,
    ) -> int:
        """Index graph nodes for retrieval.

        Clears any existing graph index and rebuilds from scratch.
        Indexes claim nodes, evidence quotes, and counterclaims.

        Args:
            graph: Argumentation graph to index.

        Returns:
            Number of nodes indexed.
        """
        self._graph_index.clear()

        if not graph.nodes:
            self._graph_indexed = True
            return 0

        texts = []
        metadata = []

        for node in graph.nodes:
            texts.append(node.text)
            metadata.append({
                "source_id": node.node_id,
                "source_type": f"graph_{node.node_type}",
                "node_type": node.node_type,
                "sources": list(node.sources),
            })

            # Also index evidence quotes attached to nodes
            for i, evidence in enumerate(node.evidence):
                texts.append(evidence.quote)
                metadata.append({
                    "source_id": f"{node.node_id}:evidence_{i}",
                    "source_type": "graph_evidence",
                    "node_id": node.node_id,
                    "evidence_source": evidence.source_id,
                })

        await self._graph_index.add(texts, metadata)
        self._graph_indexed = True

        logger.info(
            "Indexed %d items from graph (%d nodes)",
            len(texts),
            len(graph.nodes),
        )

        return len(texts)

    async def retrieve(
        self,
        query: str,
        top_k: int,
        graph: ArgumentationGraph | None = None,
        responses: Sequence[ExpertResponse] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve semantically similar content.

        Searches whichever indices are populated. If both are populated,
        results are merged with weighting.

        Note: The graph and responses parameters are accepted for protocol
        compatibility but are ignored - use index_responses() and index_graph()
        to populate the indices before calling retrieve().

        Args:
            query: The retrieval query.
            top_k: Maximum results to return.
            graph: Ignored (for protocol compatibility).
            responses: Ignored (for protocol compatibility).

        Returns:
            Ranked list of retrieval results.
        """
        results: list[RetrievalResult] = []

        # Search response index
        if self._responses_indexed and self._response_index.size > 0:
            response_results = await self._response_index.search(query, top_k)
            response_weight = 1.0 - self._graph_weight if self._graph_indexed else 1.0

            for r in response_results:
                results.append(
                    RetrievalResult(
                        content=r.content,
                        source_id=r.metadata.get("source_id", "unknown"),
                        source_type=r.metadata.get("source_type", "response_chunk"),
                        relevance_score=r.similarity * response_weight,
                    )
                )

        # Search graph index
        if self._graph_indexed and self._graph_index.size > 0:
            graph_results = await self._graph_index.search(query, top_k)
            graph_weight = self._graph_weight if self._responses_indexed else 1.0

            for r in graph_results:
                results.append(
                    RetrievalResult(
                        content=r.content,
                        source_id=r.metadata.get("source_id", "unknown"),
                        source_type=r.metadata.get("source_type", "graph_node"),
                        relevance_score=r.similarity * graph_weight,
                    )
                )

        # Sort by relevance and return top_k
        results.sort(
            key=lambda r: r.relevance_score if r.relevance_score else 0,
            reverse=True,
        )

        return results[:top_k]