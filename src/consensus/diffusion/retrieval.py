"""Retrieval implementations for Test-Time Diffusion.

Provides retrieval from the argumentation graph, raw expert responses,
or both (hybrid retrieval) for use during denoising steps.
"""

from __future__ import annotations

from typing import Sequence

from consensus.diffusion.protocols import RetrievalResult
from consensus.domain.models import ArgumentationGraph, ExpertResponse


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


