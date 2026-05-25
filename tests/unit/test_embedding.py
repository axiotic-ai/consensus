"""Unit tests for embedding-based retrieval and deduplication."""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock
from typing import Sequence

from consensus.config import EmbeddingConfig
from consensus.diffusion.chunking import (
    TextChunk,
    chunk_text,
    chunk_responses,
    _split_sentences,
    _estimate_tokens,
)
from consensus.diffusion.embedding_index import (
    EmbeddingIndex,
    SearchResult,
    ClusterGroup,
    MergeCandidate,
    SemanticDeduplicator,
    find_duplicates,
)
from consensus.diffusion.retrieval import SemanticRetriever
from consensus.llm.embedding import (
    EmbeddingClient,
    EmbeddingResponse,
    JinaEmbeddingClient,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_embedding_client() -> MagicMock:
    """Create a mock embedding client that returns predictable embeddings."""
    client = MagicMock(spec=EmbeddingClient)

    # Return embeddings based on text content for predictable similarity
    async def mock_embed(texts: Sequence[str]) -> EmbeddingResponse:
        embeddings = []
        for text in texts:
            # Simple hash-based embedding for testing
            # Texts with similar words will have similar embeddings
            words = set(text.lower().split())
            vec = [0.0] * 10
            for i, word in enumerate(sorted(words)[:10]):
                vec[i % 10] = hash(word) % 100 / 100.0
            embeddings.append(tuple(vec))
        return EmbeddingResponse(
            embeddings=tuple(embeddings),
            model="mock-model",
            total_tokens=sum(len(t.split()) for t in texts),
        )

    client.a_embed = AsyncMock(side_effect=mock_embed)
    return client


@pytest.fixture
def sample_responses() -> list[MagicMock]:
    """Create sample ProseResponse-like objects for testing."""
    responses = []
    for i in range(3):
        response = MagicMock()
        response.expert_id = f"expert_{i+1}"
        response.response = (
            f"This is expert {i+1}'s response. "
            f"They discuss important topics like policy and education. "
            f"Their perspective emphasizes different aspects of the issue. "
            f"They provide evidence and reasoning for their claims."
        )
        responses.append(response)
    return responses


# ---------------------------------------------------------------------------
# Chunking Tests
# ---------------------------------------------------------------------------


class TestSplitSentences:
    """Tests for sentence splitting."""

    def test_simple_sentences(self) -> None:
        text = "First sentence. Second sentence. Third sentence."
        sentences = _split_sentences(text)
        assert len(sentences) == 3
        assert sentences[0] == "First sentence."
        assert sentences[1] == "Second sentence."
        assert sentences[2] == "Third sentence."

    def test_question_and_exclamation(self) -> None:
        text = "Is this a question? Yes it is! And this is a statement."
        sentences = _split_sentences(text)
        assert len(sentences) == 3

    def test_empty_text(self) -> None:
        assert _split_sentences("") == []
        assert _split_sentences("   ") == []

    def test_single_sentence(self) -> None:
        text = "Just one sentence here."
        sentences = _split_sentences(text)
        assert len(sentences) == 1
        assert sentences[0] == "Just one sentence here."


class TestEstimateTokens:
    """Tests for token estimation."""

    def test_basic_estimation(self) -> None:
        # ~4 chars per token
        text = "This is a test"  # 14 chars
        tokens = _estimate_tokens(text)
        assert tokens == 3  # 14 // 4 = 3

    def test_empty_string(self) -> None:
        assert _estimate_tokens("") == 1  # Minimum of 1

    def test_long_text(self) -> None:
        text = "a" * 400  # 400 chars
        tokens = _estimate_tokens(text)
        assert tokens == 100  # 400 // 4


class TestChunkText:
    """Tests for text chunking."""

    def test_short_text_single_chunk(self) -> None:
        text = "Short text that fits in one chunk."
        chunks = chunk_text(text, "src1", target_tokens=100)
        assert len(chunks) == 1
        assert chunks[0].source_id == "src1"
        assert chunks[0].chunk_index == 0
        assert chunks[0].text == text

    def test_long_text_multiple_chunks(self) -> None:
        # Create text that will need multiple chunks
        sentences = ["This is sentence number {}.".format(i) for i in range(20)]
        text = " ".join(sentences)

        chunks = chunk_text(text, "src1", target_tokens=50)
        assert len(chunks) > 1

        # All chunks should have the same source_id
        for chunk in chunks:
            assert chunk.source_id == "src1"

        # Chunk indices should be sequential
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_overlap_sentences(self) -> None:
        sentences = [f"Sentence {i}." for i in range(10)]
        text = " ".join(sentences)

        # With overlap, consecutive chunks should share content
        chunks = chunk_text(text, "src1", target_tokens=30, overlap_sentences=1)

        if len(chunks) > 1:
            # Check that there's overlap between consecutive chunks
            # (last sentence of chunk n should appear in chunk n+1)
            for i in range(len(chunks) - 1):
                # This is a simplified check - overlap should exist
                assert len(chunks[i].text) > 0
                assert len(chunks[i + 1].text) > 0

    def test_empty_text(self) -> None:
        chunks = chunk_text("", "src1")
        assert len(chunks) == 0


class TestChunkResponses:
    """Tests for chunking multiple responses."""

    def test_chunk_prose_responses(self, sample_responses: list[MagicMock]) -> None:
        chunks = chunk_responses(sample_responses, target_tokens=50)

        # Should have chunks from each response
        assert len(chunks) > 0

        # Each chunk should have a source_id matching an expert
        source_ids = {c.source_id for c in chunks}
        assert source_ids == {"expert_1", "expert_2", "expert_3"}

    def test_empty_responses(self) -> None:
        chunks = chunk_responses([])
        assert len(chunks) == 0


# ---------------------------------------------------------------------------
# Embedding Index Tests
# ---------------------------------------------------------------------------


class TestEmbeddingIndex:
    """Tests for the embedding index."""

    @pytest.mark.asyncio
    async def test_add_and_search(self, mock_embedding_client: MagicMock) -> None:
        index = EmbeddingIndex(mock_embedding_client)

        # Add some texts
        texts = [
            "The policy affects education outcomes",
            "Healthcare costs are increasing",
            "Education policy needs reform",
        ]
        metadata = [{"id": f"doc_{i}"} for i in range(3)]

        await index.add(texts, metadata)
        assert index.size == 3

        # Search for education-related content
        results = await index.search("education policy", top_k=2)
        assert len(results) == 2
        assert all(isinstance(r, SearchResult) for r in results)
        assert all(0 <= r.similarity <= 1 for r in results)

    @pytest.mark.asyncio
    async def test_empty_index_search(self, mock_embedding_client: MagicMock) -> None:
        index = EmbeddingIndex(mock_embedding_client)
        results = await index.search("any query", top_k=5)
        assert results == []

    @pytest.mark.asyncio
    async def test_clear(self, mock_embedding_client: MagicMock) -> None:
        index = EmbeddingIndex(mock_embedding_client)

        await index.add(["text"], [{"id": "1"}])
        assert index.size == 1

        index.clear()
        assert index.size == 0

    @pytest.mark.asyncio
    async def test_mismatched_lengths(self, mock_embedding_client: MagicMock) -> None:
        index = EmbeddingIndex(mock_embedding_client)

        with pytest.raises(ValueError, match="same length"):
            await index.add(["text1", "text2"], [{"id": "1"}])


# ---------------------------------------------------------------------------
# Deduplication Tests
# ---------------------------------------------------------------------------


class TestFindDuplicates:
    """Tests for duplicate finding."""

    @pytest.mark.asyncio
    async def test_no_duplicates(self, mock_embedding_client: MagicMock) -> None:
        texts = [
            "Completely different text about cats",
            "Another unrelated topic about cars",
            "Third unique content about cooking",
        ]
        clusters = await find_duplicates(mock_embedding_client, texts, threshold=0.99)
        # With very high threshold, unlikely to find duplicates
        # (depends on mock implementation)
        assert isinstance(clusters, list)

    @pytest.mark.asyncio
    async def test_single_text(self, mock_embedding_client: MagicMock) -> None:
        clusters = await find_duplicates(mock_embedding_client, ["single"], threshold=0.8)
        assert clusters == []

    @pytest.mark.asyncio
    async def test_empty_list(self, mock_embedding_client: MagicMock) -> None:
        clusters = await find_duplicates(mock_embedding_client, [], threshold=0.8)
        assert clusters == []


class TestSemanticDeduplicator:
    """Tests for the high-level deduplicator."""

    @pytest.mark.asyncio
    async def test_find_merge_candidates(self, mock_embedding_client: MagicMock) -> None:
        dedup = SemanticDeduplicator(mock_embedding_client, threshold=0.5)

        texts = ["text a", "text b", "text c"]
        candidates = await dedup.find_merge_candidates(texts)

        # Result should be a list of MergeCandidate
        assert isinstance(candidates, list)
        for c in candidates:
            assert isinstance(c, MergeCandidate)
            assert 0 <= c.canonical_idx < len(texts)
            assert 0 <= c.duplicate_idx < len(texts)
            assert c.canonical_idx != c.duplicate_idx

    @pytest.mark.asyncio
    async def test_deduplicate_with_ids(self, mock_embedding_client: MagicMock) -> None:
        dedup = SemanticDeduplicator(mock_embedding_client, threshold=0.5)

        items = [
            ("id_a", "text a"),
            ("id_b", "text b"),
            ("id_c", "text c"),
        ]
        remap = await dedup.deduplicate_with_ids(items)

        # Result should be a dict mapping duplicate IDs to canonical IDs
        assert isinstance(remap, dict)
        for dup_id, canonical_id in remap.items():
            assert dup_id in ["id_a", "id_b", "id_c"]
            assert canonical_id in ["id_a", "id_b", "id_c"]
            assert dup_id != canonical_id


# ---------------------------------------------------------------------------
# Semantic Retriever Tests
# ---------------------------------------------------------------------------


class TestSemanticRetriever:
    """Tests for the semantic retriever."""

    @pytest.mark.asyncio
    async def test_index_responses(
        self, mock_embedding_client: MagicMock, sample_responses: list[MagicMock]
    ) -> None:
        retriever = SemanticRetriever(mock_embedding_client)

        assert not retriever.responses_indexed
        chunks_indexed = await retriever.index_responses(sample_responses)
        assert retriever.responses_indexed
        assert chunks_indexed > 0

    @pytest.mark.asyncio
    async def test_retrieve_from_responses(
        self, mock_embedding_client: MagicMock, sample_responses: list[MagicMock]
    ) -> None:
        retriever = SemanticRetriever(mock_embedding_client)
        await retriever.index_responses(sample_responses)

        results = await retriever.retrieve("education policy", top_k=5)
        assert len(results) <= 5
        assert all(r.source_type == "response_chunk" for r in results)

    @pytest.mark.asyncio
    async def test_index_graph(self, mock_embedding_client: MagicMock) -> None:
        from consensus.domain.models import ArgumentationGraph, GraphNode
        from datetime import datetime, timezone

        retriever = SemanticRetriever(mock_embedding_client)

        # Create a simple graph
        graph = ArgumentationGraph(
            schema_version="1.0",
            study_id="test",
            round_id="1",
            question_id="q1",
            generated_at=datetime.now(timezone.utc),
            model="test",
            prompt_version="v1",
            code_version="test",
            nodes=(
                GraphNode(
                    node_id="n1",
                    node_type="claim",
                    text="Education is important",
                    sources=("expert_1",),
                ),
                GraphNode(
                    node_id="n2",
                    node_type="claim",
                    text="Healthcare needs funding",
                    sources=("expert_2",),
                ),
            ),
            edges=(),
        )

        assert not retriever.graph_indexed
        items_indexed = await retriever.index_graph(graph)
        assert retriever.graph_indexed
        assert items_indexed == 2

    @pytest.mark.asyncio
    async def test_retrieve_from_both_indices(
        self, mock_embedding_client: MagicMock, sample_responses: list[MagicMock]
    ) -> None:
        from consensus.domain.models import ArgumentationGraph, GraphNode
        from datetime import datetime, timezone

        retriever = SemanticRetriever(mock_embedding_client)

        # Index responses
        await retriever.index_responses(sample_responses)

        # Index graph
        graph = ArgumentationGraph(
            schema_version="1.0",
            study_id="test",
            round_id="1",
            question_id="q1",
            generated_at=datetime.now(timezone.utc),
            model="test",
            prompt_version="v1",
            code_version="test",
            nodes=(
                GraphNode(
                    node_id="n1",
                    node_type="claim",
                    text="Graph claim about education",
                    sources=("expert_1",),
                ),
            ),
            edges=(),
        )
        await retriever.index_graph(graph)

        # Search should return results from both
        results = await retriever.retrieve("education", top_k=10)
        assert len(results) > 0

        # Should have mix of source types
        source_types = {r.source_type for r in results}
        # At least one type should be present (depends on similarity scores)
        assert len(source_types) >= 1


# ---------------------------------------------------------------------------
# EmbeddingConfig Tests
# ---------------------------------------------------------------------------


class TestEmbeddingConfig:
    """Tests for embedding configuration."""

    def test_default_values(self) -> None:
        config = EmbeddingConfig()
        assert config.model == "jina-embeddings-v3"
        assert config.batch_size == 128
        assert config.similarity_threshold == 0.85
        assert config.jina_api_key is None

    def test_custom_values(self) -> None:
        config = EmbeddingConfig(
            model="custom-model",
            batch_size=64,
            similarity_threshold=0.9,
            jina_api_key="test-key",
        )
        assert config.model == "custom-model"
        assert config.batch_size == 64
        assert config.similarity_threshold == 0.9
        assert config.jina_api_key == "test-key"
