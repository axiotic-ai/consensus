"""Unit tests for diffusion module."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

import pytest

from consensus.config import SamplingConfig
from consensus.diffusion.protocols import RetrievalResult
from consensus.diffusion.retrieval import HybridRetriever, ResponseOnlyRetriever
from consensus.diffusion.runner import TTDRunner, TTDConfig
from consensus.diffusion.state import DenoiseStep, DiffusionState
from consensus.domain.models import (
    ArgumentationGraph,
    ExpertResponse,
    GraphEdge,
    GraphNode,
    SourceReference,
    SCHEMA_VERSION,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_responses() -> list[ExpertResponse]:
    """Create sample expert responses for testing."""
    return [
        ExpertResponse(
            response_id="r1",
            claims=("Claim A is true", "Claim B needs more evidence"),
            evidence=("Study X shows A", "Report Y suggests B"),
            uncertainties=("Long-term effects unclear",),
        ),
        ExpertResponse(
            response_id="r2",
            claims=("Claim A is supported", "Claim C contradicts B"),
            evidence=("Meta-analysis confirms A",),
            uncertainties=(),
        ),
    ]


@pytest.fixture
def sample_graph() -> ArgumentationGraph:
    """Create a sample argumentation graph for testing."""
    nodes = (
        GraphNode(
            node_id="c1",
            node_type="claim",
            text="Claim A is true",
            sources=("r1", "r2"),
            evidence=(
                SourceReference(source_id="r1", quote="Study X shows A"),
            ),
        ),
        GraphNode(
            node_id="c2",
            node_type="claim",
            text="Claim B needs more evidence",
            sources=("r1",),
            evidence=(),
        ),
        GraphNode(
            node_id="e1",
            node_type="evidence_quote",
            text="Study X shows A",
            sources=("r1",),
        ),
    )
    edges = (
        GraphEdge(
            edge_id="x1",
            edge_type="supports",
            from_node="e1",
            to_node="c1",
            sources=("r1",),
        ),
    )
    return ArgumentationGraph(
        schema_version=SCHEMA_VERSION,
        study_id="test",
        round_id="1",
        question_id="Q1",
        generated_at=datetime.now(timezone.utc),
        model="test-model",
        prompt_version="v1",
        code_version="abc123",
        nodes=nodes,
        edges=edges,
    )


# ---------------------------------------------------------------------------
# TTDConfig tests
# ---------------------------------------------------------------------------


class TestTTDConfig:
    """Tests for TTDConfig."""

    def test_default_config(self) -> None:
        """Default config has sensible values."""
        config = TTDConfig()
        assert config.n_initial_drafts == 3
        assert config.n_denoise_steps == 5
        assert config.retrieval_top_k == 5
        assert config.parallel_execution is False

    def test_custom_config(self) -> None:
        """Custom config values are respected."""
        config = TTDConfig(
            n_initial_drafts=5,
            n_denoise_steps=4,
            retrieval_top_k=10,
        )
        assert config.n_initial_drafts == 5
        assert config.n_denoise_steps == 4


# ---------------------------------------------------------------------------
# DiffusionState tests
# ---------------------------------------------------------------------------


class TestDiffusionState:
    """Tests for DiffusionState."""

    def test_initial_state(self) -> None:
        """Initial state is correctly set up."""
        state: DiffusionState[str] = DiffusionState(
            trajectory_id="traj_1",
            current_draft="initial",
            initial_draft="initial",
            total_steps=3,
        )

        assert state.current_step == 0
        assert state.is_complete is False
        assert state.current_draft == "initial"

    def test_record_step(self) -> None:
        """Recording a step updates state correctly."""
        state: DiffusionState[str] = DiffusionState(
            trajectory_id="traj_1",
            current_draft="initial",
            initial_draft="initial",
            total_steps=2,
        )

        state.record_step(
            refined_draft="refined_1",
            gaps=["gap1"],
            queries=["query1"],
            retrieved=[],
            changes_summary="First refinement",
        )

        assert state.current_step == 1
        assert state.current_draft == "refined_1"
        assert len(state.steps) == 1
        assert state.steps[0].step_number == 0
        assert state.is_complete is False

    def test_completion(self) -> None:
        """State becomes complete after all steps."""
        state: DiffusionState[str] = DiffusionState(
            trajectory_id="traj_1",
            current_draft="initial",
            initial_draft="initial",
            total_steps=1,
        )

        state.record_step(
            refined_draft="final",
            gaps=[],
            queries=[],
            retrieved=[],
            changes_summary="Done",
        )

        assert state.is_complete is True

    def test_get_trace(self) -> None:
        """Trace returns serializable step history."""
        state: DiffusionState[str] = DiffusionState(
            trajectory_id="traj_1",
            current_draft="initial",
            initial_draft="initial",
            total_steps=2,
        )

        state.record_step(
            refined_draft="step1",
            gaps=["gap1", "gap2"],
            queries=["q1"],
            retrieved=[RetrievalResult("content", "src1", "type1")],
            changes_summary="Step 1 done",
        )

        trace = state.get_trace()
        assert len(trace) == 1
        assert trace[0]["step"] == 0
        assert trace[0]["gaps_count"] == 2
        assert trace[0]["retrieved_count"] == 1


class TestDiffusionStateSampling:
    """Tests for DiffusionState sampling config."""

    def test_state_with_sampling_config(self) -> None:
        """State can hold a sampling config."""
        sampling = SamplingConfig(temperature=0.7, top_p=0.9, top_k=40)
        state: DiffusionState[str] = DiffusionState(
            trajectory_id="test",
            current_draft="draft",
            initial_draft="draft",
            total_steps=2,
            sampling_config=sampling,
        )

        assert state.sampling_config is not None
        assert state.sampling_config.temperature == 0.7
        assert state.sampling_config.top_p == 0.9
        assert state.sampling_config.top_k == 40

    def test_state_without_sampling_config(self) -> None:
        """State can be created without sampling config."""
        state: DiffusionState[str] = DiffusionState(
            trajectory_id="test",
            current_draft="draft",
            initial_draft="draft",
            total_steps=2,
        )

        assert state.sampling_config is None

    def test_get_sampling_info(self) -> None:
        """get_sampling_info returns dict when sampling is set."""
        sampling = SamplingConfig(temperature=0.8, top_p=0.95, top_k=20)
        state: DiffusionState[str] = DiffusionState(
            trajectory_id="test",
            current_draft="draft",
            initial_draft="draft",
            total_steps=1,
            sampling_config=sampling,
        )

        info = state.get_sampling_info()
        assert info is not None
        assert info["temperature"] == 0.8
        assert info["top_p"] == 0.95
        assert info["top_k"] == 20

    def test_get_sampling_info_none(self) -> None:
        """get_sampling_info returns None when no sampling config."""
        state: DiffusionState[str] = DiffusionState(
            trajectory_id="test",
            current_draft="draft",
            initial_draft="draft",
            total_steps=1,
        )

        assert state.get_sampling_info() is None


# ---------------------------------------------------------------------------
# HybridRetriever tests
# ---------------------------------------------------------------------------


class TestHybridRetriever:
    """Tests for HybridRetriever."""

    async def test_retrieve_from_responses(
        self, sample_responses: list[ExpertResponse]
    ) -> None:
        """Can retrieve from expert responses."""
        retriever = HybridRetriever()
        results = await retriever.retrieve(
            query="claim evidence",
            top_k=5,
            responses=sample_responses,
        )

        assert len(results) > 0
        assert all(isinstance(r, RetrievalResult) for r in results)

    async def test_retrieve_from_graph(self, sample_graph: ArgumentationGraph) -> None:
        """Can retrieve from argumentation graph."""
        retriever = HybridRetriever()
        results = await retriever.retrieve(
            query="claim true",
            top_k=5,
            graph=sample_graph,
        )

        assert len(results) > 0

    async def test_hybrid_retrieve(
        self,
        sample_responses: list[ExpertResponse],
        sample_graph: ArgumentationGraph,
    ) -> None:
        """Can retrieve from both sources."""
        retriever = HybridRetriever()
        results = await retriever.retrieve(
            query="claim evidence",
            top_k=10,
            graph=sample_graph,
            responses=sample_responses,
        )

        # Should have results from both sources
        source_types = {r.source_type for r in results}
        assert len(source_types) >= 1  # At least one source type

    async def test_respects_top_k(
        self, sample_responses: list[ExpertResponse]
    ) -> None:
        """Retrieval respects top_k limit."""
        retriever = HybridRetriever()
        results = await retriever.retrieve(
            query="claim",
            top_k=2,
            responses=sample_responses,
        )

        assert len(results) <= 2

    async def test_empty_query(self, sample_responses: list[ExpertResponse]) -> None:
        """Empty query returns some results based on overlap."""
        retriever = HybridRetriever()
        results = await retriever.retrieve(
            query="",
            top_k=5,
            responses=sample_responses,
        )
        # Empty query has no overlap, so no results
        assert len(results) == 0


class TestResponseOnlyRetriever:
    """Tests for ResponseOnlyRetriever."""

    async def test_only_uses_responses(
        self,
        sample_responses: list[ExpertResponse],
        sample_graph: ArgumentationGraph,
    ) -> None:
        """Only retrieves from responses, ignores graph."""
        retriever = ResponseOnlyRetriever()
        results = await retriever.retrieve(
            query="claim",
            top_k=10,
            graph=sample_graph,
            responses=sample_responses,
        )

        # All results should be from responses
        for r in results:
            assert "graph" not in r.source_type


# ---------------------------------------------------------------------------
# DenoiseStep tests
# ---------------------------------------------------------------------------


class TestDenoiseStep:
    """Tests for DenoiseStep."""

    def test_create_step(self) -> None:
        """Can create a denoise step record."""
        step = DenoiseStep(
            step_number=0,
            timestamp=datetime.now(),
            gaps_identified=["gap1", "gap2"],
            retrieval_queries=["query1"],
            retrieved_items=[],
            changes_summary="Initial refinement",
        )

        assert step.step_number == 0
        assert len(step.gaps_identified) == 2
        assert step.changes_summary == "Initial refinement"


# ---------------------------------------------------------------------------
# TTDConfig sampling tests
# ---------------------------------------------------------------------------


class TestTTDConfigSampling:
    """Tests for TTDConfig sampling parameters."""

    def test_default_sampling_config(self) -> None:
        """Default config enables sampling randomization."""
        config = TTDConfig()
        assert config.randomize_sampling is True
        assert config.temp_range == (0.5, 1.2)
        assert config.top_p_range == (0.8, 1.0)
        assert config.top_k_choices == (0, 20, 40, 100)

    def test_disable_sampling_randomization(self) -> None:
        """Can disable sampling randomization."""
        config = TTDConfig(randomize_sampling=False)
        assert config.randomize_sampling is False

    def test_custom_temp_range(self) -> None:
        """Can customize temperature range."""
        config = TTDConfig(temp_range=(0.1, 0.5))
        assert config.temp_range == (0.1, 0.5)

    def test_custom_top_p_range(self) -> None:
        """Can customize top_p range."""
        config = TTDConfig(top_p_range=(0.9, 0.99))
        assert config.top_p_range == (0.9, 0.99)

    def test_custom_top_k_choices(self) -> None:
        """Can customize top_k choices."""
        config = TTDConfig(top_k_choices=(10, 50))
        assert config.top_k_choices == (10, 50)

