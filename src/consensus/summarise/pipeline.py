"""Synthesis pipeline: orchestrates graph extraction and synthesis via TTD.

The pipeline now uses Test-Time Diffusion (TTD) for both stages:
1. Graph extraction: TTD extracts argumentation graph from responses
2. Synthesis generation: TTD generates synthesis from graph + responses
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from consensus.config import LLMConfig, OutputConfig
from consensus.diffusion.graph_tasks import (
    GraphDenoiser,
    GraphDraftGenerator,
    GraphMerger,
)
from consensus.diffusion.retrieval import HybridRetriever, ResponseOnlyRetriever
from consensus.diffusion.runner import TTDRunner, TTDConfig
from consensus.diffusion.synthesis_tasks import (
    SynthesisDenoiser,
    SynthesisDraftGenerator,
    SynthesisMerger,
)
from consensus.domain.models import (
    ArgumentationGraph,
    ExpertResponse,
    Synthesis,
    SCHEMA_VERSION,
)
from consensus.llm.client import LLMClient
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import format_expert_responses


@dataclass
class PipelineContext:
    """Context for a synthesis run.

    Attributes:
        study_id: Identifier for the study/consultation.
        round_id: Delphi round identifier.
        question_id: Question being synthesised.
        question_text: The actual question text.
        code_version: Git commit hash of the code.
    """

    study_id: str
    round_id: str
    question_id: str
    question_text: str
    code_version: str


@dataclass
class PipelineResult:
    """Result from a full pipeline run.

    Contains both the argumentation graph and final synthesis,
    supporting audit and traceability requirements.

    Attributes:
        graph: The extracted argumentation graph.
        synthesis: The final synthesis artefact.
        graph_path: Path where graph was saved (if emitted).
        synthesis_path: Path where synthesis was saved (if emitted).
    """

    graph: ArgumentationGraph
    synthesis: Synthesis
    graph_path: Path | None = None
    synthesis_path: Path | None = None


class SynthesisPipeline:
    """Orchestrates the full synthesis process using TTD.

    Pipeline stages:
    1. Graph extraction: Use TTD to extract argumentation graph
    2. Synthesis generation: Use TTD to generate synthesis from graph
    3. Validate: Check traceability and structure
    4. Emit: Write immutable artefacts to versioned paths
    """

    def __init__(
        self,
        llm_client: LLMClient,
        llm_config: LLMConfig,
        prompt_renderer: PromptRenderer,
        output_config: OutputConfig | None = None,
        ttd_config: TTDConfig | None = None,
    ) -> None:
        """Initialize the pipeline.

        Args:
            llm_client: Client for LLM calls.
            llm_config: LLM configuration.
            prompt_renderer: Renderer for prompt templates.
            output_config: Output path configuration.
            ttd_config: Configuration for TTD (drafts, steps, retrieval).
        """
        self._llm_client = llm_client
        self._llm_config = llm_config
        self._prompt_renderer = prompt_renderer
        self._output_config = output_config or OutputConfig()
        self._ttd_config = ttd_config or TTDConfig()

    def run(
        self,
        context: PipelineContext,
        responses: Sequence[ExpertResponse],
    ) -> Synthesis:
        """Run the full synthesis pipeline (legacy interface).

        For backward compatibility, returns only the Synthesis.
        Use run_full() for access to both graph and synthesis.

        Args:
            context: Pipeline context with study/round/question info.
            responses: Expert responses to synthesise.

        Returns:
            The generated synthesis artefact.

        Raises:
            ValidationError: If inputs fail validation.
            TraceabilityError: If output lacks required traceability.
        """
        result = self.run_full(context, responses)
        return result.synthesis

    def run_full(
        self,
        context: PipelineContext,
        responses: Sequence[ExpertResponse],
    ) -> PipelineResult:
        """Run the full pipeline returning both graph and synthesis.

        Args:
            context: Pipeline context with study/round/question info.
            responses: Expert responses to synthesise.

        Returns:
            PipelineResult with graph and synthesis.
        """
        # Stage 1: Extract argumentation graph via TTD
        graph = self._extract_graph(context, responses)

        # Fill in context fields
        graph = ArgumentationGraph(
            schema_version=graph.schema_version,
            study_id=context.study_id,
            round_id=context.round_id,
            question_id=context.question_id,
            generated_at=graph.generated_at,
            model=graph.model,
            prompt_version=graph.prompt_version,
            code_version=context.code_version,
            nodes=graph.nodes,
            edges=graph.edges,
        )

        # Stage 2: Generate synthesis via TTD (using graph for retrieval)
        synthesis = self._generate_synthesis(context, responses, graph)

        # Fill in context fields
        synthesis = Synthesis(
            schema_version=synthesis.schema_version,
            study_id=context.study_id,
            round_id=context.round_id,
            question_id=context.question_id,
            generated_at=synthesis.generated_at,
            model=synthesis.model,
            prompt_version=synthesis.prompt_version,
            code_version=context.code_version,
            claims=synthesis.claims,
            areas_of_agreement=synthesis.areas_of_agreement,
            areas_of_disagreement=synthesis.areas_of_disagreement,
            uncertainties=synthesis.uncertainties,
        )

        # TODO: Stage 3: Validate traceability

        return PipelineResult(graph=graph, synthesis=synthesis)

    def _extract_graph(
        self,
        context: PipelineContext,
        responses: Sequence[ExpertResponse],
    ) -> ArgumentationGraph:
        """Extract argumentation graph using TTD."""
        # Create graph-specific TTD components
        draft_generator = GraphDraftGenerator(
            llm_client=self._llm_client,
            prompt_renderer=self._prompt_renderer,
            code_version=context.code_version,
        )
        denoiser = GraphDenoiser(
            llm_client=self._llm_client,
            prompt_renderer=self._prompt_renderer,
        )
        retriever = ResponseOnlyRetriever()  # No graph yet, use responses only
        merger = GraphMerger()

        # Create and run TTD
        ttd: TTDRunner[ArgumentationGraph] = TTDRunner(
            draft_generator=draft_generator,
            denoiser=denoiser,
            retriever=retriever,
            merger=merger,
            config=self._ttd_config,
        )

        return ttd.run(
            question=context.question_text,
            responses=responses,
            graph=None,
        )

    def _generate_synthesis(
        self,
        context: PipelineContext,
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph,
    ) -> Synthesis:
        """Generate synthesis using TTD with graph for retrieval."""
        # Create synthesis-specific TTD components
        draft_generator = SynthesisDraftGenerator(
            llm_client=self._llm_client,
            prompt_renderer=self._prompt_renderer,
            code_version=context.code_version,
        )
        denoiser = SynthesisDenoiser(
            llm_client=self._llm_client,
            prompt_renderer=self._prompt_renderer,
        )
        retriever = HybridRetriever()  # Use both graph and responses
        merger = SynthesisMerger()

        # Create and run TTD
        ttd: TTDRunner[Synthesis] = TTDRunner(
            draft_generator=draft_generator,
            denoiser=denoiser,
            retriever=retriever,
            merger=merger,
            config=self._ttd_config,
        )

        return ttd.run(
            question=context.question_text,
            responses=responses,
            graph=graph,
        )

    def output_path(self, context: PipelineContext, artefact_type: str = "synthesis") -> Path:
        """Compute the versioned output path for an artefact.

        Path format: artefacts/<study>/<round>/<question>/<type>_<timestamp>.yaml

        Args:
            context: Pipeline context.
            artefact_type: Type of artefact ("synthesis" or "graph").

        Returns:
            Path where the artefact should be written.
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return (
            Path(self._output_config.artefacts_dir)
            / context.study_id
            / context.round_id
            / context.question_id
            / f"{artefact_type}_{timestamp}.yaml"
        )


class SimplePipeline:
    """Simplified single-pass pipeline without TTD.

    For cases where iterative refinement is not needed, this provides
    a lighter-weight alternative that makes a single LLM call.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        llm_config: LLMConfig,
        prompt_renderer: PromptRenderer,
        output_config: OutputConfig | None = None,
    ) -> None:
        """Initialize the simple pipeline."""
        self._llm_client = llm_client
        self._llm_config = llm_config
        self._prompt_renderer = prompt_renderer
        self._output_config = output_config or OutputConfig()

    def run(
        self,
        context: PipelineContext,
        responses: Sequence[ExpertResponse],
    ) -> Synthesis:
        """Run a single-pass synthesis.

        Args:
            context: Pipeline context.
            responses: Expert responses.

        Returns:
            Generated synthesis (single LLM call, no iteration).
        """
        # Render prompt
        prompt = self._prompt_renderer.render(
            question=context.question_text,
            responses=format_expert_responses(list(responses)),
            response_count=len(responses),
        )

        # Call LLM
        llm_response = self._llm_client.generate(prompt)

        # Create synthesis artefact
        # TODO: Parse structured output from LLM
        return Synthesis(
            schema_version=SCHEMA_VERSION,
            study_id=context.study_id,
            round_id=context.round_id,
            question_id=context.question_id,
            generated_at=datetime.now(timezone.utc),
            model=llm_response.model,
            prompt_version=self._prompt_renderer.version,
            code_version=context.code_version,
            claims=(),
            areas_of_agreement=(),
            areas_of_disagreement=(),
            uncertainties=(),
        )
