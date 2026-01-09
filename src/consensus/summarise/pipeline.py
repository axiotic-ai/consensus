"""Synthesis pipeline: prepare -> call LLM -> validate -> emit."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from consensus.config import LLMConfig, OutputConfig
from consensus.domain.models import ExpertResponse, Synthesis, SCHEMA_VERSION
from consensus.llm.client import LLMClient
from consensus.summarise.prompts import PromptRenderer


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


class SynthesisPipeline:
    """Orchestrates the synthesis process.

    Pipeline stages:
    1. Prepare: Load expert responses and render prompt
    2. Call LLM: Generate synthesis via LLM
    3. Validate: Check traceability and structure
    4. Emit: Write immutable artefact to versioned path
    """

    def __init__(
        self,
        llm_client: LLMClient,
        llm_config: LLMConfig,
        prompt_renderer: PromptRenderer,
        output_config: OutputConfig | None = None,
    ) -> None:
        """Initialize the pipeline.

        Args:
            llm_client: Client for LLM calls.
            llm_config: LLM configuration.
            prompt_renderer: Renderer for prompt templates.
            output_config: Output path configuration.
        """
        self._llm_client = llm_client
        self._llm_config = llm_config
        self._prompt_renderer = prompt_renderer
        self._output_config = output_config or OutputConfig()

    def run(
        self,
        context: PipelineContext,
        responses: Sequence[ExpertResponse],
    ) -> Synthesis:
        """Run the full synthesis pipeline.

        Args:
            context: Pipeline context with study/round/question info.
            responses: Expert responses to synthesise.

        Returns:
            The generated synthesis artefact.

        Raises:
            ValidationError: If inputs fail validation.
            TraceabilityError: If output lacks required traceability.
        """
        # Stage 1: Prepare prompt
        prompt = self._prompt_renderer.render(
            question=context.question_text,
            responses=responses,
        )

        # Stage 2: Call LLM
        llm_response = self._llm_client.generate(prompt)

        # Stage 3: Parse and validate
        # TODO: Implement parsing of LLM response into structured Synthesis
        # TODO: Validate traceability (claim -> source_id -> quote)

        # Stage 4: Create synthesis artefact
        synthesis = Synthesis(
            schema_version=SCHEMA_VERSION,
            study_id=context.study_id,
            round_id=context.round_id,
            question_id=context.question_id,
            generated_at=datetime.now(timezone.utc),
            model=llm_response.model,
            prompt_version=self._prompt_renderer.version,
            code_version=context.code_version,
            claims=(),  # TODO: Parse from LLM response
            areas_of_agreement=(),
            areas_of_disagreement=(),
            uncertainties=(),
        )

        return synthesis

    def output_path(self, context: PipelineContext) -> Path:
        """Compute the versioned output path for a synthesis.

        Path format: artefacts/<study>/<round>/<question>/<timestamp>.yaml

        Args:
            context: Pipeline context.

        Returns:
            Path where the artefact should be written.
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return (
            Path(self._output_config.artefacts_dir)
            / context.study_id
            / context.round_id
            / context.question_id
            / f"{timestamp}.yaml"
        )

