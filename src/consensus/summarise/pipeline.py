"""Synthesis pipeline: orchestrates graph extraction and synthesis via TTD.

The pipeline now uses Test-Time Diffusion (TTD) for all stages:
1. Graph extraction: TTD extracts argumentation graph from responses
2. Synthesis generation: TTD generates synthesis from graph + responses
3. Narrative generation: TTD generates cohesive narrative from synthesis
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Sequence

from consensus.config import EmbeddingConfig, LLMConfig, OutputConfig
from consensus.diffusion.runner import TTDConfig
from consensus.domain.models import (
    ArgumentationGraph,
    ExpertResponse,
    Synthesis,
)
from consensus.llm.client import LLMClient
from consensus.summarise.strategies import (
    CommitteeStrategy,
    DiffusionStrategy,
    SinglePromptStrategy,
    SynthesisStrategy,
    PipelineResult,  # Re-export from strategies or domain
)

logger = logging.getLogger(__name__)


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
    force_restart: bool = False


class SynthesisPipeline:
    """Orchestrates the full synthesis process using a selected strategy.

    Supports multiple strategies:
    - diffusion: Test-Time Diffusion (default)
    - single_prompt: Direct one-shot synthesis
    - committee: Multi-agent consensus (placeholder)
    """

    def __init__(
        self,
        llm_client: LLMClient,
        llm_config: LLMConfig,
        prompts_dir: Path | None = None,
        output_config: OutputConfig | None = None,
        ttd_config: TTDConfig | None = None,
        embedding_config: EmbeddingConfig | None = None,
        method: Literal["diffusion", "single_prompt", "committee"] = "diffusion",
        committee_n_runs: int = 1,
        committee_merge: bool = False,
        extract_graph: bool = True,
    ) -> None:
        """Initialize the pipeline.

        Args:
            llm_client: Client for LLM calls.
            llm_config: LLM configuration.
            prompts_dir: Base directory for prompts.
                For 'diffusion', defaults to prompts/diffusion/v1.
                For 'single_prompt', defaults to prompts/.
            output_config: Output path configuration.
            ttd_config: Configuration for TTD (drafts, steps, retrieval).
            embedding_config: Optional embedding config for semantic retrieval.
                If provided with Jina API key, enables embedding-based retrieval.
            method: Synthesis strategy to use.
        """
        self._llm_client = llm_client
        self._llm_config = llm_config
        self._output_config = output_config or OutputConfig()
        self._ttd_config = ttd_config or TTDConfig()
        self._embedding_config = embedding_config
        self._method = method
        self._committee_n_runs = committee_n_runs
        self._committee_merge = committee_merge

        self._strategy: SynthesisStrategy

        if method == "diffusion":
            # Default for diffusion is specific subdirectory
            p_dir = prompts_dir or Path("prompts/diffusion/v1")
            self._strategy = DiffusionStrategy(
                llm_client=llm_client,
                prompts_dir=p_dir,
                ttd_config=self._ttd_config,
                artefacts_dir=Path(self._output_config.artefacts_dir),
                embedding_config=embedding_config,
            )
        elif method == "single_prompt":
            # Default for single_prompt is root prompts dir (strategy handles subpath)
            # If user passed "prompts/diffusion/v1", we might have issues if they meant that to be root.
            # We assume prompts_dir points to where 'summarise' folder is located for single_prompt.
            # If not provided, assume 'prompts'.
            p_dir = prompts_dir
            if p_dir is None:
                # If unspecified, use project root prompts/
                # We need to find it relative to here? Or just Path("prompts")
                p_dir = Path("prompts")
            
            self._strategy = SinglePromptStrategy(
                llm_client=llm_client,
                prompts_dir=p_dir,
            )
        elif method == "committee":
            from consensus.llm.cost_tracker import CostTracker
            p_dir = prompts_dir or Path("prompts/diffusion/v1")
            self._strategy = CommitteeStrategy(
                llm_client=llm_client,
                prompts_dir=p_dir,
                artefacts_dir=Path(self._output_config.artefacts_dir),
                cost_tracker=CostTracker(model_name=getattr(llm_config, "model", "")),
                n_runs=self._committee_n_runs,
                merge_best=self._committee_merge,
                extract_graph=extract_graph,
            )
        else:
            raise ValueError(f"Unknown synthesis method: {method}")

    async def run(
        self,
        context: PipelineContext,
        responses: Sequence[ExpertResponse],
    ) -> Synthesis:
        """Run the synthesis pipeline (legacy interface).

        Args:
            context: Pipeline context with study/round/question info.
            responses: Expert responses to synthesise.

        Returns:
            The generated synthesis artefact.
        """
        result = await self.run_full(context, responses)
        return result.synthesis

    async def run_full(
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
        # Adapt PipelineContext to SynthesisContext (they match structurally)
        return await self._strategy.run(context, responses) # type: ignore[arg-type]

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
