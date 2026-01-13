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

from consensus.config import LLMConfig, OutputConfig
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

# Note: PipelineResult is defined in domain.models, but was defined in pipeline.py before.
# To avoid breaking imports for users of PipelineResult from this module, we should re-export it.
# However, in my strategies.py write, I imported it from domain.models.
# Let's check where it really is.
# In the previous file read of pipeline.py, PipelineResult was defined inside pipeline.py.
# So I should keep defining it here, or move it to models.py.
# The strategies.py import `from consensus.domain.models import PipelineResult` suggests I expected it there.
# But it wasn't there in the file read of models.py!
# This is a problem. I imported PipelineResult in strategies.py assuming it was in models.py.
# I need to fix strategies.py or define PipelineResult in models.py.
# Given I already wrote strategies.py with that import, I should MOVE PipelineResult to models.py.
# BUT, users might import it from pipeline.py.
# Strategy:
# 1. Define PipelineResult in pipeline.py (as before).
# 2. Fix strategies.py to import PipelineResult from pipeline.py (circular dependency risk).
# 3. BETTER: Move PipelineResult to domain/models.py and re-export here.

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


# Re-export PipelineResult if we move it, or define it here.
# I will define it here to match the file I read, and then I will have to fix strategies.py.
# Or I can update models.py.
# Updating models.py is cleaner for the architecture. PipelineResult is a domain object.
# I will update models.py first to include PipelineResult.
# Then I will update strategies.py to import it correctly (it already does).
# Then I will update pipeline.py to import it from models.py and re-export.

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
        method: Literal["diffusion", "single_prompt", "committee"] = "diffusion",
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
            method: Synthesis strategy to use.
        """
        self._llm_client = llm_client
        self._llm_config = llm_config
        self._output_config = output_config or OutputConfig()
        self._ttd_config = ttd_config or TTDConfig()
        self._method = method

        self._strategy: SynthesisStrategy

        if method == "diffusion":
            # Default for diffusion is specific subdirectory
            p_dir = prompts_dir or Path("prompts/diffusion/v1")
            self._strategy = DiffusionStrategy(
                llm_client=llm_client,
                prompts_dir=p_dir,
                ttd_config=self._ttd_config,
                artefacts_dir=Path(self._output_config.artefacts_dir),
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
            self._strategy = CommitteeStrategy()
        else:
            raise ValueError(f"Unknown synthesis method: {method}")

    def run(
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
        # Adapt PipelineContext to SynthesisContext (they match structurally)
        return self._strategy.run(context, responses) # type: ignore[arg-type]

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
