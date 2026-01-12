"""Diffusion layer: Test-Time Diffusion for iterative refinement.

Implements the TTD-DR pattern from "Deep Researcher with Test-Time Diffusion"
(arxiv.org/abs/2507.16075) adapted for Delphi synthesis:

- Generate N initial drafts (parallel candidates)
- Each undergoes S denoising steps with retrieval + fitness evaluation
- NSGA-II selection from Pareto front
- Merge into final artefact

The module is generic over artefact type (ArgumentationGraph or Synthesis).
"""

from consensus.diffusion.fitness import (
    FitnessEvaluation,
    FitnessEvaluator,
    FitnessScore,
    LLMFitnessEvaluator,
    compute_pareto_fronts,
    nsga2_select,
)
from consensus.diffusion.protocols import (
    Denoiser,
    DraftGenerator,
    Merger,
    Retriever,
)
from consensus.diffusion.runner import TTDRunner, TTDConfig
from consensus.diffusion.state import DenoiseStep, DiffusionState

__all__ = [
    "compute_pareto_fronts",
    "Denoiser",
    "DenoiseStep",
    "DiffusionState",
    "DraftGenerator",
    "FitnessEvaluation",
    "FitnessEvaluator",
    "FitnessScore",
    "LLMFitnessEvaluator",
    "Merger",
    "nsga2_select",
    "Retriever",
    "TTDConfig",
    "TTDRunner",
]

