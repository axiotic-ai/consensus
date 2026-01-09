"""Diffusion layer: Test-Time Diffusion for iterative refinement.

Implements the TTD-DR pattern from "Deep Researcher with Test-Time Diffusion"
(arxiv.org/abs/2507.16075) adapted for Delphi synthesis:

- Generate N initial drafts (parallel candidates)
- Each undergoes S denoising steps with retrieval
- Merge into final artefact

The module is generic over artefact type (ArgumentationGraph or Synthesis).
"""

from consensus.diffusion.protocols import (
    Denoiser,
    DraftGenerator,
    Merger,
    Retriever,
)
from consensus.diffusion.runner import TTDRunner, TTDConfig
from consensus.diffusion.state import DenoiseStep, DiffusionState

__all__ = [
    "Denoiser",
    "DenoiseStep",
    "DiffusionState",
    "DraftGenerator",
    "Merger",
    "Retriever",
    "TTDConfig",
    "TTDRunner",
]

