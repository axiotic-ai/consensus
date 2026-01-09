"""Summarise layer: orchestration logic for synthesis pipeline.

The pipeline now uses Test-Time Diffusion (TTD) for iterative refinement:
1. Extract argumentation graph via TTD
2. Generate synthesis via TTD (using graph for retrieval)
3. Validate traceability
4. Emit immutable artefacts

The LLM acts as a synthesis layer, not an adjudicator:
- No novel claims
- No policy recommendations
- Preserve dissent as a first-class artefact
"""

from consensus.summarise.pipeline import (
    PipelineContext,
    PipelineResult,
    SimplePipeline,
    SynthesisPipeline,
)

__all__ = [
    "PipelineContext",
    "PipelineResult",
    "SimplePipeline",
    "SynthesisPipeline",
]

