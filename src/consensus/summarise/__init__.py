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
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import (
    format_claim,
    format_expert_response,
    format_expert_responses,
    format_graph_edge,
    format_graph_for_template,
    format_graph_node,
    format_source_reference,
    format_synthesis_for_template,
)

__all__ = [
    # Pipeline
    "PipelineContext",
    "PipelineResult",
    "SimplePipeline",
    "SynthesisPipeline",
    # Prompt rendering
    "PromptRenderer",
    # Template utilities
    "format_claim",
    "format_expert_response",
    "format_expert_responses",
    "format_graph_edge",
    "format_graph_for_template",
    "format_graph_node",
    "format_source_reference",
    "format_synthesis_for_template",
]

