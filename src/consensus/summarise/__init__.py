"""Summarise layer: orchestration logic for synthesis pipeline.

Pipeline stages: prepare -> call LLM -> validate -> emit

The LLM acts as a synthesis layer, not an adjudicator:
- No novel claims
- No policy recommendations
- Preserve dissent as a first-class artefact
"""

from consensus.summarise.pipeline import SynthesisPipeline

__all__ = ["SynthesisPipeline"]

