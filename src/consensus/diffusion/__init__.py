"""Diffusion layer: Test-Time Diffusion for iterative refinement.

Implements the TTD-DR pattern from "Deep Researcher with Test-Time Diffusion"
(arxiv.org/abs/2507.16075) adapted for Delphi synthesis.

Uses an agentic pipeline:
1. FitnessEvaluator - score draft on 6 dimensions
2. GapIdentifier - identify gaps and generate queries
3. Retriever - execute queries
4. GapResolver - synthesize retrieved content into draft

The module is generic over artefact type (ArgumentationGraph or Synthesis).
"""

from consensus.diffusion.fitness import (
    FitnessEvaluation,
    FitnessEvaluator,
    FitnessScore,
    LLMFitnessEvaluator,
    DEFAULT_SELECTION_WEIGHTS,
    weighted_select,
)
from consensus.diffusion.protocols import (
    DraftGenerator,
    GapIdentifier,
    GapResolver,
    IdentifiedGap,
    Merger,
    Retriever,
)
from consensus.diffusion.resolver import (
    LLMGapIdentifier,
    LLMGapResolver,
    PassthroughGapIdentifier,
    PassthroughGapResolver,
)
from consensus.diffusion.embedding_index import (
    EmbeddingIndex,
    SemanticDeduplicator,
)
from consensus.diffusion.retrieval import (
    HybridRetriever,
    SemanticRetriever,
)
from consensus.diffusion.runner import TTDConfig, TTDRunner
from consensus.diffusion.state import DenoiseStep, DiffusionState

__all__ = [
    # Protocols
    "DraftGenerator",
    "FitnessEvaluator",
    "GapIdentifier",
    "GapResolver",
    "Merger",
    "Retriever",
    # Data classes
    "DenoiseStep",
    "DiffusionState",
    "FitnessEvaluation",
    "FitnessScore",
    "IdentifiedGap",
    # Implementations
    "LLMFitnessEvaluator",
    "LLMGapIdentifier",
    "LLMGapResolver",
    "PassthroughGapIdentifier",
    "PassthroughGapResolver",
    # Retrievers
    "HybridRetriever",
    "SemanticRetriever",
    # Embeddings
    "EmbeddingIndex",
    "SemanticDeduplicator",
    # Runner
    "TTDConfig",
    "TTDRunner",
    # Selection
    "DEFAULT_SELECTION_WEIGHTS",
    "weighted_select",
]

