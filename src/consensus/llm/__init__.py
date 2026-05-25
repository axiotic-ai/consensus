"""LLM layer: provider-agnostic client interface and adapters.

Uses OpenRouter as the primary gateway for multiple providers.
Includes embedding client for semantic search and deduplication.
"""

from consensus.llm.client import LLMClient
from consensus.llm.cost_tracker import BudgetExceeded, CostTracker, estimate_pipeline_calls
from consensus.llm.embedding import EmbeddingClient, EmbeddingResponse, JinaEmbeddingClient
from consensus.llm.openrouter import OpenRouterClient

__all__ = [
    "BudgetExceeded",
    "CostTracker",
    "EmbeddingClient",
    "EmbeddingResponse",
    "JinaEmbeddingClient",
    "LLMClient",
    "OpenRouterClient",
    "estimate_pipeline_calls",
]



