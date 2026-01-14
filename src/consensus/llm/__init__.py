"""LLM layer: provider-agnostic client interface and adapters.

Uses OpenRouter as the primary gateway for multiple providers.
"""

from consensus.llm.client import LLMClient
from consensus.llm.openrouter import OpenRouterClient

__all__ = ["LLMClient", "OpenRouterClient"]



