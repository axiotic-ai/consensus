"""Unit tests for synthesis strategies."""

import asyncio
import unittest
from unittest.mock import MagicMock, AsyncMock, patch
from pathlib import Path
from dataclasses import dataclass
from typing import Sequence

from consensus.domain.models import ExpertResponse, Synthesis, ArgumentationGraph, PipelineResult
from consensus.summarise.pipeline import SynthesisPipeline, PipelineContext
from consensus.summarise.strategies import SinglePromptStrategy, DiffusionStrategy, CommitteeStrategy
from consensus.config import LLMConfig, OutputConfig
from consensus.llm.client import LLMClient
from consensus.llm.client import LLMResponse

@dataclass
class MockResponse:
    content: str
    model: str = "test-model"

class TestStrategies(unittest.TestCase):
    def setUp(self):
        self.mock_client = MagicMock(spec=LLMClient)
        self.mock_config = MagicMock(spec=LLMConfig)
        self.output_config = OutputConfig(artefacts_dir="/tmp/test_artefacts")
        
        self.context = PipelineContext(
            study_id="test_study",
            round_id="1",
            question_id="q1",
            question_text="What is the meaning of life?",
            code_version="test_hash",
        )
        
        self.responses = [
            ExpertResponse(
                response_id="expert_1",
                claims=("Claim A",),
                evidence=("Evidence A",),
            )
        ]

    def test_single_prompt_strategy_parsing(self):
        """Test that SinglePromptStrategy correctly parses XML output."""
        
        xml_content = """
        <synthesis>
          <narrative>
            This is a summary.
          </narrative>
          <claims>
            <claim id="claim_1">
              <text>Claim 1 Text</text>
              <agreement_level>majority</agreement_level>
              <sources>
                <source id="expert_1">Quote 1</source>
              </sources>
            </claim>
          </claims>
          <areas_of_agreement>
            <area>Agreement 1</area>
          </areas_of_agreement>
          <areas_of_disagreement>
            <area>Disagreement 1</area>
          </areas_of_disagreement>
          <uncertainties>
            <uncertainty>Uncertainty 1</uncertainty>
          </uncertainties>
        </synthesis>
        """
        
        self.mock_client.a_generate = AsyncMock(return_value=LLMResponse(
            content=xml_content,
            model="test-model",
            prompt_tokens=50,
            completion_tokens=50
        ))
        
        # Initialize strategy directly
        strategy = SinglePromptStrategy(
            llm_client=self.mock_client,
            prompts_dir=Path("prompts"),
        )
        
        # Run strategy (async)
        result = asyncio.run(strategy.run(self.context, self.responses))
        
        # Verify result
        self.assertIsInstance(result, PipelineResult)
        self.assertIsInstance(result.synthesis, Synthesis)
        self.assertEqual(result.synthesis.narrative, "This is a summary.")
        self.assertEqual(len(result.synthesis.claims), 1)
        self.assertEqual(result.synthesis.claims[0].text, "Claim 1 Text")
        self.assertEqual(result.synthesis.claims[0].agreement_level, "majority")
        
        # Verify graph is empty
        self.assertEqual(len(result.graph.nodes), 0)

    def test_pipeline_strategy_selection(self):
        """Test that SynthesisPipeline selects the correct strategy."""
        
        # Test default (Diffusion)
        pipeline = SynthesisPipeline(
            llm_client=self.mock_client,
            llm_config=self.mock_config,
            output_config=self.output_config,
            method="diffusion"
        )
        self.assertIsInstance(pipeline._strategy, DiffusionStrategy)
        
        # Test Single Prompt
        pipeline = SynthesisPipeline(
            llm_client=self.mock_client,
            llm_config=self.mock_config,
            output_config=self.output_config,
            method="single_prompt"
        )
        self.assertIsInstance(pipeline._strategy, SinglePromptStrategy)
        
        # Test Committee
        pipeline = SynthesisPipeline(
            llm_client=self.mock_client,
            llm_config=self.mock_config,
            output_config=self.output_config,
            method="committee"
        )
        self.assertIsInstance(pipeline._strategy, CommitteeStrategy)

    def test_committee_instantiation(self):
        """Test that Committee strategy can be instantiated via pipeline."""
        pipeline = SynthesisPipeline(
            llm_client=self.mock_client,
            llm_config=self.mock_config,
            output_config=self.output_config,
            method="committee"
        )
        from consensus.summarise.strategies import CommitteeStrategy
        self.assertIsInstance(pipeline._strategy, CommitteeStrategy)

if __name__ == "__main__":
    unittest.main()

