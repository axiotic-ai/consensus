"""Unit tests for the Committee strategy.

Tests cover:
- Model serialisation/deserialisation
- Persona constraint validation
- Round 1/2 JSON parsing (happy path + malformed)
- Strategy smoke test (mock LLM client)
"""

from __future__ import annotations

import asyncio
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

from consensus.domain.models import (
    ArgumentationGraph,
    Claim,
    ExpertResponse,
    PipelineResult,
    SCHEMA_VERSION,
    SourceReference,
    Synthesis,
)
from consensus.llm.client import LLMClient, LLMResponse
from consensus.llm.cost_tracker import CostTracker
from consensus.summarise.committee.models import (
    AgentClaim,
    CrossReviewResult,
    DeliberationRecord,
    PersonaConfig,
    claim_to_dict,
    claims_to_json,
    deliberation_to_json,
    dict_to_claim,
    dict_to_review,
    review_to_dict,
    reviews_to_json,
)
from consensus.summarise.committee.personas import (
    COMPLETENESS_PERSONA,
    DEFAULT_PERSONAS,
    EXTENDED_PERSONAS,
    FAITHFULNESS_PERSONA,
    TENSION_PERSONA,
    get_personas,
)


# ---------------------------------------------------------------------------
# Model Serialisation Tests
# ---------------------------------------------------------------------------


class TestModelSerialisation(unittest.TestCase):
    """Test JSON serialisation/deserialisation of committee models."""

    def test_claim_roundtrip(self):
        claim = AgentClaim(
            claim_id="F-001",
            agent="faithfulness",
            text="Expert A supports X",
            evidence=(
                SourceReference(source_id="expert_01", quote="I support X"),
            ),
            confidence="high",
            dimension="faithfulness",
        )
        d = claim_to_dict(claim)
        restored = dict_to_claim(d)
        self.assertEqual(restored.claim_id, "F-001")
        self.assertEqual(restored.agent, "faithfulness")
        self.assertEqual(restored.text, "Expert A supports X")
        self.assertEqual(restored.confidence, "high")
        self.assertEqual(len(restored.evidence), 1)
        self.assertEqual(restored.evidence[0].source_id, "expert_01")

    def test_claim_json_serialisation(self):
        claims = (
            AgentClaim(claim_id="F-001", agent="f", text="claim 1"),
            AgentClaim(claim_id="F-002", agent="f", text="claim 2"),
        )
        json_str = claims_to_json(claims)
        parsed = json.loads(json_str)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["id"], "F-001")

    def test_review_roundtrip(self):
        review = CrossReviewResult(
            reviewer="completeness",
            target_claim_id="F-001",
            verdict="challenge",
            reasoning="Misquoted",
            counter_evidence=(
                SourceReference(source_id="expert_02", quote="Actually Y"),
            ),
            revised_claim=None,
        )
        d = review_to_dict(review)
        restored = dict_to_review(d)
        self.assertEqual(restored.target_claim_id, "F-001")
        self.assertEqual(restored.verdict, "challenge")
        self.assertEqual(restored.reasoning, "Misquoted")
        self.assertEqual(len(restored.counter_evidence), 1)

    def test_review_with_revision(self):
        review = CrossReviewResult(
            reviewer="tension",
            target_claim_id="C-002",
            verdict="refine",
            reasoning="Needs nuance",
            revised_claim="Revised claim text",
        )
        d = review_to_dict(review)
        self.assertEqual(d["revised_claim"], "Revised claim text")
        restored = dict_to_review(d)
        self.assertEqual(restored.revised_claim, "Revised claim text")

    def test_invalid_verdict_defaults_to_agree(self):
        d = {"target_claim_id": "X-001", "verdict": "banana", "reasoning": ""}
        restored = dict_to_review(d)
        self.assertEqual(restored.verdict, "agree")

    def test_deliberation_json(self):
        record = DeliberationRecord(
            round_1_claims={
                "faithfulness": (
                    AgentClaim(claim_id="F-001", agent="faithfulness", text="c1"),
                ),
            },
            round_2_reviews={
                "completeness": (
                    CrossReviewResult(
                        reviewer="completeness",
                        target_claim_id="F-001",
                        verdict="agree",
                        reasoning="confirmed",
                    ),
                ),
            },
        )
        json_str = deliberation_to_json(record)
        parsed = json.loads(json_str)
        self.assertIn("round_1", parsed)
        self.assertIn("round_2", parsed)
        self.assertEqual(len(parsed["round_1"]["faithfulness"]), 1)

    def test_dict_to_claim_missing_fields(self):
        """Gracefully handle minimal dict."""
        d = {"text": "minimal claim"}
        claim = dict_to_claim(d, agent="test")
        self.assertEqual(claim.text, "minimal claim")
        self.assertEqual(claim.agent, "test")
        self.assertEqual(claim.claim_id, "UNK-000")


# ---------------------------------------------------------------------------
# Persona Constraint Tests
# ---------------------------------------------------------------------------


class TestPersonaConstraints(unittest.TestCase):
    """Test persona definitions have required constraints."""

    def test_each_persona_has_negative_constraints(self):
        for persona in DEFAULT_PERSONAS:
            self.assertGreaterEqual(
                len(persona.negative_constraints),
                1,
                f"Persona {persona.name} must have ≥1 CANNOT constraint",
            )

    def test_each_persona_has_cannot_keyword(self):
        for persona in DEFAULT_PERSONAS:
            for constraint in persona.negative_constraints:
                self.assertIn(
                    "CANNOT",
                    constraint,
                    f"Constraint in {persona.name} must contain 'CANNOT'",
                )

    def test_extended_personas_have_constraints(self):
        for persona in EXTENDED_PERSONAS:
            self.assertGreaterEqual(
                len(persona.negative_constraints), 1,
                f"Extended persona {persona.name} must have ≥1 CANNOT constraint",
            )

    def test_get_personas_3(self):
        personas = get_personas(3)
        self.assertEqual(len(personas), 3)
        names = {p.name for p in personas}
        self.assertEqual(names, {"faithfulness", "completeness", "tension"})

    def test_get_personas_5(self):
        personas = get_personas(5)
        self.assertEqual(len(personas), 5)

    def test_get_personas_invalid(self):
        with self.assertRaises(ValueError):
            get_personas(4)

    def test_persona_initials_unique(self):
        initials = [p.initial for p in DEFAULT_PERSONAS]
        self.assertEqual(len(initials), len(set(initials)))

    def test_faithfulness_cannot_evaluate_completeness(self):
        constraints_text = " ".join(FAITHFULNESS_PERSONA.negative_constraints)
        self.assertIn("completeness", constraints_text.lower())

    def test_completeness_cannot_evaluate_faithfulness(self):
        constraints_text = " ".join(COMPLETENESS_PERSONA.negative_constraints)
        self.assertIn("faithfulness", constraints_text.lower())


# ---------------------------------------------------------------------------
# Round 1/2 JSON Parsing Tests
# ---------------------------------------------------------------------------


class TestRoundParsing(unittest.TestCase):
    """Test JSON parsing for round outputs."""

    def test_round1_happy_path(self):
        """Parse a well-formed Round 1 JSON response."""
        raw = {
            "agent": "faithfulness",
            "claims": [
                {
                    "id": "F-001",
                    "text": "Expert A claims X",
                    "evidence": [
                        {"expert_id": "expert_01", "quote": "I claim X"}
                    ],
                    "confidence": "high",
                    "dimension": "faithfulness",
                }
            ],
            "flags": [],
        }
        claims = [dict_to_claim(c, agent="faithfulness") for c in raw["claims"]]
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].claim_id, "F-001")
        self.assertEqual(claims[0].evidence[0].source_id, "expert_01")

    def test_round1_malformed_json(self):
        """dict_to_claim handles missing fields gracefully."""
        raw_claims = [{"text": "bare claim"}]
        claims = [dict_to_claim(c, agent="test") for c in raw_claims]
        self.assertEqual(claims[0].claim_id, "UNK-000")
        self.assertEqual(claims[0].text, "bare claim")
        self.assertEqual(claims[0].evidence, ())

    def test_round2_happy_path(self):
        """Parse a well-formed Round 2 JSON response."""
        raw = {
            "agent": "completeness",
            "reviews": [
                {
                    "target_claim_id": "F-001",
                    "verdict": "challenge",
                    "reasoning": "Misquoted source",
                    "evidence": [
                        {"expert_id": "expert_02", "quote": "Actually Y"}
                    ],
                    "revised_claim": None,
                }
            ],
        }
        reviews = [dict_to_review(r, reviewer="completeness") for r in raw["reviews"]]
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0].verdict, "challenge")
        self.assertEqual(reviews[0].target_claim_id, "F-001")

    def test_round2_malformed_verdict(self):
        """Invalid verdict defaults to agree."""
        raw = {"target_claim_id": "X-001", "verdict": "invalid", "reasoning": ""}
        review = dict_to_review(raw)
        self.assertEqual(review.verdict, "agree")


# ---------------------------------------------------------------------------
# Strategy Smoke Test (mocked LLM)
# ---------------------------------------------------------------------------


class MockLLMClient(LLMClient):
    """Mock LLM client that returns pre-configured responses."""

    def __init__(self):
        self._call_count = 0
        self._responses: list[str] = []

    def set_responses(self, responses: list[str]):
        self._responses = responses
        self._call_count = 0

    async def a_generate(self, prompt, sampling=None):
        idx = min(self._call_count, len(self._responses) - 1)
        content = self._responses[idx] if self._responses else "{}"
        self._call_count += 1
        return LLMResponse(
            content=content,
            model="mock-model",
            prompt_tokens=100,
            completion_tokens=50,
        )


class TestCommitteeStrategySmokeTest(unittest.TestCase):
    """Smoke test CommitteeStrategy with a mock LLM client."""

    def setUp(self):
        self.mock_client = MockLLMClient()
        self.prompts_dir = Path(__file__).parent.parent.parent / "prompts" / "diffusion" / "v1"
        self.responses = [
            ExpertResponse(
                response_id="expert_01",
                claims=("AI improves education",),
                evidence=("Studies show 20% improvement",),
            ),
            ExpertResponse(
                response_id="expert_02",
                claims=("AI risks include bias",),
                evidence=("Bias has been documented",),
            ),
        ]

    def _make_round1_response(self, agent: str, initial: str) -> str:
        return json.dumps({
            "agent": agent,
            "claims": [
                {
                    "id": f"{initial}-001",
                    "text": f"Test claim from {agent}",
                    "evidence": [{"expert_id": "expert_01", "quote": "AI improves education"}],
                    "confidence": "high",
                    "dimension": agent,
                }
            ],
            "flags": [],
        })

    def _make_round2_response(self, agent: str) -> str:
        return json.dumps({
            "agent": agent,
            "reviews": [
                {
                    "target_claim_id": "F-001",
                    "verdict": "agree",
                    "reasoning": "Confirmed",
                    "evidence": [],
                    "revised_claim": None,
                }
            ],
            "self_corrections": [],
        })

    def _make_aggregator_response(self) -> str:
        return """<synthesis>
  <claims>
    <claim id="C1" agreement="majority">
      <text>AI improves education but risks bias</text>
      <sources>
        <source expert_id="expert_01">
          <quote>AI improves education</quote>
        </source>
      </sources>
      <counterarguments>
        <counterargument>Bias concerns from expert_02</counterargument>
      </counterarguments>
    </claim>
  </claims>
  <areas_of_agreement>
    <area>AI has educational potential</area>
  </areas_of_agreement>
  <areas_of_disagreement>
    <area>Risk assessment</area>
  </areas_of_disagreement>
  <uncertainties>
    <uncertainty>Long-term effects unknown</uncertainty>
  </uncertainties>
  <narrative>Experts broadly agree that AI improves education [C1], though bias risks remain a concern.</narrative>
</synthesis>"""

    def _make_quote_resolve_response(self) -> str:
        return '<quotes><claim id="C1"><source id="expert_01"><quote>AI improves education</quote></source></claim></quotes>'

    def test_committee_strategy_smoke(self):
        """Full smoke test: strategy runs and returns PipelineResult."""
        # Set up mock responses: 3 R1 + 3 R2 + 1 agg + 1 quote resolve
        self.mock_client.set_responses([
            self._make_round1_response("faithfulness", "F"),
            self._make_round1_response("completeness", "C"),
            self._make_round1_response("tension", "T"),
            self._make_round2_response("faithfulness"),
            self._make_round2_response("completeness"),
            self._make_round2_response("tension"),
            self._make_aggregator_response(),
            self._make_quote_resolve_response(),
        ])

        from consensus.summarise.strategies import CommitteeStrategy, SynthesisContext

        # prompts_dir should be the diffusion/v1 dir (matching pipeline default)
        # but committee templates are at prompts/committee/ (sibling to diffusion/)
        prompts_root = self.prompts_dir.parent.parent  # prompts/
        committee_prompts = prompts_root / "committee"
        if not committee_prompts.exists():
            self.skipTest("Committee prompts not found")

        strategy = CommitteeStrategy(n_runs=1,
            num_agents=3,
            llm_client=self.mock_client,
            prompts_dir=self.prompts_dir,  # prompts/diffusion/v1
            artefacts_dir=Path("/tmp/committee_test"),
            extract_graph=False,  # Disable parallel graph extraction in smoke test (mock responses are ordered)
        )

        class FakeContext:
            study_id = "test"
            round_id = "1"
            question_id = "q1"
            question_text = "How does AI impact education?"
            code_version = "test"
            force_restart = False

        result = asyncio.run(strategy.run(FakeContext(), self.responses))  # type: ignore

        self.assertIsInstance(result, PipelineResult)
        self.assertIsNotNone(result.synthesis)
        self.assertIsNotNone(result.graph)
        self.assertGreater(len(result.synthesis.claims), 0)
        self.assertIsNotNone(result.cost_summary)
        self.assertGreater(result.cost_summary["total_calls"], 0)


if __name__ == "__main__":
    unittest.main()


class TestVerdictNormalisation(unittest.TestCase):
    """Test verdict case normalisation in dict_to_review."""

    def test_uppercase_verdict_normalised(self):
        d = {"target_claim_id": "X-001", "verdict": "AGREE", "reasoning": ""}
        review = dict_to_review(d)
        self.assertEqual(review.verdict, "agree")

    def test_mixed_case_verdict_normalised(self):
        d = {"target_claim_id": "X-001", "verdict": "Challenge", "reasoning": ""}
        review = dict_to_review(d)
        self.assertEqual(review.verdict, "challenge")

    def test_unknown_verdict_warns_and_defaults(self):
        import logging
        d = {"target_claim_id": "X-001", "verdict": "banana", "reasoning": ""}
        with self.assertLogs("consensus.summarise.committee.models", level=logging.WARNING):
            review = dict_to_review(d)
        self.assertEqual(review.verdict, "agree")
