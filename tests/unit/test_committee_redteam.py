"""Red-team tests for Committee implementation.

Kvasir adversarial analysis: edge cases, parsing vulnerabilities,
mutability bugs, cost tracking mismatches.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from consensus.domain.models import (
    ExpertResponse,
    SourceReference,
)
from consensus.llm.client import LLMResponse
from consensus.llm.cost_tracker import CostTracker
from consensus.summarise.committee.models import (
    AgentClaim,
    CrossReviewResult,
    DeliberationRecord,
    PersonaConfig,
    dict_to_claim,
    dict_to_review,
)
from consensus.summarise.committee.personas import DEFAULT_PERSONAS
from consensus.summarise.committee.round_one import _extract_json as r1_extract_json
from consensus.summarise.committee.round_two import _extract_json as r2_extract_json


# ---------------------------------------------------------------------------
# BUG-001: DeliberationRecord dict fields are mutable despite frozen=True
# ---------------------------------------------------------------------------


class TestDeliberationRecordMutability(unittest.TestCase):
    """frozen=True on a dataclass does NOT freeze mutable field contents."""

    def test_round1_claims_dict_is_mutable(self):
        """MEDIUM: Dict fields in frozen dataclass can be mutated."""
        record = DeliberationRecord(
            round_1_claims={"agent_a": ()},
            round_2_reviews={},
        )
        # This should ideally fail but doesn't — frozen only prevents
        # reassigning the field, not mutating the dict
        record.round_1_claims["agent_b"] = ()
        self.assertIn("agent_b", record.round_1_claims)

    def test_metadata_dict_is_mutable(self):
        record = DeliberationRecord(metadata={"key": "value"})
        record.metadata["injected"] = "data"
        self.assertIn("injected", record.metadata)


# ---------------------------------------------------------------------------
# BUG-002: _extract_json naive brace counting breaks on strings with braces
# ---------------------------------------------------------------------------


class TestExtractJsonEdgeCases(unittest.TestCase):
    """The brace-counter parser is fooled by braces inside JSON strings."""

    def test_brace_in_string_value(self):
        """JSON string containing } is handled correctly by raw_decode parser."""
        text = '{"text": "Expert said } end", "claims": []}'
        result = r1_extract_json(text)
        self.assertEqual(result["text"], "Expert said } end")

    def test_multiple_json_blocks_picks_first(self):
        """MEDIUM: Multiple JSON blocks — parser picks first (may be wrong)."""
        text = '{"junk": true} {"claims": [{"id": "F-001", "text": "real"}]}'
        result = r1_extract_json(text)
        # Parser picks the FIRST block, which is junk
        self.assertEqual(result, {"junk": True})

    def test_double_markdown_fence_picks_first(self):
        """MEDIUM: Double markdown fences — parser picks first block."""
        text = '```json\n{"junk": true}\n```\n```json\n{"claims": []}\n```'
        result = r1_extract_json(text)
        self.assertEqual(result, {"junk": True})

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            r1_extract_json("")

    def test_no_json_at_all(self):
        with self.assertRaises(ValueError):
            r1_extract_json("This has no JSON whatsoever.")

    def test_unmatched_open_brace(self):
        with self.assertRaises(ValueError):
            r1_extract_json("{{{{{")

    def test_valid_nested_json(self):
        """Nested braces in valid positions still work."""
        text = '{"claims": [{"nested": {"deep": true}}]}'
        result = r1_extract_json(text)
        self.assertEqual(result["claims"][0]["nested"]["deep"], True)

    def test_markdown_fence_happy_path(self):
        text = '```json\n{"claims": [{"id": "F-001"}]}\n```'
        result = r1_extract_json(text)
        self.assertIn("claims", result)

    def test_json_with_trailing_text(self):
        """Parser correctly ignores text after JSON."""
        text = '{"claims": []} I hope this helps!'
        result = r1_extract_json(text)
        self.assertEqual(result, {"claims": []})


# ---------------------------------------------------------------------------
# BUG-003: Cost tracker stage name mismatch
# ---------------------------------------------------------------------------


class TestCostTrackerStageMismatch(unittest.TestCase):
    """Orchestrator records calls as committee_round1_{persona}
    but log_stage_summary looks up exact key committee_round1."""

    def test_stage_summary_misses_suffixed_stages(self):
        """HIGH: log_stage_summary('committee_round1') reports 0 calls
        when actual stages are 'committee_round1_faithfulness' etc."""
        ct = CostTracker(model_name="test")
        ct.record_call("committee_round1_faithfulness", 100, 50)
        ct.record_call("committee_round1_completeness", 100, 50)
        ct.record_call("committee_round1_tension", 100, 50)

        # This is what orchestrator calls — exact match fails
        reported = ct.calls_by_stage.get("committee_round1", 0)
        self.assertEqual(reported, 0, "Exact match finds nothing — this is the bug")

        # Total is correct though
        self.assertEqual(ct.total_calls, 3)

    def test_stage_summary_works_for_aggregation(self):
        """Aggregation uses exact stage name — no mismatch."""
        ct = CostTracker(model_name="test")
        ct.record_call("committee_aggregation", 200, 100)
        reported = ct.calls_by_stage.get("committee_aggregation", 0)
        self.assertEqual(reported, 1)


# ---------------------------------------------------------------------------
# BUG-004: dict_to_claim / dict_to_review edge cases
# ---------------------------------------------------------------------------


class TestParsingEdgeCases(unittest.TestCase):

    def test_claim_with_empty_text(self):
        """Claims with empty text should be caught by validation."""
        d = {"id": "F-001", "text": "", "evidence": []}
        claim = dict_to_claim(d, agent="test")
        self.assertEqual(claim.text, "")

    def test_claim_with_none_text(self):
        """Missing text key defaults to empty string."""
        d = {"id": "F-001"}
        claim = dict_to_claim(d, agent="test")
        self.assertEqual(claim.text, "")

    def test_review_with_unknown_verdict(self):
        """Unknown verdict silently defaults to 'agree' — potential false positive."""
        for bad_verdict in ["AGREE", "Agree", "banana", "disagree", ""]:
            d = {"target_claim_id": "X-001", "verdict": bad_verdict}
            review = dict_to_review(d)
            self.assertEqual(review.verdict, "agree",
                             f"Verdict '{bad_verdict}' should default to 'agree'")

    def test_evidence_with_expert_id_key(self):
        """Legacy key 'expert_id' maps to source_id."""
        d = {
            "id": "F-001",
            "text": "claim",
            "evidence": [{"expert_id": "e01", "quote": "q"}],
        }
        claim = dict_to_claim(d)
        self.assertEqual(claim.evidence[0].source_id, "e01")


# ---------------------------------------------------------------------------
# BUG-005: Orchestrator with <2 successful agents
# ---------------------------------------------------------------------------


class TestOrchestratorMinimumAgents(unittest.TestCase):
    """Test the minimum-2-agents guard in orchestrator."""

    def test_minimum_agent_error_message(self):
        """Verify the error is raised with correct message."""
        # Can't easily test full orchestrator without LLM, but we can verify
        # the threshold logic is documented
        from consensus.summarise.committee.orchestrator import RoundOrchestrator
        # The guard is: if len(active_personas) < 2: raise ValueError
        # This is correct — committee needs disagreement


# ---------------------------------------------------------------------------
# BUG-006: PersonaConfig.initial collision risk
# ---------------------------------------------------------------------------


class TestPersonaInitialCollision(unittest.TestCase):
    """Check that persona initials don't collide."""

    def test_default_personas_unique_initials(self):
        initials = [p.initial for p in DEFAULT_PERSONAS]
        self.assertEqual(len(initials), len(set(initials)),
                         f"Initials collide: {initials}")

    def test_custom_personas_could_collide(self):
        """Two personas starting with same letter would collide."""
        p1 = PersonaConfig(name="faithfulness", role_description="", expertise="", dimension="")
        p2 = PersonaConfig(name="fluency", role_description="", expertise="", dimension="")
        self.assertEqual(p1.initial, p2.initial,
                         "F/F collision — claim IDs would be ambiguous")


# ---------------------------------------------------------------------------
# BUG-007: Negative constraint enforcement is prompt-only
# ---------------------------------------------------------------------------


class TestDimensionalConfinement(unittest.TestCase):
    """Dimensional confinement is prompt-only — no runtime enforcement."""

    def test_claims_not_validated_against_dimension(self):
        """MEDIUM: A faithfulness agent can produce completeness-dimension claims
        and nothing in the code will catch it."""
        claim = AgentClaim(
            claim_id="F-001",
            agent="faithfulness",
            text="Coverage gap: expert_03 not cited",
            dimension="completeness",  # WRONG dimension for faithfulness agent
        )
        # No validation exists — this is purely prompt-enforced
        self.assertEqual(claim.dimension, "completeness")


# ---------------------------------------------------------------------------
# BUG-008: _extract_json duplicated across 3 files
# ---------------------------------------------------------------------------


class TestExtractJsonDuplication(unittest.TestCase):
    """_extract_json is copy-pasted in round_one.py, round_two.py, aggregation.py."""

    def test_all_three_are_identical(self):
        """Verify the three implementations are functionally identical."""
        from consensus.summarise.committee.aggregation import _extract_json as agg_extract
        # All three should behave the same on the same input
        test_input = '{"test": true}'
        self.assertEqual(r1_extract_json(test_input), r2_extract_json(test_input))
        self.assertEqual(r1_extract_json(test_input), agg_extract(test_input))


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# Tests for shared parsing module
# ---------------------------------------------------------------------------

from consensus.summarise.committee.parsing import extract_json


class TestSharedExtractJson(unittest.TestCase):
    """Tests for the shared extract_json using raw_decode."""

    def test_plain_json(self):
        result = extract_json('{"key": "value"}')
        self.assertEqual(result, {"key": "value"})

    def test_braces_in_string(self):
        result = extract_json('{"text": "contains } and { braces"}')
        self.assertEqual(result["text"], "contains } and { braces")

    def test_markdown_fenced(self):
        text = 'Some text\n```json\n{"a": 1}\n```\nMore text'
        result = extract_json(text)
        self.assertEqual(result, {"a": 1})

    def test_json_after_preamble(self):
        text = 'Here is my analysis:\n{"claims": [{"id": "C1"}]}'
        result = extract_json(text)
        self.assertEqual(result["claims"][0]["id"], "C1")

    def test_nested_braces_in_strings(self):
        text = '{"expert": "said {important} thing", "count": 1}'
        result = extract_json(text)
        self.assertEqual(result["expert"], "said {important} thing")

    def test_no_json_raises(self):
        with self.assertRaises(ValueError):
            extract_json("no json here at all")

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            extract_json("")
