"""Tests for verbatim quote verification."""

from __future__ import annotations

import pytest

from consensus.verification.quote_verifier import (
    VerificationResult,
    verify_quote,
    _normalise,
    _levenshtein,
)
from consensus.domain.models import (
    ArgumentationGraph,
    ExpertResponse,
    GraphNode,
    GraphEdge,
    SourceReference,
    VerificationSummary,
    SCHEMA_VERSION,
)
from consensus.diffusion.graph_tasks import verify_graph_quotes
from datetime import datetime, timezone


# ── Unit: _normalise ────────────────────────────────────────────

class TestNormalise:
    def test_collapse_whitespace(self):
        assert _normalise("hello   world") == "hello world"

    def test_strip(self):
        assert _normalise("  hello  ") == "hello"

    def test_lowercase(self):
        assert _normalise("Hello World") == "hello world"

    def test_unicode_nfc(self):
        # é as combining sequence vs precomposed
        combining = "e\u0301"  # e + combining acute
        precomposed = "\u00e9"  # é
        assert _normalise(combining) == _normalise(precomposed)

    def test_newlines_and_tabs(self):
        assert _normalise("hello\n\tworld") == "hello world"


# ── Unit: _levenshtein ─────────────────────────────────────────

class TestLevenshtein:
    def test_identical(self):
        assert _levenshtein("abc", "abc") == 0

    def test_empty(self):
        assert _levenshtein("", "abc") == 3
        assert _levenshtein("abc", "") == 3

    def test_one_edit(self):
        assert _levenshtein("abc", "aXc") == 1

    def test_insertion(self):
        assert _levenshtein("ac", "abc") == 1

    def test_deletion(self):
        assert _levenshtein("abc", "ac") == 1


# ── Unit: verify_quote ─────────────────────────────────────────

class TestVerifyQuote:
    def test_exact_match(self):
        source = "The cat sat on the mat."
        result = verify_quote("The cat sat on the mat.", source)
        assert result.status == "verified"
        assert result.match_score == 0.0

    def test_exact_match_case_insensitive(self):
        source = "The Cat Sat On The Mat."
        result = verify_quote("the cat sat on the mat.", source)
        assert result.status == "verified"
        assert result.match_score == 0.0

    def test_exact_match_whitespace_collapsed(self):
        source = "The cat   sat\non the mat."
        result = verify_quote("The cat sat on the mat.", source)
        assert result.status == "verified"
        assert result.match_score == 0.0

    def test_substring_match(self):
        source = "In my opinion, the cat sat on the mat, and it was good."
        result = verify_quote("the cat sat on the mat", source)
        assert result.status == "verified"
        assert result.match_score == 0.0

    def test_near_match_small_edit(self):
        source = "The cat sat on the mat."
        # One character change in a 23-char quote (~4.3%) → verified (≤15%)
        result = verify_quote("The cat sat on the hat.", source)
        assert result.status == "verified"
        assert 0.0 < result.match_score <= 0.15
        assert result.matched_text is not None

    def test_failed_paraphrase(self):
        source = "The cat sat on the mat."
        result = verify_quote("A feline was resting on a floor covering.", source)
        assert result.status == "failed"
        assert result.match_score > 0.40

    def test_empty_quote(self):
        result = verify_quote("", "some source text")
        assert result.status == "failed"
        assert result.match_score == 1.0

    def test_empty_source(self):
        result = verify_quote("some quote", "")
        assert result.status == "failed"
        assert result.match_score == 1.0

    def test_whitespace_only_quote(self):
        result = verify_quote("   ", "some source text")
        assert result.status == "failed"

    def test_whitespace_only_source(self):
        result = verify_quote("some quote", "   ")
        assert result.status == "failed"

    def test_unicode_normalisation(self):
        # Source has combining character, quote has precomposed
        source = "The cafe\u0301 was lovely."
        result = verify_quote("The caf\u00e9 was lovely.", source)
        assert result.status == "verified"
        assert result.match_score == 0.0

    def test_near_match_two_edits(self):
        # 50-char quote with 2 edits = 4% → verified (≤15%)
        source = "According to recent studies, the intervention showed significant improvement in outcomes."
        quote = "According to recent studies, the intervention shoved significant improvement in outcomes."
        result = verify_quote(quote, source)
        assert result.status == "verified"
        assert result.match_score <= 0.15


class TestVerificationTiering:
    """Tests for three-tier verification: verified / paraphrased / failed."""

    def test_score_008_verified(self):
        # ~8% edit distance → verified (≤15%)
        source = "The rapid advancement of artificial intelligence has raised concerns about job displacement."
        # Introduce small edits (~8% of length)
        quote =  "The rapid advancement of artificial intelligence has raised concerns about jab displacement."
        result = verify_quote(quote, source)
        assert result.status == "verified"
        assert result.match_score <= 0.15

    def test_score_025_paraphrased(self):
        # ~34% edit distance → paraphrased (>15%, ≤40%)
        source = "The cat sat on the mat in the room by the door near the wall"
        quote = "The dog lay on the rug in the hall by the gate near the fence"
        result = verify_quote(quote, source)
        assert result.status == "paraphrased"
        assert 0.15 < result.match_score <= 0.40

    def test_score_050_failed(self):
        # ~50% edit distance → failed (>40%)
        source = "The cat sat on the mat."
        quote = "A dog ran through the park."
        result = verify_quote(quote, source)
        assert result.status == "failed"
        assert result.match_score > 0.40

    def test_exact_substring_verified(self):
        source = "In the beginning, the universe was created. This made a lot of people very angry."
        quote = "the universe was created"
        result = verify_quote(quote, source)
        assert result.status == "verified"
        assert result.match_score == 0.0


# ── Unit: VerificationSummary ───────────────────────────────────

class TestVerificationSummary:
    def test_rate_all_verified(self):
        s = VerificationSummary(total_quotes=10, verified_count=10)
        assert s.verification_rate == 1.0

    def test_rate_mixed(self):
        s = VerificationSummary(total_quotes=10, verified_count=5, near_match_count=3, failed_count=2)
        assert s.verification_rate == 0.8

    def test_rate_zero_quotes(self):
        s = VerificationSummary()
        assert s.verification_rate == 0.0


# ── Integration: verify_graph_quotes ────────────────────────────

class TestVerifyGraphQuotes:
    def _make_graph(self, nodes, edges=()):
        return ArgumentationGraph(
            schema_version=SCHEMA_VERSION,
            study_id="test", round_id="r1", question_id="q1",
            generated_at=datetime.now(timezone.utc),
            model="test", prompt_version="v1", code_version="abc",
            nodes=tuple(nodes), edges=tuple(edges),
        )

    def _make_response(self, response_id: str, text: str):
        """Create a ProseResponse-like object."""
        class ProseResponse:
            def __init__(self, rid, txt):
                self.response_id = rid
                self.response = txt
                self.claims = ()
                self.evidence = ()
                self.uncertainties = ()
                self.suggestions = ()
        return ProseResponse(response_id, text)

    def test_mixed_verification(self):
        source_text = "Climate change is driven primarily by greenhouse gas emissions from human activities."
        responses = [self._make_response("expert_1", source_text)]

        good_ref = SourceReference(source_id="expert_1", quote="greenhouse gas emissions from human activities")
        bad_ref = SourceReference(source_id="expert_1", quote="the moon is made of cheese")

        nodes = [
            GraphNode(
                node_id="n1", node_type="claim", text="GHG claim",
                sources=("expert_1",),
                evidence=(good_ref,),
            ),
            GraphNode(
                node_id="n2", node_type="claim", text="Bad claim",
                sources=("expert_1",),
                evidence=(bad_ref,),
            ),
        ]

        graph = self._make_graph(nodes)
        verified_graph, summary = verify_graph_quotes(graph, responses)

        # Check summary
        assert summary.total_quotes == 2
        assert summary.verified_count == 1
        assert summary.failed_count == 1

        # Check individual refs
        n1_ref = verified_graph.nodes[0].evidence[0]
        assert n1_ref.verification_status == "verified"
        assert n1_ref.match_score == 0.0

        n2_ref = verified_graph.nodes[1].evidence[0]
        assert n2_ref.verification_status == "failed"

    def test_system_refs_skipped(self):
        responses = [self._make_response("expert_1", "some text")]
        sys_ref = SourceReference(source_id="system", quote="resolution reasoning")
        nodes = [
            GraphNode(
                node_id="n1", node_type="claim", text="test",
                sources=("expert_1",),
                evidence=(sys_ref,),
            ),
        ]

        graph = self._make_graph(nodes)
        _, summary = verify_graph_quotes(graph, responses)
        assert summary.total_quotes == 0  # system refs skipped

    def test_edge_verification(self):
        source_text = "The evidence strongly supports this conclusion."
        responses = [self._make_response("expert_1", source_text)]

        ref = SourceReference(source_id="expert_1", quote="strongly supports this conclusion")
        edges = [
            GraphEdge(
                edge_id="e1", edge_type="supports",
                from_node="n1", to_node="n2",
                sources=("expert_1",),
                evidence=(ref,),
            ),
        ]

        graph = self._make_graph([], edges)
        verified_graph, summary = verify_graph_quotes(graph, responses)
        assert summary.verified_count == 1
        assert verified_graph.edges[0].evidence[0].verification_status == "verified"
