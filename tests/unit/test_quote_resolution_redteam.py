"""Red-team tests for quote resolution — edge cases and adversarial inputs."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from consensus.domain.models import (
    Claim,
    ExpertResponse,
    SourceReference,
    Synthesis,
)
from consensus.resolution.quote_resolver import QuoteResolver, _parse_quotes_xml
from consensus.summarise.prompts import PromptRenderer

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts" / "diffusion" / "v1" / "synthesis"


def _synth(claims: tuple[Claim, ...]) -> Synthesis:
    return Synthesis(
        schema_version="1.0", study_id="rt", round_id="r1", question_id="q1",
        generated_at=datetime.now(timezone.utc), model="test", prompt_version="v1",
        code_version="test", claims=claims,
        areas_of_agreement=(), areas_of_disagreement=(), uncertainties=(),
    )


def _responses() -> list[ExpertResponse]:
    return [ExpertResponse(
        response_id="expert_01",
        claims=("Some claim.",), evidence=("Some evidence.",),
    )]


def _resolver(llm_content: str) -> tuple[QuoteResolver, AsyncMock]:
    mock_llm = AsyncMock()
    mock_llm.a_generate.return_value = MagicMock(content=llm_content, model="test")
    renderer = PromptRenderer(PROMPTS_DIR / "quote_resolve.mustache")
    return QuoteResolver(llm_client=mock_llm, prompt_renderer=renderer), mock_llm


# ── Parser edge cases ────────────────────────────────────────────────────────

class TestParserEdgeCases:
    def test_empty_string(self):
        assert _parse_quotes_xml("") == {}

    def test_garbage_non_xml(self):
        assert _parse_quotes_xml("I'm sorry, I can't do that.") == {}

    def test_markdown_code_block_wrapping(self):
        """LLMs often wrap XML in ```xml ... ``` blocks."""
        xml = '```xml\n<quotes>\n<claim id="C1"><source id="e1"><quote>hello</quote></source></claim>\n</quotes>\n```'
        result = _parse_quotes_xml(xml)
        assert result == {"C1": {"e1": "hello"}}

    def test_xml_ampersand_in_quote(self):
        """Quotes containing & should be parseable."""
        xml = '<quotes><claim id="C1"><source id="e1"><quote>A &amp; B are related</quote></source></claim></quotes>'
        result = _parse_quotes_xml(xml)
        # Regex parser won't unescape &amp; — it returns raw match
        assert "C1" in result
        assert "e1" in result["C1"]

    def test_xml_angle_brackets_in_quote(self):
        """Quotes containing < or > will break the regex parser."""
        xml = '<quotes><claim id="C1"><source id="e1"><quote>x < y and y > z</quote></source></claim></quotes>'
        result = _parse_quotes_xml(xml)
        # This will likely fail to parse — documenting the behavior
        # The regex `(.*?)</quote>` should greedily match up to first </quote>
        # but `>` after `y` could cause issues depending on regex engine
        # Actually the regex is non-greedy so it should match up to first </quote>
        if "C1" in result:
            assert "e1" in result["C1"]

    def test_quote_containing_closing_tag(self):
        """Quote text containing literal '</quote>' breaks parsing."""
        xml = '<quotes><claim id="C1"><source id="e1"><quote>they said </quote> is important</quote></source></claim></quotes>'
        result = _parse_quotes_xml(xml)
        # The regex (.*?)</quote> will match "they said " — truncated
        if "C1" in result and "e1" in result.get("C1", {}):
            # Regex backtracks: captures text including literal </quote> tag — data pollution
            assert "</quote>" in result["C1"]["e1"]

    def test_quote_containing_closing_source_tag(self):
        """Quote text containing literal '</source>' breaks parsing."""
        xml = '<quotes><claim id="C1"><source id="e1"><quote>the </source> data</quote></source></claim></quotes>'
        result = _parse_quotes_xml(xml)
        # Outer source regex won't match properly
        # This documents the failure mode

    def test_multiple_sources_per_claim(self):
        xml = """<quotes>
<claim id="C1">
<source id="e1"><quote>first</quote></source>
<source id="e2"><quote>second</quote></source>
</claim>
</quotes>"""
        result = _parse_quotes_xml(xml)
        assert result["C1"]["e1"] == "first"
        assert result["C1"]["e2"] == "second"

    def test_unicode_emoji_cjk_diacritics(self):
        xml = '<quotes><claim id="C1"><source id="e1"><quote>café ☕ 日本語 über</quote></source></claim></quotes>'
        result = _parse_quotes_xml(xml)
        assert result["C1"]["e1"] == "café ☕ 日本語 über"

    def test_very_long_quote(self):
        long_text = "x" * 2000
        xml = f'<quotes><claim id="C1"><source id="e1"><quote>{long_text}</quote></source></claim></quotes>'
        result = _parse_quotes_xml(xml)
        assert result["C1"]["e1"] == long_text

    def test_nonexistent_claim_ids_in_response(self):
        """LLM returns quotes for claim IDs not in the synthesis."""
        xml = '<quotes><claim id="BOGUS"><source id="e1"><quote>hello</quote></source></claim></quotes>'
        result = _parse_quotes_xml(xml)
        assert "BOGUS" in result  # Parser doesn't validate — that's fine

    def test_partial_xml_missing_closing_quotes(self):
        xml = '<quotes><claim id="C1"><source id="e1"><quote>started but never fini'
        result = _parse_quotes_xml(xml)
        assert result == {}  # No complete match


# ── Resolver edge cases ──────────────────────────────────────────────────────

class TestResolverEdgeCases:
    @pytest.mark.asyncio
    async def test_llm_returns_empty_string(self):
        """Empty LLM response should not crash — should preserve original quotes."""
        resolver, mock = _resolver("")
        claims = (Claim(
            claim_id="C1", text="test",
            sources=(SourceReference(source_id="expert_01", quote="PLACEHOLDER"),),
            agreement_level="majority",
        ),)
        result = await resolver.resolve(_synth(claims), _responses())
        # Original quote preserved since no resolution found
        assert result.claims[0].sources[0].quote == "PLACEHOLDER"

    @pytest.mark.asyncio
    async def test_llm_returns_garbage(self):
        """Non-XML garbage should preserve original quotes."""
        resolver, mock = _resolver("Sorry, I cannot process this request.")
        claims = (Claim(
            claim_id="C1", text="test",
            sources=(SourceReference(source_id="expert_01", quote="PLACEHOLDER"),),
            agreement_level="majority",
        ),)
        result = await resolver.resolve(_synth(claims), _responses())
        assert result.claims[0].sources[0].quote == "PLACEHOLDER"

    @pytest.mark.asyncio
    async def test_llm_omits_some_claims(self):
        """LLM resolves C1 but omits C2 — C2 should keep original quote."""
        resolver, mock = _resolver(
            '<quotes><claim id="C1"><source id="expert_01"><quote>resolved</quote></source></claim></quotes>'
        )
        claims = (
            Claim(claim_id="C1", text="t1",
                  sources=(SourceReference(source_id="expert_01", quote="OLD1"),),
                  agreement_level="majority"),
            Claim(claim_id="C2", text="t2",
                  sources=(SourceReference(source_id="expert_01", quote="OLD2"),),
                  agreement_level="majority"),
        )
        result = await resolver.resolve(_synth(claims), _responses())
        assert result.claims[0].sources[0].quote == "resolved"
        assert result.claims[1].sources[0].quote == "OLD2"

    @pytest.mark.asyncio
    async def test_bogus_claim_ids_ignored(self):
        """LLM returns quotes for non-existent claim IDs — should not crash."""
        resolver, mock = _resolver(
            '<quotes><claim id="NONEXISTENT"><source id="expert_01"><quote>wat</quote></source></claim></quotes>'
        )
        claims = (Claim(
            claim_id="C1", text="test",
            sources=(SourceReference(source_id="expert_01", quote="ORIG"),),
            agreement_level="majority",
        ),)
        result = await resolver.resolve(_synth(claims), _responses())
        assert result.claims[0].sources[0].quote == "ORIG"


# ── _get_response_text divergence ────────────────────────────────────────────

class TestGetResponseTextUnified:
    """get_response_text is now a single shared utility in domain.utils."""

    def test_shared_helper_includes_uncertainties(self):
        """Shared get_response_text includes uncertainties (fixed divergence)."""
        from consensus.domain.utils import get_response_text
        resp = ExpertResponse(
            response_id="e1",
            claims=("claim",), evidence=("evidence",),
            uncertainties=("uncertainty",),
        )
        text = get_response_text(resp)
        assert "uncertainty" in text

    def test_no_local_copies_remain(self):
        """Neither module should have a local _get_response_text anymore."""
        import consensus.summarise.strategies as strat_mod
        import consensus.resolution.quote_resolver as resolver_mod
        assert not hasattr(strat_mod, "_get_response_text")
        assert not hasattr(resolver_mod, "_get_response_text")
