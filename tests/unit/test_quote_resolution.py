"""Tests for dimensionally-confined quote resolution."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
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


# ── Fixtures ──────────────────────────────────────────────────────────────────

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts" / "diffusion" / "v1" / "synthesis"


def _make_synthesis(claims: tuple[Claim, ...]) -> Synthesis:
    return Synthesis(
        schema_version="1.0",
        study_id="test-study",
        round_id="r1",
        question_id="q1",
        generated_at=datetime.now(timezone.utc),
        model="test-model",
        prompt_version="v1",
        code_version="test",
        claims=claims,
        areas_of_agreement=("agreement1",),
        areas_of_disagreement=("disagreement1",),
        uncertainties=("uncertainty1",),
    )


def _make_responses() -> list[ExpertResponse]:
    return [
        ExpertResponse(
            response_id="expert_01",
            claims=("The intervention showed a 23% improvement in outcomes.",),
            evidence=("Controlled trials confirmed the result across three sites.",),
            uncertainties=("Long-term effects remain unknown.",),
        ),
        ExpertResponse(
            response_id="expert_02",
            claims=("Implementation timelines are a major barrier.",),
            evidence=("Rollout would require at least 18 months of preparation.",),
        ),
    ]


def _make_claims() -> tuple[Claim, ...]:
    return (
        Claim(
            claim_id="C1",
            text="The intervention demonstrates measurable benefits",
            sources=(
                SourceReference(source_id="expert_01", quote="PLACEHOLDER"),
            ),
            agreement_level="majority",
        ),
        Claim(
            claim_id="C2",
            text="Implementation timelines are a key concern",
            sources=(
                SourceReference(source_id="expert_02", quote="PLACEHOLDER"),
            ),
            agreement_level="consensus",
        ),
    )


# ── XML Parser Tests ─────────────────────────────────────────────────────────

class TestParseQuotesXml:
    def test_basic_parsing(self):
        xml = """<quotes>
<claim id="C1">
<source id="expert_01"><quote>The intervention showed a 23% improvement</quote></source>
</claim>
<claim id="C2">
<source id="expert_02"><quote>Rollout would require at least 18 months</quote></source>
</claim>
</quotes>"""
        result = _parse_quotes_xml(xml)
        assert result["C1"]["expert_01"] == "The intervention showed a 23% improvement"
        assert result["C2"]["expert_02"] == "Rollout would require at least 18 months"

    def test_no_exact_quote(self):
        xml = """<quotes>
<claim id="C1">
<source id="expert_01"><quote>NO_EXACT_QUOTE</quote></source>
</claim>
</quotes>"""
        result = _parse_quotes_xml(xml)
        assert result["C1"]["expert_01"] == "NO_EXACT_QUOTE"

    def test_empty_quotes_block(self):
        result = _parse_quotes_xml("<quotes></quotes>")
        assert result == {}


# ── QuoteResolver Tests ──────────────────────────────────────────────────────

class TestQuoteResolver:
    @pytest.mark.asyncio
    async def test_resolves_quotes(self):
        mock_llm = AsyncMock()
        mock_llm.a_generate.return_value = MagicMock(
            content="""<quotes>
<claim id="C1">
<source id="expert_01"><quote>The intervention showed a 23% improvement in outcomes.</quote></source>
</claim>
<claim id="C2">
<source id="expert_02"><quote>Rollout would require at least 18 months of preparation.</quote></source>
</claim>
</quotes>""",
            model="test",
        )

        renderer = PromptRenderer(PROMPTS_DIR / "quote_resolve.mustache")
        resolver = QuoteResolver(llm_client=mock_llm, prompt_renderer=renderer)

        synthesis = _make_synthesis(_make_claims())
        responses = _make_responses()

        result = await resolver.resolve(synthesis, responses)

        assert result.claims[0].sources[0].quote == "The intervention showed a 23% improvement in outcomes."
        assert result.claims[1].sources[0].quote == "Rollout would require at least 18 months of preparation."
        mock_llm.a_generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_same_expert_refs_collapse_to_single_source(self):
        """Two refs citing the same expert resolve to one quote — the resolver
        must emit one deduplicated source, not identical duplicates."""
        mock_llm = AsyncMock()
        mock_llm.a_generate.return_value = MagicMock(
            content="""<quotes>
<claim id="C1">
<source id="expert_01"><quote>The intervention showed a 23% improvement in outcomes.</quote></source>
</claim>
</quotes>""",
            model="test",
        )

        renderer = PromptRenderer(PROMPTS_DIR / "quote_resolve.mustache")
        resolver = QuoteResolver(llm_client=mock_llm, prompt_renderer=renderer)

        claims = (
            Claim(
                claim_id="C1",
                text="The intervention demonstrates measurable benefits",
                sources=(
                    SourceReference(source_id="expert_01", quote="first distinct quote"),
                    SourceReference(source_id="expert_01", quote="second distinct quote"),
                ),
                agreement_level="majority",
            ),
        )
        result = await resolver.resolve(_make_synthesis(claims), _make_responses())

        assert len(result.claims[0].sources) == 1
        assert result.claims[0].sources[0].quote == (
            "The intervention showed a 23% improvement in outcomes."
        )

    @pytest.mark.asyncio
    async def test_unresolvable_quotes_get_no_exact_quote(self):
        mock_llm = AsyncMock()
        mock_llm.a_generate.return_value = MagicMock(
            content="""<quotes>
<claim id="C1">
<source id="expert_01"><quote>NO_EXACT_QUOTE</quote></source>
</claim>
<claim id="C2">
<source id="expert_02"><quote>NO_EXACT_QUOTE</quote></source>
</claim>
</quotes>""",
            model="test",
        )

        renderer = PromptRenderer(PROMPTS_DIR / "quote_resolve.mustache")
        resolver = QuoteResolver(llm_client=mock_llm, prompt_renderer=renderer)

        synthesis = _make_synthesis(_make_claims())
        responses = _make_responses()

        result = await resolver.resolve(synthesis, responses)

        assert result.claims[0].sources[0].quote == "NO_EXACT_QUOTE"
        assert result.claims[1].sources[0].quote == "NO_EXACT_QUOTE"

    @pytest.mark.asyncio
    async def test_empty_claims_returns_unchanged(self):
        mock_llm = AsyncMock()
        renderer = PromptRenderer(PROMPTS_DIR / "quote_resolve.mustache")
        resolver = QuoteResolver(llm_client=mock_llm, prompt_renderer=renderer)

        synthesis = _make_synthesis(())
        responses = _make_responses()

        result = await resolver.resolve(synthesis, responses)
        assert result is synthesis
        mock_llm.a_generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_preserves_system_sources(self):
        """System sources should pass through unchanged."""
        mock_llm = AsyncMock()
        mock_llm.a_generate.return_value = MagicMock(
            content="<quotes></quotes>",
            model="test",
        )

        renderer = PromptRenderer(PROMPTS_DIR / "quote_resolve.mustache")
        resolver = QuoteResolver(llm_client=mock_llm, prompt_renderer=renderer)

        claims = (
            Claim(
                claim_id="C1",
                text="System-derived claim",
                sources=(SourceReference(source_id="system", quote="system info"),),
                agreement_level="consensus",
            ),
        )
        synthesis = _make_synthesis(claims)
        responses = _make_responses()

        result = await resolver.resolve(synthesis, responses)
        # system source should be unchanged — and no LLM call since no resolvable sources
        assert result.claims[0].sources[0].quote == "system info"


# ── Template Rendering Test ──────────────────────────────────────────────────

class TestQuoteResolveTemplate:
    def test_template_renders(self):
        renderer = PromptRenderer(PROMPTS_DIR / "quote_resolve.mustache")
        prompt = renderer.render(
            claims=[
                {
                    "claim_id": "C1",
                    "text": "Test claim",
                    "sources": [{"source_id": "expert_01"}],
                },
            ],
            source_texts=[
                {"source_id": "expert_01", "text": "Some expert response text."},
            ],
        )
        assert "Test claim" in prompt
        assert "expert_01" in prompt
        assert "Some expert response text." in prompt
        assert "ONLY task" in prompt  # dimensional confinement language


# --- Tests for Bug 1: graph-node ID extraction ---

from consensus.resolution.quote_resolver import _extract_expert_id, _parse_quotes_xml


class TestExtractExpertId:
    def test_plain_expert_id(self):
        assert _extract_expert_id("expert_01") == "expert_01"

    def test_graph_node_id(self):
        assert _extract_expert_id("expert_01_c009") == "expert_01"

    def test_graph_node_id_with_suffix(self):
        assert _extract_expert_id("expert_12_c007_a") == "expert_12"

    def test_new_prefix_returns_none(self):
        assert _extract_expert_id("new_02_c007_a") is None

    def test_merged_prefix_returns_none(self):
        assert _extract_expert_id("merged_agri_moratorium_c001") is None

    def test_system_returns_none(self):
        assert _extract_expert_id("system") is None


class TestParseQuotesXmlHtmlEntities:
    """Bug 2: HTML entities should be decoded."""

    def test_decodes_html_entities(self):
        xml = '''<quotes>
        <claim id="c1">
          <source id="expert_01">
            <quote>They said &quot;hello&quot; &amp; goodbye</quote>
          </source>
        </claim>
        </quotes>'''
        result = _parse_quotes_xml(xml)
        assert result["c1"]["expert_01"] == 'They said "hello" & goodbye'

    def test_decodes_lt_gt(self):
        xml = '''<quotes>
        <claim id="c1">
          <source id="expert_01">
            <quote>x &lt; y &gt; z</quote>
          </source>
        </claim>
        </quotes>'''
        result = _parse_quotes_xml(xml)
        assert result["c1"]["expert_01"] == "x < y > z"


class TestResolverGraphNodeMapping:
    """Test that resolve() maps graph-node IDs to base expert IDs."""

    @pytest.fixture
    def mock_llm_client(self):
        from unittest.mock import AsyncMock, MagicMock
        client = MagicMock()
        response = MagicMock()
        response.content = '''<quotes>
        <claim id="c1">
          <source id="expert_01"><quote>verbatim quote here</quote></source>
        </claim>
        </quotes>'''
        client.a_generate = AsyncMock(return_value=response)
        return client

    @pytest.fixture
    def mock_renderer(self):
        from unittest.mock import MagicMock
        renderer = MagicMock()
        renderer.render = MagicMock(return_value="rendered prompt")
        return renderer

    @pytest.mark.asyncio
    async def test_graph_node_id_resolved_via_expert_base(self, mock_llm_client, mock_renderer):
        from consensus.resolution.quote_resolver import QuoteResolver
        from consensus.domain.models import Synthesis, Claim, SourceReference, ExpertResponse

        resolver = QuoteResolver(mock_llm_client, mock_renderer)

        claim = Claim(
            claim_id="c1",
            text="Some claim",
            sources=(SourceReference(source_id="expert_01_c009", quote=None),),
            agreement_level="consensus",
        )
        synthesis = Synthesis(
            schema_version="1.0",
            study_id="test",
            round_id="r1",
            question_id="q1",
            generated_at="2024-01-01",
            model="test",
            prompt_version="1.0",
            code_version="1.0",
            claims=(claim,),
            areas_of_agreement=(),
            areas_of_disagreement=(),
        )
        resp = ExpertResponse(response_id="expert_01", claims=("Some expert text with verbatim quote here inside.",), evidence=())

        result = await resolver.resolve(synthesis, [resp])
        # The quote should be resolved even though source_id was expert_01_c009
        assert result.claims[0].sources[0].quote == "verbatim quote here"
        # source_id should remain the original graph-node ID
        assert result.claims[0].sources[0].source_id == "expert_01_c009"
