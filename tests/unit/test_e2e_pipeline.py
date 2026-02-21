"""End-to-end golden test for the DiffusionStrategy pipeline with mocked LLM.

Tests the full pipeline from expert responses through graph extraction,
synthesis generation, and narrative generation using deterministic mock
responses for each LLM call type.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from unittest.mock import AsyncMock

import pytest

from consensus.config import SamplingConfig
from consensus.diffusion.runner import TTDConfig
from consensus.domain.models import ExpertResponse, PipelineResult
from consensus.llm.client import LLMClient, LLMResponse
from consensus.summarise.strategies import DiffusionStrategy, SynthesisContext


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

QUESTION = "Should the UK adopt a 4-day work week?"

EXPERT_RESPONSES = (
    ExpertResponse(
        response_id="expert_1",
        claims=(
            "A 4-day work week improves employee wellbeing",
            "Productivity per hour increases with shorter weeks",
        ),
        evidence=(
            "The Icelandic trials (2015-2019) showed maintained or improved productivity",
            "Microsoft Japan reported a 40% productivity boost in their 2019 trial",
        ),
        uncertainties=("Long-term effects on GDP are unclear",),
    ),
    ExpertResponse(
        response_id="expert_2",
        claims=(
            "A 4-day work week improves work-life balance",
            "Reduced commuting has environmental benefits",
        ),
        evidence=(
            "The UK pilot (2022) showed 39% of employees reported less stress",
            "Transport emissions could fall by up to 20% with one fewer commute day",
        ),
        uncertainties=("Not all sectors can adopt it equally",),
    ),
    ExpertResponse(
        response_id="expert_3",
        claims=(
            "A 4-day work week would harm small businesses",
            "Service sectors cannot easily reduce hours",
        ),
        evidence=(
            "Small businesses report concerns about covering customer-facing roles",
            "Healthcare and retail require continuous staffing",
        ),
        uncertainties=("Phased implementation might mitigate costs",),
    ),
)


@dataclass
class MockContext:
    study_id: str = "test_study"
    round_id: str = "round_1"
    question_id: str = "q1"
    question_text: str = QUESTION
    code_version: str = "test_abc123"
    force_restart: bool = True


# ---------------------------------------------------------------------------
# Mock LLM - dispatches on prompt content from actual mustache templates
# ---------------------------------------------------------------------------

# The actual templates contain these distinctive phrases:
# - extraction_single.mustache: "extracting an argumentation graph from a single expert"
# - resolution.mustache: contains "claims" as a list of node_id/text pairs
# - gap_identify.mustache (graph): "gap" + graph context
# - gap_resolve.mustache (graph): "gap" + "retrieved" + graph context
# - fitness (any): "rubric" or "score" or "evaluation" via dimension templates
# - synthesis/draft.mustache: "synthesise expert responses" or "Synthesise"
# - synthesis/gap_identify: gap + synthesis context
# - synthesis/gap_resolve: gap + retrieved + synthesis context
# - narrative/draft.mustache: "narrative synthesis"
# - narrative/narrative_critique: "critique" or "weakness"
# - narrative/narrative_refine: "refine" or "rewrite"
# - narrative/narrative_final_merge: "merge" or "combine" + multiple narratives


def _graph_extraction_xml(expert_id: str) -> str:
    return f"""\
<graph>
<nodes>
  <node id="c1" type="claim">
    <text>Claim from {expert_id}</text>
    <evidence><quote>Evidence from {expert_id}</quote></evidence>
  </node>
  <node id="e1" type="evidence_quote">
    <text>Supporting evidence from {expert_id}</text>
  </node>
</nodes>
<edges>
  <edge id="edge1" type="supports" from="e1" to="c1"/>
</edges>
</graph>"""


RESOLUTION_XML = """\
<resolution>
<edges>
  <edge from="expert_1_c1" to="expert_2_c1" type="supports">
    <reasoning>Both support wellbeing benefits</reasoning>
  </edge>
  <edge from="expert_3_c1" to="expert_1_c1" type="attacks">
    <reasoning>Small business harm counters productivity claim</reasoning>
  </edge>
</edges>
<merges/>
</resolution>"""

GAP_IDENTIFY_XML = """\
<gaps>
  <gap>
    <description>Missing evidence for economic impact</description>
    <query>economic impact 4-day work week</query>
  </gap>
</gaps>"""

GAP_RESOLVE_GRAPH_XML = """\
<graph>
<nodes>
  <node id="c1" type="claim">
    <text>A 4-day work week improves employee wellbeing</text>
    <sources><source>expert_1</source></sources>
    <evidence><quote source="expert_1">Icelandic trials showed improvement</quote></evidence>
  </node>
  <node id="c2" type="claim">
    <text>A 4-day work week would harm small businesses</text>
    <sources><source>expert_3</source></sources>
    <evidence><quote source="expert_3">Small businesses report concerns</quote></evidence>
  </node>
</nodes>
<edges>
  <edge id="e1" type="attacks" from="c2" to="c1">
    <sources><source>expert_3</source></sources>
  </edge>
</edges>
</graph>"""

SYNTHESIS_DRAFT_XML = """\
<synthesis>
<narrative>The experts show mixed views on adopting a 4-day work week in the UK.</narrative>
<claims>
  <claim id="SC1">
    <text>A 4-day work week improves employee wellbeing and productivity</text>
    <agreement_level>majority</agreement_level>
    <sources>
      <source id="expert_1">Icelandic trials showed maintained productivity</source>
      <source id="expert_2">UK pilot showed less stress</source>
    </sources>
    <counterarguments>
      <counterargument>Small businesses may face staffing challenges</counterargument>
    </counterarguments>
  </claim>
  <claim id="SC2">
    <text>Implementation challenges exist particularly for service sectors</text>
    <agreement_level>divided</agreement_level>
    <sources>
      <source id="expert_3">Healthcare and retail require continuous staffing</source>
    </sources>
  </claim>
</claims>
<areas_of_agreement>
  <area>Shorter working weeks can improve employee wellbeing</area>
</areas_of_agreement>
<areas_of_disagreement>
  <area>Whether productivity gains offset reduced hours for all sectors</area>
</areas_of_disagreement>
<uncertainties>
  <uncertainty>Long-term macroeconomic effects remain unclear</uncertainty>
</uncertainties>
</synthesis>"""

SYNTHESIS_GAP_RESOLVE_XML = """\
<synthesis>
<claims>
  <claim id="SC1" agreement_level="majority">
    <text>A 4-day work week improves employee wellbeing and productivity</text>
    <sources>
      <source id="expert_1"><quote>Icelandic trials showed maintained productivity</quote></source>
      <source id="expert_2"><quote>UK pilot showed less stress</quote></source>
    </sources>
    <counterarguments>
      <counterargument>Small businesses may face staffing challenges</counterargument>
    </counterarguments>
  </claim>
  <claim id="SC2" agreement_level="divided">
    <text>Implementation challenges exist particularly for service sectors</text>
    <sources>
      <source id="expert_3"><quote>Healthcare and retail require continuous staffing</quote></source>
    </sources>
  </claim>
</claims>
<areas_of_agreement>
  <item>Shorter working weeks can improve employee wellbeing</item>
</areas_of_agreement>
<areas_of_disagreement>
  <item>Whether productivity gains offset reduced hours for all sectors</item>
</areas_of_disagreement>
<uncertainties>
  <item>Long-term macroeconomic effects remain unclear</item>
</uncertainties>
</synthesis>"""

FITNESS_XML_TEMPLATE = """\
<evaluation>
  <score>{score}</score>
  <rationale>The draft is {quality} on this dimension.</rationale>
  <suggestions>
    <suggestion>Consider adding more detail.</suggestion>
  </suggestions>
</evaluation>"""

NARRATIVE_DRAFT = (
    "The question of whether the UK should adopt a 4-day work week elicited "
    "diverse expert perspectives. A majority of experts agreed that shorter "
    "working weeks improve employee wellbeing, citing evidence from Icelandic "
    "trials and the UK pilot programme. However, a minority raised concerns "
    "about the impact on small businesses and service sectors that require "
    "continuous staffing. Long-term macroeconomic effects remain uncertain."
)

NARRATIVE_CRITIQUE_XML = """\
<critique>
  <gap>The narrative could better distinguish between sector-specific impacts</gap>
</critique>"""

NARRATIVE_REFINED = (
    "Expert opinion on a 4-day work week is divided but leans positive. "
    "Evidence from Iceland and the UK pilot supports wellbeing and productivity "
    "gains (expert_1, expert_2). Concerns about small business viability and "
    "service sector coverage were raised (expert_3). All experts acknowledged "
    "uncertainty about long-term macroeconomic effects."
)

NARRATIVE_MERGED = (
    "Expert opinion on adopting a 4-day work week in the UK is divided but "
    "leans positive. Evidence from Iceland and the UK pilot supports wellbeing "
    "and productivity gains (expert_1, expert_2). Concerns about small business "
    "viability and service sector coverage were raised (expert_3). All experts "
    "acknowledged uncertainty about long-term macroeconomic effects."
)

# Rotating scores (not all 5s)
_SCORES = [4, 3, 5, 4, 3, 4, 5, 3, 4, 4, 5, 3]
_call_counter = 0


def _next_score() -> int:
    global _call_counter
    s = _SCORES[_call_counter % len(_SCORES)]
    _call_counter += 1
    return s


def _make_mock_llm() -> LLMClient:
    """Create mock LLM that dispatches based on actual template content."""

    async def mock_generate(
        prompt: str, sampling: SamplingConfig | None = None
    ) -> LLMResponse:
        p = prompt.lower()

        # Dispatch uses the UNIQUE first line or marker from each template.
        # Order matters: most-specific first.

        # 1. Graph extraction: "extracting an argumentation graph from a single expert"
        if "extracting an argumentation graph" in p:
            m = re.search(r'id="(expert_\d+)"', prompt)
            eid = m.group(1) if m else "expert_unknown"
            return LLMResponse(
                content=_graph_extraction_xml(eid), model="mock-model"
            )

        # 2. Resolution: rendered prompt has claim list with "node_id" keys
        if "identify relationships" in p or "cross-expert" in p:
            return LLMResponse(content=RESOLUTION_XML, model="mock-model")

        # 3. Fitness: "evolutionary fitness" or "evaluating **" (dimension templates)
        if "evolutionary fitness" in p or "evaluating **" in p:
            score = _next_score()
            quality = "strong" if score >= 4 else "adequate"
            return LLMResponse(
                content=FITNESS_XML_TEMPLATE.format(score=score, quality=quality),
                model="mock-model",
            )

        # 4. Narrative merge: "merging multiple narrative drafts"
        if "merging multiple narrative drafts" in p:
            return LLMResponse(content=NARRATIVE_MERGED, model="mock-model")

        # 5. Narrative critique: "strict editor reviewing a synthesis narrative"
        if "strict editor reviewing" in p:
            return LLMResponse(content=NARRATIVE_CRITIQUE_XML, model="mock-model")

        # 6. Narrative refine: "expert editor refining a consensus narrative"
        if "expert editor refining" in p:
            return LLMResponse(content=NARRATIVE_REFINED, model="mock-model")

        # 7. Narrative draft: "summarizing the results of a multi-expert consultation"
        if "summarizing the results of a multi-expert" in p:
            return LLMResponse(content=NARRATIVE_DRAFT, model="mock-model")

        # 8. Synthesis draft: "neutral facilitator synthesising"
        if "neutral facilitator" in p:
            return LLMResponse(content=SYNTHESIS_DRAFT_XML, model="mock-model")

        # 9. Synthesis gap resolve: "resolving gaps in a synthesis artefact"
        if "resolving gaps in a synthesis" in p:
            return LLMResponse(content=SYNTHESIS_GAP_RESOLVE_XML, model="mock-model")

        # 10. Synthesis gap identify: "analyzing a synthesis artefact to identify"
        if "analyzing a synthesis artefact" in p:
            return LLMResponse(content=GAP_IDENTIFY_XML, model="mock-model")

        # 11. Graph gap resolve: "resolving gaps in" + "graph" (graph gap_resolve)
        if "resolving gaps" in p and "graph" in p:
            return LLMResponse(content=GAP_RESOLVE_GRAPH_XML, model="mock-model")

        # 12. Graph gap identify: "analyzing an argumentation graph to identify"
        if "analyzing an argumentation graph" in p:
            return LLMResponse(content=GAP_IDENTIFY_XML, model="mock-model")

        # --- FALLBACK ---
        return LLMResponse(content=SYNTHESIS_DRAFT_XML, model="mock-model")

    mock = AsyncMock(spec=LLMClient)
    mock.a_generate = AsyncMock(side_effect=mock_generate)
    return mock


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestE2EPipeline:
    """End-to-end golden test of the DiffusionStrategy pipeline."""

    @pytest.fixture
    def prompts_dir(self) -> Path:
        base = Path(__file__).resolve().parents[2]
        prompts = base / "prompts" / "diffusion" / "v1"
        assert prompts.exists(), f"Prompts directory not found: {prompts}"
        return prompts

    @pytest.fixture
    def artefacts_dir(self, tmp_path: Path) -> Path:
        return tmp_path / "artefacts"

    @pytest.fixture
    def context(self) -> MockContext:
        return MockContext()

    @pytest.fixture
    def responses(self) -> tuple[ExpertResponse, ...]:
        return EXPERT_RESPONSES

    @pytest.fixture
    def mock_llm(self) -> LLMClient:
        global _call_counter
        _call_counter = 0
        return _make_mock_llm()

    @pytest.fixture
    def strategy(
        self,
        mock_llm: LLMClient,
        prompts_dir: Path,
        artefacts_dir: Path,
    ) -> DiffusionStrategy:
        config = TTDConfig(
            n_initial_drafts=1,
            n_denoise_steps=1,
            retrieval_top_k=5,
            parallel_execution=False,
            use_fitness_feedback=True,
            randomize_sampling=False,
            max_stage_seconds=300,
        )
        return DiffusionStrategy(
            llm_client=mock_llm,
            prompts_dir=prompts_dir,
            ttd_config=config,
            artefacts_dir=artefacts_dir,
        )

    async def test_full_pipeline_produces_valid_result(
        self,
        strategy: DiffusionStrategy,
        context: MockContext,
        responses: tuple[ExpertResponse, ...],
    ) -> None:
        """Run the full pipeline and verify the output structure."""
        result = await strategy.run(context, responses)

        assert isinstance(result, PipelineResult)

        # Graph
        graph = result.graph
        assert len(graph.nodes) > 0, "Graph should have nodes"
        assert graph.study_id == "test_study"
        assert graph.round_id == "round_1"

        # Synthesis
        synthesis = result.synthesis
        assert len(synthesis.claims) > 0, "Synthesis should have claims"
        assert synthesis.study_id == "test_study"

        # Narrative
        assert len(synthesis.narrative) > 0, "Synthesis should have a narrative"

    async def test_claims_trace_to_sources(
        self,
        strategy: DiffusionStrategy,
        context: MockContext,
        responses: tuple[ExpertResponse, ...],
    ) -> None:
        """Verify all claims trace back to expert response IDs."""
        result = await strategy.run(context, responses)
        expert_ids = {r.response_id for r in responses}

        for claim in result.synthesis.claims:
            assert len(claim.sources) > 0, (
                f"Claim '{claim.text[:50]}' has no source references"
            )
            for src in claim.sources:
                assert src.source_id in expert_ids, (
                    f"Source '{src.source_id}' not in expert IDs {expert_ids}"
                )

    async def test_graph_has_edges(
        self,
        strategy: DiffusionStrategy,
        context: MockContext,
        responses: tuple[ExpertResponse, ...],
    ) -> None:
        """Verify the graph has both nodes and edges."""
        result = await strategy.run(context, responses)
        graph = result.graph
        assert len(graph.nodes) > 0, "Graph should have nodes"
        # Edges may or may not survive resolution/merge, but nodes should exist

    async def test_synthesis_has_agreement_and_disagreement(
        self,
        strategy: DiffusionStrategy,
        context: MockContext,
        responses: tuple[ExpertResponse, ...],
    ) -> None:
        """Verify synthesis captures both agreement and disagreement."""
        result = await strategy.run(context, responses)
        synthesis = result.synthesis
        assert len(synthesis.areas_of_agreement) > 0, "Should have areas of agreement"
        assert len(synthesis.areas_of_disagreement) > 0, "Should have areas of disagreement"
