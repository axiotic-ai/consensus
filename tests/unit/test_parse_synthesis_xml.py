"""Unit tests for _parse_synthesis_xml — the highest-complexity untested function.

Coverage audit by Kvasir identified this function (complexity 31) as having
zero test coverage despite being critical to the aggregation pipeline.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from consensus.summarise.committee.aggregation import _parse_synthesis_xml


def _make_context(**overrides):
    ctx = MagicMock()
    ctx.study_id = overrides.get("study_id", "study-1")
    ctx.round_id = overrides.get("round_id", "round-1")
    ctx.question_id = overrides.get("question_id", "q-1")
    ctx.code_version = overrides.get("code_version", "0.1.0")
    ctx.question_text = overrides.get("question_text", "What is X?")
    return ctx


MINIMAL_XML = """<synthesis>
  <claims>
    <claim id="c1" agreement="consensus" corroboration_count="3">
      <text>Claim one text.</text>
      <sources>
        <source expert_id="e1"><quote>quote one</quote><confidence>high</confidence></source>
        <source expert_id="e2"><quote>quote two</quote></source>
      </sources>
      <counterarguments>
        <counterargument>A counter point.</counterargument>
      </counterarguments>
    </claim>
  </claims>
  <areas_of_agreement><area>They agree on X</area></areas_of_agreement>
  <areas_of_disagreement><area>They disagree on Y</area></areas_of_disagreement>
  <uncertainties><uncertainty>Uncertain about Z</uncertainty></uncertainties>
  <minority_reports>
    <report expert_id="e3">
      <position>Dissenting view</position>
      <committee_assessment>Noted but overruled</committee_assessment>
    </report>
  </minority_reports>
  <narrative>This is the narrative.</narrative>
</synthesis>"""


class TestParseSynthesisXmlBasic:
    """Core parsing of a well-formed XML response."""

    def test_parses_claims(self):
        s = _parse_synthesis_xml(MINIMAL_XML, _make_context(), "model-1", "v1")
        assert len(s.claims) == 1
        c = s.claims[0]
        assert c.claim_id == "c1"
        assert c.agreement_level == "consensus"
        assert c.corroboration_count == 3
        assert "Claim one" in c.text

    def test_parses_sources(self):
        s = _parse_synthesis_xml(MINIMAL_XML, _make_context(), "model-1", "v1")
        c = s.claims[0]
        assert len(c.sources) == 2
        assert c.sources[0].source_id == "e1"
        assert c.sources[0].quote == "quote one"
        assert c.sources[0].confidence == "high"
        # Second source has no confidence element
        assert c.sources[1].confidence is None

    def test_parses_counterarguments(self):
        s = _parse_synthesis_xml(MINIMAL_XML, _make_context(), "model-1", "v1")
        assert len(s.claims[0].counterarguments) == 1
        assert "counter point" in s.claims[0].counterarguments[0]

    def test_parses_areas(self):
        s = _parse_synthesis_xml(MINIMAL_XML, _make_context(), "model-1", "v1")
        assert len(s.areas_of_agreement) == 1
        assert len(s.areas_of_disagreement) == 1
        assert len(s.uncertainties) == 1

    def test_parses_minority_reports(self):
        s = _parse_synthesis_xml(MINIMAL_XML, _make_context(), "model-1", "v1")
        assert len(s.minority_reports) == 1
        mr = s.minority_reports[0]
        assert "e3" in mr.expert_ids
        assert "Dissenting" in mr.position

    def test_parses_narrative(self):
        s = _parse_synthesis_xml(MINIMAL_XML, _make_context(), "model-1", "v1")
        assert s.narrative == "This is the narrative."

    def test_metadata_from_context(self):
        ctx = _make_context(study_id="s42", round_id="r7", question_id="q99")
        s = _parse_synthesis_xml(MINIMAL_XML, ctx, "gpt-4", "v2")
        assert s.study_id == "s42"
        assert s.round_id == "r7"
        assert s.question_id == "q99"
        assert s.model == "gpt-4"
        assert s.prompt_version == "v2"

    def test_panel_size_propagated(self):
        s = _parse_synthesis_xml(MINIMAL_XML, _make_context(), "m", "v1", panel_size=5)
        assert s.claims[0].panel_size == 5


class TestParseSynthesisXmlEdgeCases:
    """Edge cases and robustness."""

    def test_empty_claims(self):
        xml = "<synthesis><claims></claims><narrative>N</narrative></synthesis>"
        s = _parse_synthesis_xml(xml, _make_context(), "m", "v1")
        assert len(s.claims) == 0

    def test_no_claims_element(self):
        xml = "<synthesis><narrative>Only narrative</narrative></synthesis>"
        s = _parse_synthesis_xml(xml, _make_context(), "m", "v1")
        assert len(s.claims) == 0

    def test_missing_optional_sections(self):
        xml = """<synthesis>
          <claims><claim id="c1" agreement="majority">
            <text>T</text>
          </claim></claims>
          <narrative>N</narrative>
        </synthesis>"""
        s = _parse_synthesis_xml(xml, _make_context(), "m", "v1")
        assert s.areas_of_agreement == ()
        assert s.areas_of_disagreement == ()
        assert s.uncertainties == ()
        assert s.minority_reports == ()

    def test_corroboration_count_non_numeric(self):
        xml = """<synthesis><claims>
          <claim id="c1" agreement="divided" corroboration_count="many">
            <text>T</text>
          </claim>
        </claims><narrative>N</narrative></synthesis>"""
        s = _parse_synthesis_xml(xml, _make_context(), "m", "v1")
        assert s.claims[0].corroboration_count is None

    def test_source_with_source_id_attr(self):
        """Fallback to source_id attribute when expert_id missing."""
        xml = """<synthesis><claims>
          <claim id="c1" agreement="consensus">
            <text>T</text>
            <sources><source source_id="src-fallback"><quote>q</quote></source></sources>
          </claim>
        </claims><narrative>N</narrative></synthesis>"""
        s = _parse_synthesis_xml(xml, _make_context(), "m", "v1")
        assert s.claims[0].sources[0].source_id == "src-fallback"

    def test_empty_counterargument_skipped(self):
        xml = """<synthesis><claims>
          <claim id="c1" agreement="divided">
            <text>T</text>
            <counterarguments>
              <counterargument>  </counterargument>
              <counterargument>Valid</counterargument>
            </counterarguments>
          </claim>
        </claims><narrative>N</narrative></synthesis>"""
        s = _parse_synthesis_xml(xml, _make_context(), "m", "v1")
        assert len(s.claims[0].counterarguments) == 1

    def test_invalid_xml_raises(self):
        with pytest.raises(Exception):
            _parse_synthesis_xml("<broken", _make_context(), "m", "v1")

    def test_multiple_claims(self):
        xml = """<synthesis><claims>
          <claim id="c1" agreement="consensus"><text>One</text></claim>
          <claim id="c2" agreement="divided"><text>Two</text></claim>
          <claim id="c3" agreement="majority"><text>Three</text></claim>
        </claims><narrative>N</narrative></synthesis>"""
        s = _parse_synthesis_xml(xml, _make_context(), "m", "v1")
        assert len(s.claims) == 3
        assert [c.claim_id for c in s.claims] == ["c1", "c2", "c3"]
