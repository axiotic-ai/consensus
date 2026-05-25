"""Tests for evidence quality (evidence_type) annotation pipeline."""

from datetime import datetime, timezone

from consensus.domain.models import ArgumentationGraph, GraphNode, GraphEdge
from consensus.diffusion.state_io import inject_evidence_types, serialize_artefact


def _make_graph(node_annotations=()):
    return ArgumentationGraph(
        schema_version="1.0",
        study_id="s1",
        round_id="r1",
        question_id="q1",
        generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        model="test",
        prompt_version="v1",
        code_version="abc123",
        nodes=(
            GraphNode(node_id="e001", node_type="evidence_quote", text="Evidence text", sources=("expert1",)),
            GraphNode(node_id="c001", node_type="claim", text="A claim", sources=("expert1",)),
        ),
        edges=(
            GraphEdge(edge_id="x001", edge_type="supports", from_node="e001", to_node="c001", sources=("expert1",)),
        ),
        node_annotations=node_annotations,
    )


class TestNodeAnnotationsModel:
    def test_default_empty(self):
        g = _make_graph()
        assert g.node_annotations == ()

    def test_stores_annotations(self):
        g = _make_graph(node_annotations=(("e001", "evidence_type", "statistic"),))
        assert g.node_annotations == (("e001", "evidence_type", "statistic"),)


class TestInjectEvidenceTypes:
    def test_injects_type_on_matching_node(self):
        d = {
            "nodes": [{"node_id": "e001", "node_type": "evidence_quote"}],
            "node_annotations": [["e001", "evidence_type", "research_finding"]],
        }
        inject_evidence_types(d)
        assert d["nodes"][0]["evidence_type"] == "research_finding"

    def test_skips_nodes_without_annotation(self):
        d = {
            "nodes": [{"node_id": "c001", "node_type": "claim"}],
            "node_annotations": [],
        }
        inject_evidence_types(d)
        assert "evidence_type" not in d["nodes"][0]

    def test_no_annotations_key(self):
        d = {"nodes": [{"node_id": "c001"}]}
        inject_evidence_types(d)
        assert "evidence_type" not in d["nodes"][0]


class TestSerializeArtefactWithAnnotations:
    def test_graph_serialisation_includes_evidence_type(self):
        g = _make_graph(node_annotations=(("e001", "evidence_type", "case_study"),))
        result = serialize_artefact(g)
        assert result["type"] == "graph"
        node_e001 = [n for n in result["nodes"] if n["node_id"] == "e001"][0]
        assert node_e001["evidence_type"] == "case_study"

    def test_graph_serialisation_without_annotations(self):
        g = _make_graph()
        result = serialize_artefact(g)
        node_e001 = [n for n in result["nodes"] if n["node_id"] == "e001"][0]
        assert "evidence_type" not in node_e001


class TestParserEvidenceType:
    """Test that _parse_extraction extracts evidence_type annotations."""

    def test_parse_extraction_with_evidence_type(self):
        from unittest.mock import MagicMock
        from consensus.diffusion.graph_tasks import GraphDraftGenerator

        task = GraphDraftGenerator.__new__(GraphDraftGenerator)
        task._code_version = "test"

        xml = '''```xml
<graph>
  <nodes>
    <node id="e001" type="evidence_quote" evidence_type="statistic">
      <text>42% of respondents agreed</text>
      <sources><source>expert1</source></sources>
    </node>
    <node id="c001" type="claim">
      <text>Most people agree</text>
      <sources><source>expert1</source></sources>
    </node>
  </nodes>
  <edges>
    <edge id="x001" type="supports" from="e001" to="c001"/>
  </edges>
</graph>
```'''
        result = task._parse_extraction(xml, "test-model", 0, "expert1")
        assert len(result.node_annotations) == 1
        assert result.node_annotations[0] == ("expert1_e001", "evidence_type", "statistic")

    def test_parse_extraction_omits_invalid_type(self):
        from consensus.diffusion.graph_tasks import GraphDraftGenerator

        task = GraphDraftGenerator.__new__(GraphDraftGenerator)
        task._code_version = "test"

        xml = '''```xml
<graph>
  <nodes>
    <node id="e001" type="evidence_quote" evidence_type="invalid_type">
      <text>Some evidence</text>
      <sources><source>expert1</source></sources>
    </node>
  </nodes>
  <edges/>
</graph>
```'''
        result = task._parse_extraction(xml, "test-model", 0, "expert1")
        assert len(result.node_annotations) == 0

    def test_parse_extraction_no_evidence_type(self):
        from consensus.diffusion.graph_tasks import GraphDraftGenerator

        task = GraphDraftGenerator.__new__(GraphDraftGenerator)
        task._code_version = "test"

        xml = '''```xml
<graph>
  <nodes>
    <node id="e001" type="evidence_quote">
      <text>Some evidence</text>
      <sources><source>expert1</source></sources>
    </node>
  </nodes>
  <edges/>
</graph>
```'''
        result = task._parse_extraction(xml, "test-model", 0, "expert1")
        assert len(result.node_annotations) == 0
