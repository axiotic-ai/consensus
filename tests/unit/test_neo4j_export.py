"""Unit tests for Neo4j export utilities."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from consensus.domain.models import (
    ArgumentationGraph,
    GraphEdge,
    GraphNode,
    SourceReference,
)
from consensus.io.neo4j_export import (
    _escape_cypher_string,
    _format_string_list,
    _sanitize_variable_name,
    to_cypher,
)


class TestEscapeCypherString:
    """Tests for Cypher string escaping."""

    def test_plain_string(self) -> None:
        """Plain strings pass through unchanged."""
        assert _escape_cypher_string("hello world") == "hello world"

    def test_single_quotes(self) -> None:
        """Single quotes are escaped."""
        assert _escape_cypher_string("it's a test") == "it\\'s a test"

    def test_backslashes(self) -> None:
        """Backslashes are escaped."""
        assert _escape_cypher_string("path\\to\\file") == "path\\\\to\\\\file"

    def test_newlines(self) -> None:
        """Newlines are escaped."""
        assert _escape_cypher_string("line1\nline2") == "line1\\nline2"

    def test_carriage_returns(self) -> None:
        """Carriage returns are escaped."""
        assert _escape_cypher_string("line1\rline2") == "line1\\rline2"

    def test_combined_escapes(self) -> None:
        """Multiple escape characters in one string."""
        result = _escape_cypher_string("it's a\\test\nwith breaks")
        assert result == "it\\'s a\\\\test\\nwith breaks"


class TestSanitizeVariableName:
    """Tests for Cypher variable name sanitization."""

    def test_valid_name(self) -> None:
        """Valid names pass through unchanged."""
        assert _sanitize_variable_name("claim_1") == "claim_1"

    def test_starts_with_number(self) -> None:
        """Names starting with numbers get prefixed."""
        assert _sanitize_variable_name("123abc") == "n_123abc"

    def test_special_characters(self) -> None:
        """Special characters are replaced with underscores."""
        assert _sanitize_variable_name("expert-1:claim") == "expert_1_claim"

    def test_dots_replaced(self) -> None:
        """Dots are replaced with underscores."""
        assert _sanitize_variable_name("node.id.1") == "node_id_1"


class TestFormatStringList:
    """Tests for Cypher array literal formatting."""

    def test_empty_list(self) -> None:
        """Empty lists produce empty array literal."""
        assert _format_string_list(()) == "[]"
        assert _format_string_list([]) == "[]"

    def test_single_item(self) -> None:
        """Single item list."""
        assert _format_string_list(("expert1",)) == "['expert1']"

    def test_multiple_items(self) -> None:
        """Multiple items are comma-separated."""
        result = _format_string_list(["a", "b", "c"])
        assert result == "['a', 'b', 'c']"

    def test_items_with_quotes(self) -> None:
        """Items containing quotes are escaped."""
        result = _format_string_list(["it's", "a test"])
        assert result == "['it\\'s', 'a test']"


class TestToCypher:
    """Tests for full Cypher script generation."""

    @pytest.fixture
    def minimal_graph(self) -> ArgumentationGraph:
        """Create a minimal graph for testing."""
        return ArgumentationGraph(
            schema_version="1.0",
            study_id="test_study",
            round_id="1",
            question_id="q1",
            generated_at=datetime(2026, 1, 20, 12, 0, 0, tzinfo=timezone.utc),
            model="test-model",
            prompt_version="v1",
            code_version="abc123",
            nodes=(),
            edges=(),
        )

    @pytest.fixture
    def sample_graph(self) -> ArgumentationGraph:
        """Create a sample graph with nodes and edges."""
        return ArgumentationGraph(
            schema_version="1.0",
            study_id="ai_education",
            round_id="1",
            question_id="benefits",
            generated_at=datetime(2026, 1, 20, 12, 0, 0, tzinfo=timezone.utc),
            model="claude-sonnet-4",
            prompt_version="v1/graph",
            code_version="def456",
            nodes=(
                GraphNode(
                    node_id="expert1_c1",
                    node_type="claim",
                    text="AI tutoring improves learning outcomes",
                    sources=("expert1",),
                    evidence=(
                        SourceReference(
                            source_id="expert1",
                            quote="Studies show 0.5 SD improvement",
                        ),
                    ),
                ),
                GraphNode(
                    node_id="expert1_e1",
                    node_type="evidence_quote",
                    text="Meta-analysis of 50 studies",
                    sources=("expert1",),
                    evidence=(),
                ),
                GraphNode(
                    node_id="expert2_cc1",
                    node_type="counterclaim",
                    text="Benefits are overstated in literature",
                    sources=("expert2",),
                    evidence=(),
                ),
            ),
            edges=(
                GraphEdge(
                    edge_id="e1",
                    edge_type="supports",
                    from_node="expert1_e1",
                    to_node="expert1_c1",
                    sources=("expert1",),
                    evidence=(),
                ),
                GraphEdge(
                    edge_id="e2",
                    edge_type="attacks",
                    from_node="expert2_cc1",
                    to_node="expert1_c1",
                    sources=("expert2",),
                    evidence=(),
                ),
            ),
        )

    def test_empty_graph_generates_study_node(self, minimal_graph: ArgumentationGraph) -> None:
        """Empty graph still generates Study metadata node."""
        cypher = to_cypher(minimal_graph)

        assert "CREATE (study:Study {" in cypher
        assert "study_id: 'test_study'" in cypher
        assert "round_id: '1'" in cypher
        assert "question_id: 'q1'" in cypher
        assert "Total: 0 nodes, 0 relationships" in cypher

    def test_generates_header_comment(self, minimal_graph: ArgumentationGraph) -> None:
        """Script includes identifying header comment."""
        cypher = to_cypher(minimal_graph)

        assert "// Generated by consensus.io.neo4j_export" in cypher
        assert "// Study: test_study" in cypher

    def test_generates_nodes_with_labels(self, sample_graph: ArgumentationGraph) -> None:
        """Nodes are created with appropriate labels."""
        cypher = to_cypher(sample_graph)

        # Claim node
        assert ":Claim {" in cypher
        assert "node_id: 'expert1_c1'" in cypher
        assert "AI tutoring improves learning outcomes" in cypher

        # Evidence node
        assert ":Evidence {" in cypher
        assert "node_id: 'expert1_e1'" in cypher

        # Counterclaim node
        assert ":Counterclaim {" in cypher
        assert "node_id: 'expert2_cc1'" in cypher

    def test_generates_relationships(self, sample_graph: ArgumentationGraph) -> None:
        """Relationships are created with correct types."""
        cypher = to_cypher(sample_graph)

        # SUPPORTS relationship
        assert "[:SUPPORTS {" in cypher
        assert "edge_id: 'e1'" in cypher

        # ATTACKS relationship
        assert "[:ATTACKS {" in cypher
        assert "edge_id: 'e2'" in cypher

    def test_relationships_use_match(self, sample_graph: ArgumentationGraph) -> None:
        """Relationships use MATCH to find nodes by node_id."""
        cypher = to_cypher(sample_graph)

        assert "MATCH (from {node_id: 'expert1_e1'}), (to {node_id: 'expert1_c1'})" in cypher

    def test_sources_as_array(self, sample_graph: ArgumentationGraph) -> None:
        """Sources are formatted as Cypher arrays."""
        cypher = to_cypher(sample_graph)

        assert "sources: ['expert1']" in cypher
        assert "sources: ['expert2']" in cypher

    def test_datetime_format(self, minimal_graph: ArgumentationGraph) -> None:
        """Generated timestamp uses datetime() function."""
        cypher = to_cypher(minimal_graph)

        assert "datetime('2026-01-20T12:00:00+00:00')" in cypher

    def test_escapes_special_characters_in_text(self) -> None:
        """Text with special characters is properly escaped."""
        graph = ArgumentationGraph(
            schema_version="1.0",
            study_id="test",
            round_id="1",
            question_id="q1",
            generated_at=datetime(2026, 1, 20, tzinfo=timezone.utc),
            model="test",
            prompt_version="v1",
            code_version="abc",
            nodes=(
                GraphNode(
                    node_id="n1",
                    node_type="claim",
                    text="It's a test with\nnewlines",
                    sources=("expert1",),
                    evidence=(),
                ),
            ),
            edges=(),
        )

        cypher = to_cypher(graph)

        # Quotes escaped
        assert "It\\'s a test" in cypher
        # Newlines escaped
        assert "\\n" in cypher

    def test_summary_count(self, sample_graph: ArgumentationGraph) -> None:
        """Final comment shows correct counts."""
        cypher = to_cypher(sample_graph)

        assert "// Total: 3 nodes, 2 relationships" in cypher


class TestExportToNeo4jImportError:
    """Tests for import error handling when neo4j is not installed."""

    @pytest.mark.asyncio
    async def test_raises_import_error_without_neo4j(self) -> None:
        """export_to_neo4j raises ImportError with helpful message."""
        import sys
        from unittest.mock import patch

        from consensus.io.neo4j_export import export_to_neo4j

        # Create a minimal graph
        graph = ArgumentationGraph(
            schema_version="1.0",
            study_id="test",
            round_id="1",
            question_id="q1",
            generated_at=datetime(2026, 1, 20, tzinfo=timezone.utc),
            model="test",
            prompt_version="v1",
            code_version="abc",
            nodes=(),
            edges=(),
        )

        # Mock the import to fail
        with patch.dict(sys.modules, {"neo4j": None}):
            # Force reimport of the module to trigger the import
            # The actual implementation uses a local import, so we need to
            # patch differently
            pass

        # The function uses a local import, so it will fail at runtime
        # if neo4j is not installed. We test the error message.
        # Since neo4j might be installed in the test environment,
        # we skip this test if it is.
        try:
            import neo4j  # noqa: F401
            pytest.skip("neo4j is installed, cannot test ImportError")
        except ImportError:
            with pytest.raises(ImportError, match="neo4j package is required"):
                await export_to_neo4j(
                    graph,
                    uri="bolt://localhost:7687",
                    auth=("neo4j", "password"),
                )
