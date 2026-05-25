"""Tests for prompt rendering with chevron."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from consensus.summarise.prompts import PromptRenderer


class TestPromptRenderer:
    """Tests for PromptRenderer class."""

    def test_init_with_valid_template(self, tmp_path: Path) -> None:
        """PromptRenderer initializes with a valid template path."""
        template = tmp_path / "test.mustache"
        template.write_text("Hello {{name}}")

        renderer = PromptRenderer(template)
        assert renderer.template_path == template

    def test_init_with_missing_template_raises(self, tmp_path: Path) -> None:
        """PromptRenderer raises FileNotFoundError for missing template."""
        missing = tmp_path / "nonexistent.mustache"

        with pytest.raises(FileNotFoundError):
            PromptRenderer(missing)

    def test_render_simple_variable(self, tmp_path: Path) -> None:
        """Render handles simple variable substitution."""
        template = tmp_path / "test.mustache"
        template.write_text("Hello {{name}}")

        renderer = PromptRenderer(template)
        result = renderer.render(name="World")

        assert result == "Hello World"

    def test_render_section_iteration(self, tmp_path: Path) -> None:
        """Render handles section iteration."""
        template = tmp_path / "test.mustache"
        template.write_text("{{#items}}[{{.}}]{{/items}}")

        renderer = PromptRenderer(template)
        result = renderer.render(items=["a", "b", "c"])

        assert result == "[a][b][c]"

    def test_render_nested_section(self, tmp_path: Path) -> None:
        """Render handles nested sections with objects."""
        template = tmp_path / "test.mustache"
        template.write_text("{{#users}}{{name}}: {{email}}\n{{/users}}")

        renderer = PromptRenderer(template)
        result = renderer.render(
            users=[
                {"name": "Alice", "email": "alice@example.com"},
                {"name": "Bob", "email": "bob@example.com"},
            ]
        )

        assert "Alice: alice@example.com" in result
        assert "Bob: bob@example.com" in result

    def test_render_conditional_section(self, tmp_path: Path) -> None:
        """Render handles conditional sections."""
        template = tmp_path / "test.mustache"
        template.write_text("{{#show_secret}}SECRET{{/show_secret}}{{^show_secret}}HIDDEN{{/show_secret}}")

        renderer = PromptRenderer(template)

        result_shown = renderer.render(show_secret=True)
        result_hidden = renderer.render(show_secret=False)

        assert result_shown == "SECRET"
        assert result_hidden == "HIDDEN"

    def test_render_empty_list_section(self, tmp_path: Path) -> None:
        """Render handles empty lists correctly."""
        template = tmp_path / "test.mustache"
        template.write_text("{{#items}}item{{/items}}{{^items}}none{{/items}}")

        renderer = PromptRenderer(template)

        result_items = renderer.render(items=["a"])
        result_empty = renderer.render(items=[])

        assert result_items == "item"
        assert result_empty == "none"

    def test_render_special_chars_escaped(self, tmp_path: Path) -> None:
        """Render escapes HTML special characters by default."""
        template = tmp_path / "test.mustache"
        template.write_text("{{content}}")

        renderer = PromptRenderer(template)
        result = renderer.render(content="<script>alert('xss')</script>")

        assert "<script>" not in result
        assert "&lt;script&gt;" in result

    def test_render_triple_mustache_unescaped(self, tmp_path: Path) -> None:
        """Triple mustache renders content unescaped."""
        template = tmp_path / "test.mustache"
        template.write_text("{{{content}}}")

        renderer = PromptRenderer(template)
        result = renderer.render(content="<b>bold</b>")

        assert result == "<b>bold</b>"

    def test_render_comments_ignored(self, tmp_path: Path) -> None:
        """Render ignores mustache comments."""
        template = tmp_path / "test.mustache"
        template.write_text("Hello{{! this is a comment }}World")

        renderer = PromptRenderer(template)
        result = renderer.render()

        assert result == "HelloWorld"


class TestPromptRendererFactory:
    """Tests for PromptRenderer factory methods."""

    def test_from_template_name(self, tmp_path: Path) -> None:
        """from_template_name creates renderer for template in directory."""
        template = tmp_path / "test.mustache"
        template.write_text("Hello {{name}}")

        renderer = PromptRenderer.from_template_name(tmp_path, "test.mustache")
        result = renderer.render(name="World")

        assert result == "Hello World"

    def test_from_template_name_with_partials(self, tmp_path: Path) -> None:
        """from_template_name sets up partials directory if exists."""
        # Create main template and partials dir
        template = tmp_path / "main.mustache"
        partials_dir = tmp_path / "partials"
        partials_dir.mkdir()
        partial = partials_dir / "greeting.mustache"

        template.write_text("{{>greeting}}")
        partial.write_text("Hello {{name}}!")

        renderer = PromptRenderer.from_template_name(tmp_path, "main.mustache")
        result = renderer.render(name="World")

        assert result == "Hello World!"


class TestPromptRendererVersion:
    """Tests for version extraction from template paths."""

    def test_version_extracted_from_path(self, tmp_path: Path) -> None:
        """Version is extracted from path segment matching 'v' + digits."""
        v1_dir = tmp_path / "prompts" / "v1"
        v1_dir.mkdir(parents=True)
        template = v1_dir / "test.mustache"
        template.write_text("")

        renderer = PromptRenderer(template)
        assert renderer.version == "v1"

    def test_version_unknown_if_not_in_path(self, tmp_path: Path) -> None:
        """Version is 'unknown' if no v-prefixed segment found."""
        template = tmp_path / "test.mustache"
        template.write_text("")

        renderer = PromptRenderer(template)
        assert renderer.version == "unknown"

    def test_version_handles_v2_v10_etc(self, tmp_path: Path) -> None:
        """Version extraction handles multi-digit versions."""
        v10_dir = tmp_path / "prompts" / "v10"
        v10_dir.mkdir(parents=True)
        template = v10_dir / "test.mustache"
        template.write_text("")

        renderer = PromptRenderer(template)
        assert renderer.version == "v10"


class TestPromptRendererValidation:
    """Tests for template variable validation."""

    def test_get_template_variables(self, tmp_path: Path) -> None:
        """get_template_variables extracts variable names from template."""
        template = tmp_path / "test.mustache"
        template.write_text("{{name}} {{#items}}{{.}}{{/items}} {{user.email}}")

        renderer = PromptRenderer(template)
        variables = renderer.get_template_variables()

        assert "name" in variables
        assert "items" in variables
        assert "user.email" in variables

    def test_validate_context_with_missing_vars(self, tmp_path: Path) -> None:
        """validate_context returns warnings for missing variables."""
        template = tmp_path / "test.mustache"
        template.write_text("{{name}} {{email}}")

        renderer = PromptRenderer(template)
        warnings = renderer.validate_context({"name": "Alice"})

        assert len(warnings) == 1
        assert "email" in warnings[0]

    def test_validate_context_with_all_vars(self, tmp_path: Path) -> None:
        """validate_context returns no warnings when all vars provided."""
        template = tmp_path / "test.mustache"
        template.write_text("{{name}} {{email}}")

        renderer = PromptRenderer(template)
        warnings = renderer.validate_context({"name": "Alice", "email": "alice@test.com"})

        assert len(warnings) == 0


class TestPromptRendererWithRealTemplates:
    """Integration tests using real template files."""

    @pytest.fixture
    def prompts_dir(self) -> Path:
        """Return the prompts directory."""
        return Path(__file__).parent.parent.parent / "prompts"

    def test_render_real_graph_template(self, prompts_dir: Path) -> None:
        """Real graph gap_identify template renders without error."""
        template_path = prompts_dir / "diffusion" / "v1" / "graph" / "gap_identify.mustache"
        if not template_path.exists():
            pytest.skip(f"Template not found: {template_path}")

        renderer = PromptRenderer(template_path)

        # Provide minimal context matching template variables
        result = renderer.render(
            draft={
                "nodes": [
                    {
                        "node_id": "c1",
                        "node_type": "claim",
                        "text": "Test claim",
                        "sources": ["r1"],
                        "evidence": [{"source_id": "r1", "quote": "test"}],
                    }
                ],
                "edges": [],
            },
            fitness_feedback="Test feedback",
        )

        assert len(result) > 0
        assert "Test claim" in result

    def test_render_real_synthesis_template(self, prompts_dir: Path) -> None:
        """Real synthesis gap_identify template renders without error."""
        template_path = prompts_dir / "diffusion" / "v1" / "synthesis" / "gap_identify.mustache"
        if not template_path.exists():
            pytest.skip(f"Template not found: {template_path}")

        renderer = PromptRenderer(template_path)

        # Provide minimal context
        result = renderer.render(
            draft={
                "claims": [
                    {
                        "claim_id": "c1",
                        "text": "Test claim",
                        "agreement_level": "consensus",
                        "sources": [{"source_id": "r1"}],
                    }
                ],
                "areas_of_agreement": ["Agreement point"],
                "areas_of_disagreement": [],
                "uncertainties": [],
            },
            fitness_feedback=None,
        )

        assert len(result) > 0
        assert "Test claim" in result


