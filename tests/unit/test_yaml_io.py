"""Unit tests for YAML I/O operations."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from consensus.io import load_yaml, save_yaml


class TestLoadYaml:
    """Tests for load_yaml function."""

    def test_load_simple_yaml(self, tmp_path: Path) -> None:
        """Load a simple YAML file."""
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text("key: value\ncount: 42\n")

        result = load_yaml(yaml_file)

        assert result == {"key": "value", "count": 42}

    def test_load_nested_yaml(self, tmp_path: Path) -> None:
        """Load YAML with nested structures."""
        yaml_file = tmp_path / "nested.yaml"
        yaml_file.write_text("parent:\n  child: value\n  list:\n    - a\n    - b\n")

        result = load_yaml(yaml_file)

        assert result == {"parent": {"child": "value", "list": ["a", "b"]}}

    def test_load_nonexistent_file(self) -> None:
        """Raise FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError):
            load_yaml("/nonexistent/path.yaml")


class TestSaveYaml:
    """Tests for save_yaml function."""

    def test_save_simple_yaml(self, tmp_path: Path) -> None:
        """Save and reload a simple dict."""
        yaml_file = tmp_path / "output.yaml"
        data = {"key": "value", "count": 42}

        save_yaml(data, yaml_file)
        result = load_yaml(yaml_file)

        assert result == data

    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        """Create parent directories if they don't exist."""
        yaml_file = tmp_path / "nested" / "dir" / "output.yaml"
        data = {"test": "data"}

        save_yaml(data, yaml_file)

        assert yaml_file.exists()
        assert load_yaml(yaml_file) == data

    def test_multiline_strings_use_literal_style(self, tmp_path: Path) -> None:
        """Multiline strings should use literal block style."""
        yaml_file = tmp_path / "multiline.yaml"
        data = {"text": "line one\nline two\nline three"}

        save_yaml(data, yaml_file)
        content = yaml_file.read_text()

        # Literal block style uses |
        assert "|" in content

    def test_deterministic_key_ordering(self, tmp_path: Path) -> None:
        """Keys should be sorted for deterministic output."""
        yaml_file = tmp_path / "sorted.yaml"
        data = {"zebra": 1, "apple": 2, "mango": 3}

        save_yaml(data, yaml_file)
        content = yaml_file.read_text()

        # Check key order in output
        apple_pos = content.find("apple")
        mango_pos = content.find("mango")
        zebra_pos = content.find("zebra")

        assert apple_pos < mango_pos < zebra_pos



