"""YAML I/O with deterministic formatting for diffable artefacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import yaml


class _DeterministicDumper(yaml.SafeDumper):
    """YAML dumper that produces deterministic, diffable output."""

    pass


def _str_representer(dumper: yaml.SafeDumper, data: str) -> yaml.ScalarNode:
    """Use literal block style for multiline strings."""
    if "\n" in data:
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


_DeterministicDumper.add_representer(str, _str_representer)


def load_yaml(path: Union[str, Path]) -> Any:
    """Load a YAML file and return its contents.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed YAML content.

    Raises:
        FileNotFoundError: If the file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(data: Any, path: Union[str, Path]) -> None:
    """Save data to a YAML file with deterministic formatting.

    Creates parent directories if they don't exist.
    Uses literal block style for multiline strings to improve readability.
    Keys are sorted for consistent ordering.

    Args:
        data: Data to serialize.
        path: Destination path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(
            data,
            f,
            Dumper=_DeterministicDumper,
            default_flow_style=False,
            sort_keys=True,
            allow_unicode=True,
            width=120,
        )


