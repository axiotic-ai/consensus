"""Prompt rendering using Mustache templates via chevron.

Provides flexible template rendering for all prompt types in the pipeline.
Templates use Mustache syntax and are rendered using the chevron library.

Example usage:
    >>> from pathlib import Path
    >>> renderer = PromptRenderer.from_template_name(
    ...     Path("prompts/diffusion/v1/graph"),
    ...     "gap_identify.mustache",
    ... )
    >>> prompt = renderer.render(draft=my_graph, fitness_feedback="...")
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import chevron

__all__ = ["PromptRenderer"]

logger = logging.getLogger(__name__)


class PromptRenderer:
    """Renders prompts from Mustache templates using chevron.

    This class provides flexible template rendering with support for:
    - Full Mustache spec: sections, iteration, conditionals, partials
    - Arbitrary context variables via **kwargs
    - Optional partials directory for shared template snippets
    - Template variable validation

    Attributes:
        version: Extracted version string from the template path.

    Example:
        >>> renderer = PromptRenderer(
        ...     Path("prompts/diffusion/v1/graph/gap_identify.mustache")
        ... )
        >>> prompt = renderer.render(
        ...     draft={"nodes": [...], "edges": [...]},
        ...     fitness_feedback="Coverage is weak...",
        ... )
    """

    def __init__(
        self,
        template_path: Path,
        partials_dir: Path | None = None,
    ) -> None:
        """Initialize the renderer with a specific template.

        Args:
            template_path: Full path to the .mustache template file.
            partials_dir: Optional directory containing partial templates.
                Partials can be referenced in templates as {{> partial_name}}.

        Raises:
            FileNotFoundError: If template_path does not exist.
        """
        self._template_path = Path(template_path)
        self._partials_dir = Path(partials_dir) if partials_dir else None
        self._version = self._extract_version(self._template_path)

        # Validate template exists at init time (fail fast)
        if not self._template_path.exists():
            raise FileNotFoundError(f"Template not found: {self._template_path}")

        # Cache template content
        self._template_content: str | None = None

    @classmethod
    def from_template_name(
        cls,
        base_dir: Path,
        template_name: str,
    ) -> PromptRenderer:
        """Create a renderer for a template in a directory.

        This factory method simplifies creation when you have a base directory
        and template name. It automatically looks for a 'partials' subdirectory.

        Args:
            base_dir: Directory containing the template (e.g., prompts/diffusion/v1/graph).
            template_name: Template filename (e.g., "gap_identify.mustache").

        Returns:
            Configured PromptRenderer instance.

        Example:
            >>> renderer = PromptRenderer.from_template_name(
            ...     Path("prompts/diffusion/v1/graph"),
            ...     "draft.mustache",
            ... )
        """
        template_path = Path(base_dir) / template_name
        partials_dir = Path(base_dir) / "partials"

        return cls(
            template_path=template_path,
            partials_dir=partials_dir if partials_dir.exists() else None,
        )

    @property
    def version(self) -> str:
        """Return the prompt version string extracted from the path.

        The version is extracted from the path by looking for a segment
        matching the pattern 'v' followed by digits (e.g., 'v1', 'v2').

        Returns:
            Version string like 'v1', or 'unknown' if not found.
        """
        return self._version

    @property
    def template_path(self) -> Path:
        """Return the path to the template file."""
        return self._template_path

    def render(self, **context: Any) -> str:
        """Render the template with the given context.

        Uses chevron for full Mustache spec support including:
        - Variable interpolation: {{variable}}
        - Sections: {{#section}}...{{/section}}
        - Inverted sections: {{^section}}...{{/section}}
        - Iteration: {{#items}}{{.}}{{/items}}
        - Partials: {{> partial_name}}
        - Comments: {{! comment }}

        Args:
            **context: Template context variables. These are passed directly
                to the Mustache renderer. Complex objects should be converted
                to dicts before passing.

        Returns:
            The rendered prompt string.

        Example:
            >>> prompt = renderer.render(
            ...     question="What is the impact?",
            ...     responses=[
            ...         {"id": "r1", "claims": ["claim1", "claim2"]},
            ...     ],
            ... )
        """
        template = self._get_template()

        # Render with chevron
        if self._partials_dir and self._partials_dir.exists():
            return chevron.render(
                template,
                context,
                partials_path=str(self._partials_dir),
            )

        return chevron.render(template, context)

    def get_template_variables(self) -> set[str]:
        """Extract variable names referenced in the template.

        Parses the template to find all {{variable}} references.
        This is useful for validation and documentation.

        Returns:
            Set of variable names used in the template.

        Note:
            This is a simple regex-based extraction and may not capture
            all variables in complex templates (e.g., nested sections).
        """
        template = self._get_template()

        # Match {{variable}} but not {{#section}}, {{/section}}, {{>partial}}, {{!comment}}
        pattern = r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_.]*)\s*\}\}"
        matches = re.findall(pattern, template)

        # Also match section variables {{#variable}} and {{^variable}}
        section_pattern = r"\{\{[#^]\s*([a-zA-Z_][a-zA-Z0-9_.]*)\s*\}\}"
        section_matches = re.findall(section_pattern, template)

        return set(matches) | set(section_matches)

    def validate_context(
        self,
        context: dict[str, Any],
        required: set[str] | None = None,
    ) -> list[str]:
        """Validate that context provides required variables.

        Args:
            context: The context dictionary to validate.
            required: Optional set of required variable names.
                If not provided, uses variables extracted from template.

        Returns:
            List of warning messages for missing or unused variables.
        """
        warnings: list[str] = []

        if required is None:
            # Extract top-level variables from template
            template_vars = self.get_template_variables()
            # Only consider top-level (no dots)
            required = {v.split(".")[0] for v in template_vars}

        provided = set(context.keys())

        missing = required - provided
        if missing:
            warnings.append(f"Missing context variables: {sorted(missing)}")

        return warnings

    def _get_template(self) -> str:
        """Load and cache template content."""
        if self._template_content is None:
            with open(self._template_path, encoding="utf-8") as f:
                self._template_content = f.read()
        return self._template_content

    def _extract_version(self, path: Path) -> str:
        """Extract version string from template path.

        Looks for path segments matching 'v' followed by digits.

        Args:
            path: The template file path.

        Returns:
            Version string like 'v1', or 'unknown' if not found.
        """
        for part in path.parts:
            if re.match(r"^v\d+", part):
                return part
        return "unknown"

    def __repr__(self) -> str:
        """Return string representation."""
        return f"PromptRenderer({self._template_path!s}, version={self._version!r})"
