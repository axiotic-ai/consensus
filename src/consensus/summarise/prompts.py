"""Prompt rendering using Mustache templates."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from consensus.domain.models import ExpertResponse


class PromptRenderer:
    """Renders prompts from versioned Mustache templates.

    Templates are loaded from the prompts/ directory with explicit
    version paths (e.g., prompts/summarise/v1/main.mustache).
    """

    def __init__(self, template_dir: Path, version: str) -> None:
        """Initialize the renderer.

        Args:
            template_dir: Base directory for templates (e.g., prompts/summarise).
            version: Version string (e.g., "v1").
        """
        self._template_dir = template_dir
        self._version = version
        self._version_dir = template_dir / version

    @property
    def version(self) -> str:
        """Return the prompt version string."""
        return self._version

    def render(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
    ) -> str:
        """Render the synthesis prompt.

        Args:
            question: The question being synthesised.
            responses: Expert responses to include.

        Returns:
            The rendered prompt string.
        """
        # Load template
        template_path = self._version_dir / "main.mustache"
        template = self._load_template(template_path)

        # Build context for rendering
        context = {
            "question": question,
            "responses": [self._format_response(r) for r in responses],
            "response_count": len(responses),
        }

        # Render using simple substitution
        # TODO: Use proper mustache library (chevron) for full features
        return self._simple_render(template, context)

    def _load_template(self, path: Path) -> str:
        """Load a template file."""
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def _format_response(self, response: ExpertResponse) -> dict[str, str | list[str]]:
        """Format a response for template context."""
        return {
            "id": response.response_id,
            "claims": list(response.claims),
            "evidence": list(response.evidence),
            "uncertainties": list(response.uncertainties),
        }

    def _simple_render(self, template: str, context: dict) -> str:
        """Simple mustache-like rendering for basic variable substitution.

        This is a minimal implementation. For production use with partials,
        sections, and iteration, install the 'chevron' package.
        """
        result = template

        # Simple variable substitution: {{variable}}
        for key, value in context.items():
            if isinstance(value, str):
                result = result.replace(f"{{{{{key}}}}}", value)
            elif isinstance(value, int):
                result = result.replace(f"{{{{{key}}}}}", str(value))

        return result


