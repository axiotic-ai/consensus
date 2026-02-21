"""Centralized logging configuration."""

from __future__ import annotations

import contextvars
import logging
import os
import sys
from typing import Any

# Default format with timestamp, level, logger name, and message
DEFAULT_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"
)
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Context variables for tracking trajectory and phase
_trajectory_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "trajectory", default=None
)
_phase_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "phase", default=None
)
_step_ctx: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "step", default=None
)
_stage_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "stage", default=None
)


def set_llm_context(
    trajectory: str | None = None,
    phase: str | None = None,
    step: int | None = None,
    stage: str | None = None,
) -> None:
    """Set context for LLM logging.

    Args:
        trajectory: Trajectory identifier (e.g., "traj_01").
        phase: Current phase (e.g., "extraction", "gap_identify", "gap_resolve").
        step: Current denoising step number.
    """
    if trajectory is not None:
        _trajectory_ctx.set(trajectory)
    if phase is not None:
        _phase_ctx.set(phase)
    if step is not None:
        _step_ctx.set(step)
    if stage is not None:
        _stage_ctx.set(stage)


def clear_llm_context() -> None:
    """Clear all LLM logging context."""
    _trajectory_ctx.set(None)
    _phase_ctx.set(None)
    _step_ctx.set(None)
    _stage_ctx.set(None)


def get_llm_context() -> dict[str, Any]:
    """Get current LLM logging context.

    Returns:
        Dictionary with trajectory, phase, and step (if set).
    """
    ctx: dict[str, Any] = {}
    traj = _trajectory_ctx.get()
    phase = _phase_ctx.get()
    step = _step_ctx.get()

    if traj:
        ctx["trajectory"] = traj
    if phase:
        ctx["phase"] = phase
    if step is not None:
        ctx["step"] = step
    stage = _stage_ctx.get()
    if stage:
        ctx["stage"] = stage

    return ctx


def format_llm_context() -> str:
    """Format current context as a log prefix.

    Returns:
        String like "[traj_01|gap_resolve|step=2]" or "" if no context set.
    """
    ctx = get_llm_context()
    if not ctx:
        return ""

    parts = []
    if "trajectory" in ctx:
        parts.append(ctx["trajectory"])
    if "phase" in ctx:
        parts.append(ctx["phase"])
    if "step" in ctx:
        parts.append(f"step={ctx['step']}")

    return f"[{' | '.join(parts)}]" if parts else ""


def truncate_response(text: str, max_lines: int = 20) -> str:
    """Truncate response text to first N lines.

    Args:
        text: The full response text.
        max_lines: Maximum number of lines to include.

    Returns:
        Truncated text with indicator if truncated.
    """
    lines = text.split("\n")
    if len(lines) <= max_lines:
        return text

    truncated = "\n".join(lines[:max_lines])
    remaining = len(lines) - max_lines
    return f"{truncated}\n... ({remaining} more lines)"


def configure_logging(
    level: str | int | None = None,
    log_format: str = DEFAULT_LOG_FORMAT,
    date_format: str = DEFAULT_DATE_FORMAT,
) -> None:
    """Configure the root logger.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
               If None, reads from LOG_LEVEL env var or defaults to INFO.
        log_format: Format string for log messages.
        date_format: Format string for timestamps.
    """
    if level is None:
        level = os.environ.get("LOG_LEVEL", "INFO").upper()

    # Convert string level to int if necessary
    if isinstance(level, str):
        try:
            numeric_level = getattr(logging, level)
        except AttributeError:
            numeric_level = logging.INFO
            print(
                f"Invalid log level '{level}', defaulting to INFO",
                file=sys.stderr,
            )
    else:
        numeric_level = level

    # Configure root logger
    logging.basicConfig(
        level=numeric_level,
        format=log_format,
        datefmt=date_format,
        stream=sys.stdout,
        force=True,  # Overwrite existing configuration
    )

    # Set library loggers to at least WARNING to reduce noise unless DEBUG is set
    # unless we are in DEBUG mode, where we might want to see them
    if numeric_level > logging.DEBUG:
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)

