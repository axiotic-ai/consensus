"""Centralized logging configuration."""

from __future__ import annotations

import logging
import os
import sys

# Default format with timestamp, level, logger name, and message
DEFAULT_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"
)
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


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

