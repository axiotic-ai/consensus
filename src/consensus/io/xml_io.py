"""XML I/O utilities for LLM interaction."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any, Optional


def extract_xml_block(text: str) -> str:
    """Extract XML content from a text string.

    Handles:
    - Markdown code blocks (```xml ... ```)
    - Raw XML embedded in text
    - Trims whitespace

    Args:
        text: Input text from LLM.

    Returns:
        Cleaned XML string.

    Raises:
        ValueError: If no XML content is found.
    """
    # Try finding markdown code block first
    code_block_pattern = r"```xml\s*(.*?)\s*```"
    match = re.search(code_block_pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Fallback: look for generic code block
    code_block_pattern_generic = r"```\s*(.*?)\s*```"
    match = re.search(code_block_pattern_generic, text, re.DOTALL)
    if match:
        content = match.group(1).strip()
        if content.startswith("<") and content.endswith(">"):
            return content

    # Fallback: look for XML content directly using generic start/end tag matching
    # This regex looks for <tag> ... </tag> where tag is a word
    xml_pattern = r"<([a-zA-Z0-9_]+)[^>]*>.*?</\1>"
    match = re.search(xml_pattern, text, re.DOTALL)
    if match:
        return match.group(0).strip()
    
    # Last resort: look for first < and last >
    start = text.find("<")
    end = text.rfind(">")

    if start != -1 and end != -1:
        # If the tags are reversed (e.g. >...<), or just one tag, this check might fail logic,
        # but end > start is the main constraint.
        if end > start:
             candidate = text[start : end + 1]
             # Basic check if it looks like XML
             if candidate.strip().startswith("<") and candidate.strip().endswith(">"):
                 return candidate

    raise ValueError("No valid XML block found in text")


def parse_xml(text: str) -> ET.Element:
    """Parse XML string into ElementTree.

    Args:
        text: XML string.

    Returns:
        Root Element.

    Raises:
        ET.ParseError: If XML is invalid.
    """
    return ET.fromstring(text)
