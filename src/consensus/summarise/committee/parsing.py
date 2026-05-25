"""Shared JSON extraction for committee LLM output.

Uses json.JSONDecoder.raw_decode() instead of naive brace counting,
which breaks on braces inside JSON string values (e.g., expert quotes
containing '}').
"""

from __future__ import annotations

import json
import re

_DECODER = json.JSONDecoder()


def extract_json(text: str) -> dict:
    """Extract the first JSON object from LLM output, tolerating markdown fences.

    Strategy:
    1. If markdown ```json fences found, extract and json.loads() the content.
    2. Fallback: use JSONDecoder.raw_decode() to find first valid JSON object.
    3. Final fallback: json.loads() on the full text stripped.

    Raises:
        ValueError: If no valid JSON object found.
    """
    # 1. Try markdown-fenced ```json blocks
    m = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if m:
        fenced = m.group(1).strip()
        try:
            result = json.loads(fenced)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    # 2. Fallback: raw_decode from first '{' occurrence
    brace_pos = text.find("{")
    if brace_pos != -1:
        try:
            obj, _ = _DECODER.raw_decode(text, brace_pos)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # 3. Final fallback: try full text
    try:
        result = json.loads(text.strip())
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    raise ValueError("No JSON object found in LLM output")
