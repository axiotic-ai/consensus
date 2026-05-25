"""XML I/O utilities for LLM interaction."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass


@dataclass
class PartialResolutionResult:
    """Result from attempting to parse a potentially truncated resolution XML.

    Attributes:
        edges: List of (from_id, to_id, edge_type, reasoning) tuples.
        merges: List of (canonical_id, merge_ids, reasoning) tuples.
        was_truncated: True if the XML appeared to be truncated.
        error: Error message if parsing failed entirely.
    """

    edges: list[tuple[str, str, str, str]]
    merges: list[tuple[str, list[str], str]]
    was_truncated: bool = False
    error: str | None = None


def parse_partial_resolution_xml(text: str) -> PartialResolutionResult:
    """Parse resolution XML, recovering partial results from truncated output.

    This function attempts to extract as many complete <edge> and <merge>
    elements as possible, even if the overall XML is malformed due to
    truncation.

    Args:
        text: Raw text containing XML (possibly truncated).

    Returns:
        PartialResolutionResult with whatever could be recovered.
    """
    edges: list[tuple[str, str, str, str]] = []
    merges: list[tuple[str, list[str], str]] = []
    was_truncated = False

    # Try to extract the XML block first
    try:
        xml_content = extract_xml_block(text)
    except ValueError:
        # No XML found at all
        return PartialResolutionResult(
            edges=[],
            merges=[],
            was_truncated=True,
            error="No XML block found",
        )

    # Check for truncation indicators
    if not xml_content.rstrip().endswith(">"):
        was_truncated = True
    if "</resolution>" not in xml_content:
        was_truncated = True

    # Try standard parsing first
    try:
        root = ET.fromstring(xml_content)
        # Successfully parsed - extract normally
        edges_elem = root.find("edges")
        if edges_elem is not None:
            for edge_elem in edges_elem.findall("edge"):
                from_id = edge_elem.get("from", "").strip()
                to_id = edge_elem.get("to", "").strip()
                edge_type = edge_elem.get("type", "supports")
                reasoning = ""
                reason_elem = edge_elem.find("reasoning")
                if reason_elem is not None and reason_elem.text:
                    reasoning = reason_elem.text.strip()
                if from_id and to_id:
                    edges.append((from_id, to_id, edge_type, reasoning))

        merges_elem = root.find("merges")
        if merges_elem is not None:
            for merge_elem in merges_elem.findall("merge"):
                canonical_id = ""
                cid_elem = merge_elem.find("canonical_id")
                if cid_elem is not None and cid_elem.text:
                    canonical_id = cid_elem.text.strip()

                merge_ids: list[str] = []
                mids_elem = merge_elem.find("merge_ids")
                if mids_elem is not None:
                    for id_elem in mids_elem.findall("id"):
                        if id_elem.text:
                            merge_ids.append(id_elem.text.strip())

                reasoning = ""
                reason_elem = merge_elem.find("reasoning")
                if reason_elem is not None and reason_elem.text:
                    reasoning = reason_elem.text.strip()

                if canonical_id:
                    merges.append((canonical_id, merge_ids, reasoning))

        return PartialResolutionResult(
            edges=edges, merges=merges, was_truncated=was_truncated
        )
    except ET.ParseError:
        was_truncated = True
        # Fall through to regex-based recovery

    # Regex-based recovery for truncated XML
    # Extract complete edge elements
    edge_pattern = r'<edge\s+from="([^"]+)"\s+to="([^"]+)"\s+type="([^"]+)"[^>]*>.*?</edge>'
    for match in re.finditer(edge_pattern, xml_content, re.DOTALL):
        from_id, to_id, edge_type = match.group(1), match.group(2), match.group(3)
        # Try to extract reasoning
        reasoning = ""
        reasoning_match = re.search(
            r"<reasoning>(.*?)</reasoning>", match.group(0), re.DOTALL
        )
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()
        edges.append((from_id, to_id, edge_type, reasoning))

    # Also try alternate attribute ordering
    edge_pattern_alt = r'<edge\s+type="([^"]+)"\s+from="([^"]+)"\s+to="([^"]+)"[^>]*>.*?</edge>'
    for match in re.finditer(edge_pattern_alt, xml_content, re.DOTALL):
        edge_type, from_id, to_id = match.group(1), match.group(2), match.group(3)
        reasoning = ""
        reasoning_match = re.search(
            r"<reasoning>(.*?)</reasoning>", match.group(0), re.DOTALL
        )
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()
        # Avoid duplicates
        if (from_id, to_id, edge_type, reasoning) not in edges:
            edges.append((from_id, to_id, edge_type, reasoning))

    # Extract complete merge elements
    merge_pattern = r"<merge>.*?<canonical_id>([^<]+)</canonical_id>.*?<merge_ids>(.*?)</merge_ids>.*?</merge>"
    for match in re.finditer(merge_pattern, xml_content, re.DOTALL):
        canonical_id = match.group(1).strip()
        merge_ids_block = match.group(2)
        merge_ids = re.findall(r"<id>([^<]+)</id>", merge_ids_block)
        reasoning = ""
        reasoning_match = re.search(
            r"<reasoning>(.*?)</reasoning>", match.group(0), re.DOTALL
        )
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()
        if canonical_id:
            merges.append((canonical_id, merge_ids, reasoning))

    return PartialResolutionResult(
        edges=edges, merges=merges, was_truncated=was_truncated
    )


def extract_xml_block(text: str, *, target_tag: str | None = None) -> str:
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
    # If a specific tag is requested, extract it directly
    if target_tag:
        pattern = rf"<{target_tag}[^>]*>.*?</{target_tag}>"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(0).strip()
        # Fallback: try generic extraction (handles markdown fences, fuzzy matching)
        # then check if the result contains the target tag
        logger = logging.getLogger(__name__)
        try:
            generic_result = extract_xml_block(text)
            # Check if generic result contains the target tag
            tag_match = re.search(pattern, generic_result, re.DOTALL)
            if tag_match:
                logger.warning(
                    "extract_xml_block: target_tag='%s' direct match failed, "
                    "recovered via generic extraction fallback",
                    target_tag,
                )
                return tag_match.group(0).strip()
            # Generic found XML but not the target tag
            logger.warning(
                "extract_xml_block: target_tag='%s' not found even after "
                "generic fallback (found XML with different root)",
                target_tag,
            )
        except ValueError:
            pass  # Generic extraction also failed
        raise ValueError(f"No <{target_tag}> block found in text")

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


def parse_gap_elements(xml_content: str) -> list[tuple[str, str]]:
    """Parse <gap> elements from XML into (description, query) pairs.

    Handles two formats:
    - Structured: <gap><description>...</description><query>...</query></gap>
    - Flat text:  <gap>description text</gap> (query defaults to description)

    Args:
        xml_content: XML string containing <gap> elements.

    Returns:
        List of (description, query) tuples. Empty pairs are excluded.
    """
    root = ET.fromstring(xml_content)
    results: list[tuple[str, str]] = []

    for gap_elem in root.findall("gap"):
        desc_elem = gap_elem.find("description")
        query_elem = gap_elem.find("query")

        if desc_elem is not None and desc_elem.text:
            description = desc_elem.text.strip()
            query = query_elem.text.strip() if query_elem is not None and query_elem.text else description
        elif gap_elem.text:
            description = gap_elem.text.strip()
            query = description
        else:
            continue

        if description and query:
            results.append((description, query))

    return results
