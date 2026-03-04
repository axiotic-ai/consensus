"""Extract external references (URLs, DOIs, bracketed citations) from quote text."""

from __future__ import annotations

import re

# URL pattern — broad but practical
_URL_RE = re.compile(r'https?://[^\s\)\]}>,"\']+')

# DOI pattern — must not be already captured as part of a URL
_DOI_RE = re.compile(r'\b(10\.\d{4,}/[^\s\)\]}>,"\']+)')

# Bracketed references: [Author, Year] or [Author et al., Year]
_BRACKET_REF_RE = re.compile(r'\[([A-Z][a-zA-Z]+(?:\s+et\s+al\.?)?,\s*\d{4}[a-z]?)\]')

# Parenthetical references: (Author, Year) or (Author et al., Year)
_PAREN_REF_RE = re.compile(r'\(([A-Z][a-zA-Z]+(?:\s+et\s+al\.?)?,\s*\d{4}[a-z]?)\)')


def extract_external_references(text: str) -> tuple[str, ...]:
    """Extract URLs, DOIs, and bracketed/parenthetical citations from text.

    Returns a deduplicated tuple preserving first-occurrence order.
    """
    if not text:
        return ()

    refs: list[str] = []
    seen: set[str] = set()

    def _add(ref: str) -> None:
        if ref not in seen:
            seen.add(ref)
            refs.append(ref)

    # URLs first — strip trailing punctuation that is likely sentence-level
    for m in _URL_RE.finditer(text):
        url = m.group(0).rstrip(".,;:")
        _add(url)

    # DOIs — skip if already captured inside a URL
    for m in _DOI_RE.finditer(text):
        doi = m.group(1)
        if not any(doi in u for u in refs):
            _add(doi)

    # Bracketed refs
    for m in _BRACKET_REF_RE.finditer(text):
        _add(f"[{m.group(1)}]")

    # Parenthetical refs
    for m in _PAREN_REF_RE.finditer(text):
        _add(f"({m.group(1)})")

    return tuple(refs)
