"""Extract external references (URLs, DOIs, bracketed citations) from quote text."""

from __future__ import annotations

import re

# URL pattern — broad but practical
_URL_RE = re.compile(r'https?://[^\s\]}>,"\']*(?:\([^\s\)]*\)[^\s\]}>,"\']*)*')

# DOI pattern — must not be already captured as part of a URL
_DOI_RE = re.compile(r'\b(10\.\d{4,}/[^\s\)\]}>,"\']+)')

# Bracketed references: [Author, Year] or [Author et al., Year]
_BRACKET_REF_RE = re.compile(r'\[([A-Z][a-zA-Z]+(?:\s+et\s+al\.?)?,\s*\d{4}[a-z]?)\]')

# Parenthetical references: (Author, Year) or (Author et al., Year)
_PAREN_REF_RE = re.compile(r'\(([A-Z][a-zA-Z]+(?:\s+et\s+al\.?)?,\s*\d{4}[a-z]?)\)')

# Bare citations: Author et al. YYYY, Author and Author YYYY, Author YYYY
# Uses a lookbehind to reject lowercase-word-then-year (e.g. "the 2020 report")
# Common capitalised words that are NOT author surnames
_NON_SURNAME = (
    'Section|Chapter|Table|Figure|Part|Page|Volume|Article|Appendix|'
    'January|February|March|April|May|June|July|August|September|October|November|December'
)
_BARE_REF_RE = re.compile(
    r'(?<!\w)'                               # word boundary before surname
    r'(?!\[|\()'                             # not inside bracket/paren
    r'((?!(?:' + _NON_SURNAME + r')\b)'      # not a common non-surname word
    r'[A-Z][a-zA-Z]{1,}'                     # capitalised surname (2+ chars)
    r'(?:\s+et\s+al\.?|\s+and\s+[A-Z][a-zA-Z]+)?'  # optional "et al." or "and Surname"
    r'\s+'                                    # space before year (no comma — that's bracketed style)
    r'(?:19|20)\d{2})'                        # year 1900-2099
    r'(?!\d)'                                 # not followed by another digit
)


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

    # Bare citations (Author et al. YYYY, Author YYYY)
    # Skip matches inside [...] or (...)
    for m in _BARE_REF_RE.finditer(text):
        start = m.start()
        # Check if inside brackets or parens by scanning backwards
        prefix = text[:start]
        if prefix.count('[') > prefix.count(']') or prefix.count('(') > prefix.count(')'):
            continue
        _add(m.group(1))

    # Bracketed refs
    for m in _BRACKET_REF_RE.finditer(text):
        _add(f"[{m.group(1)}]")

    # Parenthetical refs
    for m in _PAREN_REF_RE.finditer(text):
        _add(f"({m.group(1)})")

    return tuple(refs)
