"""Deterministic verbatim quote verification.

Compares extracted quotes against original source text using
normalised substring matching and Levenshtein edit distance.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VerificationResult:
    """Result of verifying a quote against source text.

    Attributes:
        status: verified (exact or ≤15% edits), paraphrased (≤40% edits), or failed.
        match_score: 0.0 for exact match, edit_distance/len(quote) otherwise.
        matched_text: The closest matching source substring for paraphrased/verified near-matches.
    """

    status: Literal["verified", "paraphrased", "failed", "absent"]
    match_score: float
    matched_text: str | None = None


def _normalise(text: str) -> str:
    """Normalise text: NFC unicode, strip markdown, collapse whitespace, strip, lowercase."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\*{1,2}", "", text)  # strip ** and * markdown markers
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def _levenshtein(s: str, t: str) -> int:
    """Compute Levenshtein edit distance between two strings.

    Uses O(min(m,n)) space via two-row approach.
    """
    if len(s) < len(t):
        return _levenshtein(t, s)
    if not t:
        return len(s)

    prev = list(range(len(t) + 1))
    curr = [0] * (len(t) + 1)

    for i, sc in enumerate(s):
        curr[0] = i + 1
        for j, tc in enumerate(t):
            cost = 0 if sc == tc else 1
            curr[j + 1] = min(
                curr[j] + 1,       # insert
                prev[j + 1] + 1,   # delete
                prev[j] + cost,     # substitute
            )
        prev, curr = curr, prev

    return prev[len(t)]


def verify_quote(quote: str, source_text: str) -> VerificationResult:
    """Verify a quote against source text.

    Algorithm:
    1. Normalise both inputs (NFC, collapse whitespace, strip, lowercase).
    2. If normalised quote is a substring of normalised source → verified.
    3. Otherwise, sliding window search with Levenshtein distance.
    4. If best ratio ≤ 0.15 → verified with matched substring.
    5. If ratio ≤ 0.40 → paraphrased.
    6. If ratio > 0.40 → failed.

    Args:
        quote: The quote to verify.
        source_text: The original source text to verify against.

    Returns:
        VerificationResult with status, score, and optional matched text.
    """
    # Handle absent quotes (NO_EXACT_QUOTE sentinel)
    if quote.strip() == "NO_EXACT_QUOTE":
        return VerificationResult(status="absent", match_score=-1.0)

    if not quote or not quote.strip():
        return VerificationResult(status="failed", match_score=1.0)
    if not source_text or not source_text.strip():
        return VerificationResult(status="failed", match_score=1.0)

    norm_quote = _normalise(quote)
    norm_source = _normalise(source_text)

    if not norm_quote:
        return VerificationResult(status="failed", match_score=1.0)
    if not norm_source:
        return VerificationResult(status="failed", match_score=1.0)

    # Step 2: Exact substring match
    if norm_quote in norm_source:
        return VerificationResult(status="verified", match_score=0.0)

    # Step 3-5: Near-match via sampled sliding window with Levenshtein
    q_len = len(norm_quote)

    # Performance guard: Levenshtein sliding window is O(n*m*q).
    # Only attempt for short quotes against short sources.
    if q_len > 1000 or len(norm_source) > 100000 or q_len * len(norm_source) > 20000000:
        logger.info(
            "Near-match skipped (performance cap): quote_len=%d, source_len=%d",
            q_len, len(norm_source),
        )
        return VerificationResult(status="failed", match_score=1.0)

    # Use only the quote-length window (not a range) and sample positions
    best_dist = float("inf")
    best_substr = ""
    threshold = max(1, int(q_len * 0.10))
    step = max(1, q_len // 8)  # sample every eighth-quote-length

    for start in range(0, max(1, len(norm_source) - q_len + 1), step):
        window = norm_source[start : start + q_len]
        dist = _levenshtein(norm_quote, window)
        if dist < best_dist:
            best_dist = dist
            best_substr = window
        if dist <= threshold:
            break

    ratio = best_dist / q_len if q_len > 0 else 1.0

    if ratio <= 0.15:
        return VerificationResult(
            status="verified",
            match_score=ratio,
            matched_text=best_substr,
        )

    if ratio <= 0.40:
        return VerificationResult(
            status="paraphrased",
            match_score=ratio,
            matched_text=best_substr,
        )

    return VerificationResult(status="failed", match_score=min(ratio, 1.0))
