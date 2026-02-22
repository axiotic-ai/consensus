"""Dimensionally-confined quote resolution.

Resolves citation keys in a Synthesis to verbatim quotes from expert responses
using a dedicated LLM call that is confined to copy-only operations (MAS §12).
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from typing import Sequence

from consensus.domain.models import (
    Claim,
    ExpertResponse,
    SourceReference,
    Synthesis,
)
from consensus.llm.client import LLMClient
from consensus.summarise.prompts import PromptRenderer

logger = logging.getLogger(__name__)

NO_EXACT_QUOTE = "NO_EXACT_QUOTE"


def _get_response_text(response: ExpertResponse) -> str:
    """Extract full text from a response (handles ProseResponse duck-typing)."""
    if hasattr(response, "response"):  # ProseResponse
        return response.response  # type: ignore[attr-defined]
    parts = list(response.claims) + list(response.evidence)
    if response.uncertainties:
        parts.extend(response.uncertainties)
    return "\n".join(parts)


def _parse_quotes_xml(xml_text: str) -> dict[str, dict[str, str]]:
    """Parse the <quotes> XML block into {claim_id: {source_id: quote_text}}.

    Tolerant parser — handles LLM formatting variations.
    """
    result: dict[str, dict[str, str]] = {}

    # Extract <quotes> block if present
    quotes_match = re.search(r"<quotes>(.*?)</quotes>", xml_text, re.DOTALL)
    if not quotes_match:
        # Try the whole text
        body = xml_text
    else:
        body = quotes_match.group(1)

    # Parse claim blocks
    for claim_match in re.finditer(
        r'<claim\s+id="([^"]+)">(.*?)</claim>', body, re.DOTALL
    ):
        claim_id = claim_match.group(1)
        claim_body = claim_match.group(2)
        sources: dict[str, str] = {}

        for source_match in re.finditer(
            r'<source\s+id="([^"]+)">\s*<quote>(.*?)</quote>\s*</source>',
            claim_body,
            re.DOTALL,
        ):
            source_id = source_match.group(1)
            quote = source_match.group(2).strip()
            sources[source_id] = quote

        result[claim_id] = sources

    return result


class QuoteResolver:
    """Resolve citation keys in synthesis to verbatim quotes from expert responses.

    Uses a dimensionally-confined prompt (MAS §12) that ONLY copies verbatim
    substrings — no reasoning about content, no modification of claims.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
    ) -> None:
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer

    async def resolve(
        self,
        synthesis: Synthesis,
        responses: Sequence[ExpertResponse],
    ) -> Synthesis:
        """Resolve citation keys in synthesis to verbatim quotes.

        For each claim's sources, sends the claim + full expert response text
        to LLM with a dimensionally confined prompt that ONLY copies verbatim
        substrings.

        Returns new Synthesis with SourceReference.quote fields populated.
        """
        if not synthesis.claims:
            return synthesis

        # 1. Build source_id → full response text map
        response_map: dict[str, str] = {}
        for r in responses:
            rid = getattr(r, "expert_id", getattr(r, "response_id", ""))
            response_map[rid] = _get_response_text(r)

        # 2. Collect all unique source_ids referenced across claims
        referenced_source_ids: set[str] = set()
        for claim in synthesis.claims:
            for ref in claim.sources:
                if ref.source_id not in ("system", "system_resolution"):
                    referenced_source_ids.add(ref.source_id)

        # 3. Build template context
        claims_ctx = []
        for claim in synthesis.claims:
            sources_ctx = [
                {"source_id": ref.source_id}
                for ref in claim.sources
                if ref.source_id not in ("system", "system_resolution")
            ]
            if sources_ctx:
                claims_ctx.append({
                    "claim_id": claim.claim_id,
                    "text": claim.text,
                    "sources": sources_ctx,
                })

        source_texts_ctx = [
            {"source_id": sid, "text": response_map.get(sid, "")}
            for sid in sorted(referenced_source_ids)
            if response_map.get(sid)
        ]

        if not claims_ctx or not source_texts_ctx:
            logger.warning("No resolvable claims/sources; skipping quote resolution")
            return synthesis

        # 4. Single LLM call
        prompt = self._prompt_renderer.render(
            claims=claims_ctx,
            source_texts=source_texts_ctx,
        )

        response = await self._llm_client.a_generate(prompt, sampling=None)
        resolved = _parse_quotes_xml(response.content)

        # 5. Reconstruct synthesis with resolved quotes
        new_claims: list[Claim] = []
        for claim in synthesis.claims:
            claim_quotes = resolved.get(claim.claim_id, {})
            new_sources: list[SourceReference] = []
            for ref in claim.sources:
                quote = claim_quotes.get(ref.source_id)
                if quote:
                    new_sources.append(replace(ref, quote=quote))
                else:
                    # Keep existing quote if not resolved (system sources, etc.)
                    new_sources.append(ref)

            new_claims.append(Claim(
                claim_id=claim.claim_id,
                text=claim.text,
                sources=tuple(new_sources),
                agreement_level=claim.agreement_level,
                counterarguments=claim.counterarguments,
            ))

        return Synthesis(
            schema_version=synthesis.schema_version,
            study_id=synthesis.study_id,
            round_id=synthesis.round_id,
            question_id=synthesis.question_id,
            generated_at=synthesis.generated_at,
            model=synthesis.model,
            prompt_version=synthesis.prompt_version,
            code_version=synthesis.code_version,
            claims=tuple(new_claims),
            areas_of_agreement=synthesis.areas_of_agreement,
            areas_of_disagreement=synthesis.areas_of_disagreement,
            uncertainties=synthesis.uncertainties,
            narrative=synthesis.narrative,
            narrative_statements=synthesis.narrative_statements if hasattr(synthesis, 'narrative_statements') else (),
        )
