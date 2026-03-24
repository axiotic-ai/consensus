"""Synthesis-specific TTD task implementations.

Implements DraftGenerator, Denoiser, and Merger for Synthesis
artefacts. Used to generate and refine the synthesis from an
argumentation graph.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from statistics import mean, median
from typing import Any, Sequence
import copy
from dataclasses import replace
import logging
import uuid

from consensus.config import SamplingConfig
from consensus.diffusion.protocols import RetrievalResult, IdentifiedGap
from consensus.diffusion.state import DiffusionState
from consensus.domain.models import (
    ArgumentationGraph,
    Claim,
    ExpertResponse,
    SourceReference,
    Synthesis,
    SCHEMA_VERSION,
)
from consensus.io.xml_io import extract_xml_block, parse_xml, parse_gap_elements
from consensus.llm.client import LLMClient
from consensus.logging_utils import set_llm_context, format_llm_context
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import format_expert_responses, format_graph_for_template, format_synthesis_for_template


class SynthesisDraftGenerator:
    """Generates initial Synthesis drafts from argumentation graph.

    Uses an LLM to synthesise claims, identify agreement/disagreement
    areas, and surface uncertainties from the graph structure.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
        code_version: str,
        graph: ArgumentationGraph | None = None,
        use_graph_draft: bool = True,
    ) -> None:
        """Initialize the generator.

        Args:
            llm_client: Client for LLM calls.
            prompt_renderer: Renderer for prompt templates.
            code_version: Git commit hash for provenance.
            graph: Optional argumentation graph for graph-based drafting.
            use_graph_draft: Whether to use graph-based template when graph is available.
        """
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer
        self._code_version = code_version
        self._graph = graph
        self._use_graph_draft = use_graph_draft

    async def generate(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        n_drafts: int,
        sampling_configs: Sequence[SamplingConfig] | None = None,
    ) -> list[Synthesis]:
        """Generate N initial synthesis drafts (parallelized).

        Each draft represents a different synthesis attempt, varying
        in how claims are clustered and presented.

        Args:
            question: The question being addressed.
            responses: Expert responses (for context).
            n_drafts: Number of drafts to generate.
            sampling_configs: Optional sampling configs for each draft.
                If provided, must have length n_drafts.

        Returns:
            List of initial Synthesis drafts.
        """
        import asyncio
        import logging
        logger = logging.getLogger(__name__)

        async def generate_single_draft(i: int) -> Synthesis:
            sampling = sampling_configs[i] if sampling_configs else None
            # Set context for this draft
            set_llm_context(trajectory=f"draft_{i+1}", phase="synthesis")
            logger.info(
                "Generating synthesis draft %d/%d%s",
                i + 1, n_drafts,
                f" (temp={sampling.temperature:.2f})" if sampling else ""
            )
            
            # Generate synthesis via LLM
            if self._graph is not None and self._use_graph_draft:
                # Graph-based drafting: use compressed graph representation
                graph_template_path = self._prompt_renderer.template_path.parent / "draft_graph.mustache"
                graph_renderer = PromptRenderer(graph_template_path)
                graph_data = format_graph_for_template(self._graph)
                
                # Identify nodes with unverified evidence for quality gating
                unverified_nodes = []
                for node in self._graph.nodes:
                    for ev in node.evidence:
                        if ev.verification_status in ("failed", "unverified"):
                            unverified_nodes.append({
                                "node_id": node.node_id,
                                "text": node.text[:100],
                            })
                            break
                
                prompt = graph_renderer.render(
                    question=question,
                    expert_count=len(responses),
                    graph=graph_data,
                    has_unverified_nodes=bool(unverified_nodes),
                    unverified_nodes=unverified_nodes,
                    target_length="500-800",
                )
                logger.info(
                    "Using graph-based draft template (%d nodes, %d edges)",
                    len(self._graph.nodes),
                    len(self._graph.edges),
                )
            else:
                prompt = self._prompt_renderer.render(
                    question=question,
                    responses=format_expert_responses(list(responses)),
                    response_count=len(responses),
                )
            llm_response = await self._llm_client.a_generate(prompt, sampling=sampling)
            if not llm_response.content or not llm_response.content.strip():
                raise RuntimeError(
                    f"LLM returned empty response for synthesis draft {i+1}/{n_drafts}"
                )

            # Parse LLM output into synthesis structure
            return self._parse_synthesis(
                llm_output=llm_response.content,
                responses=responses,
                model=llm_response.model,
                draft_index=i,
            )

        # Create tasks with isolated context for each draft
        tasks = [
            asyncio.create_task(generate_single_draft(i), name=f"synth_draft_{i}")
            for i in range(n_drafts)
        ]
        return await asyncio.gather(*tasks)

    def _parse_synthesis(
        self,
        llm_output: str,
        responses: Sequence[ExpertResponse],
        model: str,
        draft_index: int,
    ) -> Synthesis:
        """Parse LLM synthesis output into Synthesis.

        Uses XML parsing to extract structured content.
        """
        try:
            xml_content = extract_xml_block(llm_output, target_tag="synthesis")
            root = parse_xml(xml_content)
        except Exception as e:
            ctx = format_llm_context()
            logger = logging.getLogger(__name__)
            logger.warning(
                "%s HEURISTIC FALLBACK: synthesis XML parse failed (%s), returning empty synthesis",
                ctx,
                e,
            )
            logger.debug("Raw synthesis output (truncated): %s", llm_output[:500])
            return Synthesis(
                schema_version=SCHEMA_VERSION,
                study_id="",
                round_id="",
                question_id="",
                generated_at=datetime.now(timezone.utc),
                model=model,
                prompt_version=self._prompt_renderer.version,
                code_version=self._code_version,
                claims=(),
                areas_of_agreement=(),
                areas_of_disagreement=(),
                uncertainties=(),
                narrative="",
            )

        # Parse Narrative
        narrative = ""
        narr_elem = root.find("narrative")
        if narr_elem is not None and narr_elem.text:
            narrative = narr_elem.text.strip()

        # Parse Claims
        claims: list[Claim] = []
        claims_elem = root.find("claims")
        if claims_elem is not None:
            for i, claim_elem in enumerate(claims_elem.findall("claim")):
                claim_id = claim_elem.get("id") or f"C{i}_{draft_index}"
                
                text_elem = claim_elem.find("text")
                text = text_elem.text.strip() if text_elem is not None and text_elem.text else ""
                
                level_elem = claim_elem.find("agreement_level")
                agreement_level = level_elem.text.strip() if level_elem is not None and level_elem.text else "divided"

                # Normalize agreement level
                if agreement_level not in ("consensus", "majority", "divided", "minority"):
                    agreement_level = "divided"

                sources: list[SourceReference] = []
                sources_elem = claim_elem.find("sources")
                if sources_elem is not None:
                    for src in sources_elem.findall("source"):
                        sid = src.get("id", "").strip()
                        quote_elem = src.find("quote")
                        quote = quote_elem.text.strip() if quote_elem is not None and quote_elem.text else (src.text or "").strip()
                        if sid:
                            sources.append(SourceReference(source_id=sid, quote=quote))

                counterarguments: list[str] = []
                counters_elem = claim_elem.find("counterarguments")
                if counters_elem is not None:
                    for ca in counters_elem.findall("counterargument"):
                        if ca.text and ca.text.strip():
                            counterarguments.append(ca.text.strip())

                claims.append(
                    Claim(
                        claim_id=claim_id,
                        text=text,
                        sources=tuple(sources),
                        agreement_level=agreement_level,  # type: ignore
                        counterarguments=tuple(counterarguments),
                    )
                )

        # Areas of Agreement
        areas_of_agreement: list[str] = []
        ag_elem = root.find("areas_of_agreement")
        if ag_elem is not None:
            for area in ag_elem.findall("area"):
                # Handle both structured (theme+summary) and unstructured output
                theme_elem = area.find("theme")
                summary_elem = area.find("summary")
                
                if theme_elem is not None and summary_elem is not None:
                    theme = theme_elem.text.strip() if theme_elem.text else ""
                    summary = summary_elem.text.strip() if summary_elem.text else ""
                    if theme or summary:
                        areas_of_agreement.append(f"{theme}: {summary}")
                elif area.text and area.text.strip():
                    areas_of_agreement.append(area.text.strip())

        # Areas of Disagreement
        areas_of_disagreement: list[str] = []
        dis_elem = root.find("areas_of_disagreement")
        if dis_elem is not None:
            for area in dis_elem.findall("area"):
                # Handle both structured (theme+summary) and unstructured output
                theme_elem = area.find("theme")
                summary_elem = area.find("summary")
                
                if theme_elem is not None and summary_elem is not None:
                    theme = theme_elem.text.strip() if theme_elem.text else ""
                    summary = summary_elem.text.strip() if summary_elem.text else ""
                    if theme or summary:
                        areas_of_disagreement.append(f"{theme}: {summary}")
                elif area.text and area.text.strip():
                    areas_of_disagreement.append(area.text.strip())

        # Uncertainties
        uncertainties: list[str] = []
        unc_elem = root.find("uncertainties")
        if unc_elem is not None:
            for unc in unc_elem.findall("uncertainty"):
                if unc.text and unc.text.strip():
                    uncertainties.append(unc.text.strip())

        synthesis = Synthesis(
            schema_version=SCHEMA_VERSION,
            study_id="",  # Filled by pipeline
            round_id="",
            question_id="",
            generated_at=datetime.now(timezone.utc),
            model=model,
            prompt_version=self._prompt_renderer.version,
            code_version=self._code_version,
            claims=tuple(claims),
            areas_of_agreement=tuple(areas_of_agreement),
            areas_of_disagreement=tuple(areas_of_disagreement),
            uncertainties=tuple(uncertainties),
            narrative=narrative,
        )

        _logger = logging.getLogger(__name__)
        _logger.info(
            "Synthesis draft: %d claims, %d agreements, %d disagreements, %d uncertainties",
            len(claims),
            len(areas_of_agreement),
            len(areas_of_disagreement),
            len(uncertainties),
        )

        return synthesis


class SynthesisDenoiser:
    """Refines Synthesis through denoising steps.

    Each step identifies gaps (unsupported claims, missing nuance, etc.)
    and uses retrieved context to improve the synthesis.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
        incremental_resolve: bool = True,
    ) -> None:
        """Initialize the denoiser.

        Args:
            llm_client: Client for LLM calls.
            prompt_renderer: Renderer for denoising prompts.
            incremental_resolve: If True, use patch-based resolution (preserves verification).
        """
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer
        self._incremental_resolve = incremental_resolve

    async def identify(
        self,
        draft: Synthesis,
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> list[IdentifiedGap]:
        """Identify gaps in the current synthesis using LLM analysis.

        Uses gap_identify.mustache template to generate targeted queries
        for missing evidence, counterarguments, or structural issues.

        Args:
            draft: Current synthesis draft.
            fitness_feedback: Optional fitness evaluation feedback.
            sampling: Optional sampling configuration.

        Returns:
            List of identified gaps with retrieval queries.
        """
        from consensus.io.xml_io import extract_xml_block
        import xml.etree.ElementTree as ET
        import logging
        
        logger = logging.getLogger(__name__)
        
        template_path = self._prompt_renderer.template_path.parent / "gap_identify.mustache"
        renderer = PromptRenderer(template_path)
        
        context: dict[str, Any] = {
            "draft": format_synthesis_for_template(draft),
        }
        
        if fitness_feedback:
            context["fitness_feedback"] = fitness_feedback
        
        prompt = renderer.render(**context)
        response = await self._llm_client.a_generate(prompt, sampling=sampling)
        
        # Parse XML response
        try:
            xml_content = extract_xml_block(response.content)
            parsed = parse_gap_elements(xml_content)
            gaps = [IdentifiedGap(description=d, query=q) for d, q in parsed]
            
            if gaps:
                return gaps
            ctx = format_llm_context()
            logger.warning("%s HEURISTIC FALLBACK: gap_identify returned no gaps, using heuristic", ctx)
            return self._heuristic_identify(draft)
            
        except Exception as e:
            ctx = format_llm_context()
            logger.warning("%s HEURISTIC FALLBACK: gap_identify parse failed (%s), using heuristic", ctx, e)
            return self._heuristic_identify(draft)
    
    def _heuristic_identify(self, draft: Synthesis) -> list[IdentifiedGap]:
        """Fallback heuristic gap identification when LLM fails.
        
        Args:
            draft: Current synthesis draft.
            
        Returns:
            List of identified gaps with queries.
        """
        gaps: list[str] = []

        # Check for claims with single source
        for claim in draft.claims:
            if len(claim.sources) == 1:
                gaps.append(
                    f"Find additional evidence for: {claim.text[:50]}..."
                )

            # Check for missing counterarguments on majority claims
            if claim.agreement_level in ("consensus", "majority") and not claim.counterarguments:
                gaps.append(
                    f"Find dissenting views on: {claim.text[:50]}..."
                )

        # Check for balance between agreement and disagreement
        if len(draft.areas_of_agreement) > 2 * len(draft.areas_of_disagreement):
            gaps.append("Check for additional areas of disagreement")

        if not draft.uncertainties:
            gaps.append("Identify uncertainties in the expert responses")

        # Wrap as IdentifiedGap objects (using description as query for now)
        return [IdentifiedGap(description=g, query=g) for g in gaps]

    async def resolve(
        self,
        draft: Synthesis,
        gaps: list[IdentifiedGap],
        retrieved: list[RetrievalResult],
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> Synthesis:
        """Perform one denoising step on the synthesis using LLM synthesis.

        Uses gap_resolve.mustache to intelligently integrate retrieved content
        into the synthesis structure.

        Args:
            draft: Current synthesis draft.
            gaps: Identified gaps from identify step.
            retrieved: Context retrieved for this step.
            fitness_feedback: Optional fitness evaluation feedback.
            sampling: Optional sampling configuration.

        Returns:
            Refined synthesis.
        """
        from consensus.io.xml_io import extract_xml_block
        import xml.etree.ElementTree as ET
        import logging
        
        logger = logging.getLogger(__name__)
        
        # If no retrieved content, return draft unchanged
        if not retrieved:
            return draft
        
        # Try patch-based resolution first if enabled (preserves verification status)
        if self._incremental_resolve:
            try:
                result = await self._resolve_patch(draft, gaps, retrieved, fitness_feedback, sampling)
                return result
            except Exception as e:
                ctx = format_llm_context()
                logger.warning(
                    "%s PATCH FALLBACK: patch resolution failed (%s), falling back to full regeneration",
                    ctx, e,
                )
                logger.debug("Patch error details: %s", str(e)[:2000])

        template_path = self._prompt_renderer.template_path.parent / "gap_resolve.mustache"
        renderer = PromptRenderer(template_path)
        
        # Format retrieved results for template
        retrieved_data = [
            {
                "source_id": r.source_id,
                "source_type": r.source_type,
                "content": r.content
            }
            for r in retrieved
        ]
        
        # Format gaps for template
        gaps_data = [
            {"description": g.description, "query": g.query}
            for g in gaps
        ]
        
        context: dict[str, Any] = {
            "draft": format_synthesis_for_template(draft),
            "gaps": gaps_data,
            "retrieved": retrieved_data,
        }
        
        if fitness_feedback:
            context["fitness_feedback"] = fitness_feedback
        
        prompt = renderer.render(**context)
        response = await self._llm_client.a_generate(prompt, sampling=sampling)
        
        # Parse XML response to get refined synthesis
        try:
            xml_content = extract_xml_block(response.content)
            root = ET.fromstring(xml_content)
            
            # Parse claims
            claims: list[Claim] = []
            claims_elem = root.find("claims")
            if claims_elem is not None:
                for claim_elem in claims_elem.findall("claim"):
                    claim_id = claim_elem.get("id", f"C{len(claims)}")
                    agreement_level = claim_elem.get("agreement_level", "divided")
                    
                    text_elem = claim_elem.find("text")
                    text = text_elem.text.strip() if text_elem is not None and text_elem.text else ""
                    
                    sources = []
                    sources_elem = claim_elem.find("sources")
                    if sources_elem is not None:
                        for source_elem in sources_elem.findall("source"):
                            source_id = source_elem.get("id", "")
                            quote_elem = source_elem.find("quote")
                            quote = quote_elem.text.strip() if quote_elem is not None and quote_elem.text else ""
                            if source_id and quote:
                                sources.append(SourceReference(
                                    source_id=source_id,
                                    quote=quote
                                ))
                    
                    counterarguments = []
                    counterargs_elem = claim_elem.find("counterarguments")
                    if counterargs_elem is not None:
                        for counterarg_elem in counterargs_elem.findall("counterargument"):
                            if counterarg_elem.text:
                                counterarguments.append(counterarg_elem.text.strip())
                    
                    claims.append(Claim(
                        claim_id=claim_id,
                        text=text,
                        sources=tuple(sources),
                        agreement_level=agreement_level,  # type: ignore
                        counterarguments=tuple(counterarguments)
                    ))
            
            # Parse other sections
            areas_of_agreement = []
            agreement_elem = root.find("areas_of_agreement")
            if agreement_elem is not None:
                for item_elem in agreement_elem.findall("item"):
                    if item_elem.text:
                        areas_of_agreement.append(item_elem.text.strip())
            
            areas_of_disagreement = []
            disagreement_elem = root.find("areas_of_disagreement")
            if disagreement_elem is not None:
                for item_elem in disagreement_elem.findall("item"):
                    if item_elem.text:
                        areas_of_disagreement.append(item_elem.text.strip())
            
            uncertainties_list = []
            uncertainties_elem = root.find("uncertainties")
            if uncertainties_elem is not None:
                for item_elem in uncertainties_elem.findall("item"):
                    if item_elem.text:
                        uncertainties_list.append(item_elem.text.strip())
            
            return replace(
                draft,
                generated_at=datetime.now(timezone.utc),
                claims=tuple(claims),
                areas_of_agreement=tuple(areas_of_agreement),
                areas_of_disagreement=tuple(areas_of_disagreement),
                uncertainties=tuple(uncertainties_list),
                narrative="",  # Narrative filled in Stage 3
            )
            
        except Exception as e:
            ctx = format_llm_context()
            logger.warning("%s HEURISTIC FALLBACK: gap_resolve parse failed (%s), using heuristic", ctx, e)
            logger.debug("XML content was: %s", response.content[:500])
            return self._heuristic_resolve(draft, retrieved)
    

    def _apply_patch(
        self,
        draft: Synthesis,
        patch_xml: str,
    ) -> Synthesis:
        """Apply a patch XML to the synthesis, preserving existing verification status.

        Operates on a deep copy — the original draft is not mutated.
        All operations are atomic: if any fails, the entire patch is rejected.

        Args:
            draft: Current synthesis.
            patch_xml: XML string containing patch operations.

        Returns:
            New Synthesis with patch applied.

        Raises:
            ValueError: If patch references non-existent claims or is malformed.
        """
        import xml.etree.ElementTree as ET

        root = ET.fromstring(patch_xml)

        claims = list(copy.deepcopy(draft.claims))
        claim_map = {c.claim_id: i for i, c in enumerate(claims)}

        # --- ADD operations ---
        add_elem = root.find("add")
        if add_elem is not None:
            for claim_elem in add_elem.findall("claim"):
                claim_id = claim_elem.get("id", f"new_C{uuid.uuid4().hex[:6]}")
                text_elem = claim_elem.find("text")
                text = text_elem.text.strip() if text_elem is not None and text_elem.text else ""

                sources: list[SourceReference] = []
                sources_elem = claim_elem.find("sources")
                if sources_elem is not None:
                    for s in sources_elem.findall("source"):
                        source_id = s.get("id", "")
                        quote_elem = s.find("quote")
                        quote_text = quote_elem.text.strip() if quote_elem is not None and quote_elem.text else (s.text or "").strip()
                        if source_id:
                            sources.append(SourceReference(
                                source_id=source_id,
                                quote=quote_text,
                                verification_status="unverified",
                                match_score=-1.0,
                            ))

                evidence: list[SourceReference] = []
                evidence_elem = claim_elem.find("evidence")
                if evidence_elem is not None:
                    for qt in evidence_elem.findall("quote"):
                        source_id = qt.get("source", "")
                        quote_text = (qt.text or "").strip()
                        if source_id and quote_text:
                            evidence.append(SourceReference(
                                source_id=source_id,
                                quote=quote_text,
                                verification_status="unverified",
                                match_score=-1.0,
                            ))

                counterarguments: list[str] = []
                ca_elem = claim_elem.find("counterarguments")
                if ca_elem is not None:
                    for ca in ca_elem.findall("counterargument"):
                        if ca.text and ca.text.strip():
                            counterarguments.append(ca.text.strip())

                all_sources = sources + evidence
                new_claim = Claim(
                    claim_id=claim_id,
                    text=text,
                    sources=tuple(all_sources),
                    agreement_level="divided",  # Default for new claims
                    counterarguments=tuple(counterarguments),
                )
                claims.append(new_claim)
                claim_map[claim_id] = len(claims) - 1

        # --- MODIFY operations ---
        modify_elem = root.find("modify")
        if modify_elem is not None:
            for claim_elem in modify_elem.findall("claim"):
                claim_id = claim_elem.get("id", "")
                if claim_id not in claim_map:
                    raise ValueError(f"Modify references non-existent claim: {claim_id}")

                idx = claim_map[claim_id]
                claim = claims[idx]
                new_sources = list(claim.sources)
                new_text = claim.text
                new_counterarguments = list(claim.counterarguments)

                # Check for recognised sub-operations
                known_tags = {"add_evidence", "update_text", "add_counterargument"}
                child_tags = {child.tag for child in claim_elem}
                if child_tags and not child_tags & known_tags:
                    raise ValueError(f"Modify claim {claim_id} has no recognised sub-operations: {child_tags}")

                # add_evidence
                for ae in claim_elem.findall("add_evidence"):
                    for qt in ae.findall("quote"):
                        source_id = qt.get("source", "")
                        quote_text = (qt.text or "").strip()
                        if source_id and quote_text:
                            new_sources.append(SourceReference(
                                source_id=source_id,
                                quote=quote_text,
                                verification_status="unverified",
                                match_score=-1.0,
                            ))

                # update_text
                ut = claim_elem.find("update_text")
                if ut is not None and ut.text:
                    new_text = ut.text.strip()

                # add_counterargument
                for ac in claim_elem.findall("add_counterargument"):
                    if ac.text and ac.text.strip():
                        new_counterarguments.append(ac.text.strip())

                # Deduplicate sources by (expert_id, normalised_quote)
                _seen: set[tuple[str, str]] = set()
                _deduped: list[SourceReference] = []
                for _s in new_sources:
                    _bid = _s.source_id.split("_c")[0] if "_c" in _s.source_id else _s.source_id
                    _nq = (_s.quote or "").strip().lower()[:200]
                    _dk = (_bid, _nq)
                    if _dk not in _seen:
                        _seen.add(_dk)
                        _deduped.append(_s)

                claims[idx] = replace(
                    claim,
                    text=new_text,
                    sources=tuple(_deduped),
                    counterarguments=tuple(new_counterarguments),
                )

        # --- REMOVE operations ---
        remove_elem = root.find("remove")
        removed_ids: set[str] = set()
        if remove_elem is not None:
            for claim_elem in remove_elem.findall("claim"):
                claim_id = claim_elem.get("id", "")
                if claim_id and claim_id not in claim_map:
                    raise ValueError(f"Remove references non-existent claim: {claim_id}")
                removed_ids.add(claim_id)

        claims = [c for c in claims if c.claim_id not in removed_ids]

        return replace(
            draft,
            generated_at=datetime.now(timezone.utc),
            claims=tuple(claims),
        )

    async def _resolve_patch(
        self,
        draft: Synthesis,
        gaps: list[IdentifiedGap],
        retrieved: list[RetrievalResult],
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> Synthesis:
        """Resolve gaps using patch-based approach (preserves verification status).

        Raises:
            Exception: On any patch failure (caller falls back to full regen).
        """
        from consensus.io.xml_io import extract_xml_block
        from consensus.logging_utils import format_llm_context
        import xml.etree.ElementTree as ET
        import logging

        logger = logging.getLogger(__name__)

        template_path = self._prompt_renderer.template_path.parent / "gap_resolve_patch.mustache"
        renderer = PromptRenderer(template_path)

        retrieved_data = [
            {"source_id": r.source_id, "source_type": r.source_type, "content": r.content}
            for r in retrieved
        ]
        gaps_data = [{"description": g.description, "query": g.query} for g in gaps]

        context: dict[str, Any] = {
            "draft": format_synthesis_for_template(draft),
            "gaps": gaps_data,
            "retrieved": retrieved_data,
        }
        if fitness_feedback:
            context["fitness_feedback"] = fitness_feedback

        prompt = renderer.render(**context)
        response = await self._llm_client.a_generate(prompt, sampling=sampling)

        xml_content = extract_xml_block(response.content)
        root = ET.fromstring(xml_content)

        # If LLM returned full <synthesis> instead of <patch>, fall back
        if root.tag == "synthesis":
            ctx = format_llm_context()
            logger.warning("%s LLM returned <synthesis> instead of <patch>, falling back", ctx)
            raise ValueError("LLM returned full synthesis instead of patch")

        if root.tag != "patch":
            raise ValueError(f"Expected <patch> root element, got <{root.tag}>")

        # Empty patch = no-op
        if len(root) == 0:
            ctx = format_llm_context()
            logger.info("%s Empty patch — no changes needed", ctx)
            return draft

        return self._apply_patch(draft, xml_content)

    def _heuristic_resolve(
        self,
        draft: Synthesis,
        retrieved: list[RetrievalResult],
    ) -> Synthesis:
        """Fallback heuristic gap resolution when LLM fails.
        
        Args:
            draft: Current synthesis draft.
            retrieved: Retrieved content.
            
        Returns:
            Refined synthesis.
        """
        # Enhance claims with additional evidence
        enhanced_claims: list[Claim] = []

        for claim in draft.claims:
            # Look for retrieved content that supports this claim
            additional_sources: list[SourceReference] = []
            additional_counter: list[str] = []

            for result in retrieved:
                # Simple text overlap check
                if self._texts_related(claim.text, result.content):
                    source_id = result.source_id.split(":")[0]

                    # Check if this is contradicting evidence
                    if "disagree" in result.content.lower() or "however" in result.content.lower():
                        additional_counter.append(result.content[:100])
                    else:
                        additional_sources.append(
                            SourceReference(
                                source_id=source_id,
                                quote=result.content[:100],
                            )
                        )

            # Create enhanced claim
            enhanced = replace(
                claim,
                sources=claim.sources + tuple(additional_sources),
                counterarguments=claim.counterarguments + tuple(additional_counter),
            )
            enhanced_claims.append(enhanced)

        # Look for new uncertainties in retrieved content
        new_uncertainties = list(draft.uncertainties)
        for result in retrieved:
            if "uncertain" in result.content.lower() or "unclear" in result.content.lower():
                uncertainty = result.content[:150]
                if uncertainty not in new_uncertainties:
                    new_uncertainties.append(uncertainty)

        return replace(
            draft,
            generated_at=datetime.now(timezone.utc),
            claims=tuple(enhanced_claims),
            uncertainties=tuple(new_uncertainties),
            narrative="",
        )

    def _texts_related(self, text1: str, text2: str, threshold: float = 0.2) -> bool:
        """Check if two texts are related by keyword overlap."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        if not words1 or not words2:
            return False
        overlap = len(words1 & words2)
        return overlap / min(len(words1), len(words2)) > threshold


class SynthesisMerger:
    """Merges multiple Synthesis candidates.

    Combines claims from all candidates, deduplicating and
    reconciling conflicts in agreement levels.
    """

    async def merge(
        self,
        candidates: Sequence[DiffusionState[Synthesis]],
    ) -> Synthesis:
        """Merge multiple synthesis candidates into one.

        Strategy:
        1. Collect all claims from all candidates
        2. Deduplicate by text similarity
        3. Take strongest evidence for each claim
        4. Merge agreement/disagreement areas

        Args:
            candidates: Final states from parallel trajectories.

        Returns:
            Merged Synthesis.
        """
        if not candidates:
            raise ValueError("No candidates to merge")

        # Use first candidate as template
        template = candidates[0].current_draft

        # Compute panel_size: number of unique experts across all candidates
        _all_expert_ids: set[str] = set()
        for state in candidates:
            for claim in state.current_draft.claims:
                for src in claim.sources:
                    if src.source_id not in ("system", "system_resolution"):
                        _all_expert_ids.add(src.source_id)
        panel_size = max(len(_all_expert_ids), 1)
        logging.getLogger(__name__).info("Merger: panel_size=%d (unique experts across candidates)", panel_size)

        # Collect all claims, keyed by text
        # Prefix claim IDs with trajectory index for uniqueness
        all_claims: dict[str, Claim] = {}
        for traj_idx, state in enumerate(candidates):
            synthesis = state.current_draft
            for claim in synthesis.claims:
                prefixed = replace(claim, claim_id=f"T{traj_idx}_{claim.claim_id}")
                key = claim.text.lower().strip()[:100]
                if key not in all_claims:
                    all_claims[key] = prefixed
                else:
                    # Merge: combine sources and counterarguments
                    existing = all_claims[key]
                    merged_sources = existing.sources + claim.sources
                    merged_counter = existing.counterarguments + claim.counterarguments

                    # Deduplicate sources by (expert_id, normalised_quote)
                    # to prevent the same expert's identical quote from
                    # inflating counts via multiple graph-node IDs.
                    seen_sources: set[tuple[str, str]] = set()
                    unique_sources: list[SourceReference] = []
                    for src in merged_sources:
                        base_id = src.source_id.split("_c")[0] if "_c" in src.source_id else src.source_id
                        norm_quote = (src.quote or "").strip().lower()[:200]
                        dedup_key = (base_id, norm_quote)
                        if dedup_key not in seen_sources:
                            seen_sources.add(dedup_key)
                            unique_sources.append(src)

                    # Recalculate agreement level using panel-size-relative
                    # thresholds (matches aggregation.py approach).
                    # consensus: ≥75% of panel, majority: 50-74%,
                    # divided: 30-49%, minority: <30%
                    n_sources = len(unique_sources)
                    source_ratio = n_sources / panel_size if panel_size > 0 else 0.0
                    if source_ratio >= 0.75:
                        level = "consensus"
                    elif source_ratio >= 0.50:
                        level = "majority"
                    elif source_ratio >= 0.30:
                        level = "divided"
                    else:
                        level = "minority"  # deterministic: <30% sources → minority

                    all_claims[key] = replace(
                        existing,
                        sources=tuple(unique_sources),
                        agreement_level=level,
                        counterarguments=tuple(set(merged_counter)),
                    )

        # Merge areas of agreement/disagreement
        all_agreement: set[str] = set()
        all_disagreement: set[str] = set()
        all_uncertainties: set[str] = set()

        for state in candidates:
            synthesis = state.current_draft
            all_agreement.update(synthesis.areas_of_agreement)
            all_disagreement.update(synthesis.areas_of_disagreement)
            all_uncertainties.update(synthesis.uncertainties)

        # Log verification score distribution (Gná audit finding #5)
        logger = logging.getLogger(__name__)
        all_sources = [
            src for claim in all_claims.values() for src in claim.sources
        ]
        scores = [s.match_score for s in all_sources if s.match_score >= 0]
        status_counts = Counter(s.verification_status for s in all_sources)

        logger.info(
            "Merger: %d claims (%d sources) from %d candidates | "
            "verification: %s",
            len(all_claims),
            len(all_sources),
            len(candidates),
            dict(status_counts),
        )
        if scores:
            sorted_scores = sorted(scores)
            logger.info(
                "Merger scores: min=%.3f mean=%.3f median=%.3f max=%.3f (n=%d)",
                sorted_scores[0],
                mean(scores),
                median(scores),
                sorted_scores[-1],
                len(scores),
            )
            # Per-claim detail at DEBUG
            for key, claim in all_claims.items():
                claim_scores = [
                    s.match_score for s in claim.sources if s.match_score >= 0
                ]
                if claim_scores:
                    logger.debug(
                        "  claim %s: scores=%s avg=%.3f status=%s",
                        claim.claim_id,
                        claim_scores,
                        mean(claim_scores),
                        [s.verification_status for s in claim.sources],
                    )
        else:
            logger.info("Merger scores: no verified sources yet")

        dropped_count = sum(
            1 for s in all_sources if s.verification_status == "failed"
        )
        if dropped_count:
            logger.info(
                "Merger: %d/%d sources have failed verification",
                dropped_count,
                len(all_sources),
            )

        # Enrich claims with corroboration_count (mechanical, from merged sources)
        enriched_claims: list[Claim] = []
        for claim in all_claims.values():
            unique_experts = {
                s.source_id for s in claim.sources
                if s.source_id not in ("system", "system_resolution")
            }
            enriched_claims.append(replace(
                claim,
                corroboration_count=len(unique_experts),
            ))

        # Construct the interim synthesis object
        return replace(
            template,
            generated_at=datetime.now(timezone.utc),
            claims=tuple(enriched_claims),
            areas_of_agreement=tuple(all_agreement),
            areas_of_disagreement=tuple(all_disagreement),
            uncertainties=tuple(all_uncertainties),
            narrative="",  # To be generated in Stage 3
        )
