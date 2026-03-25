"""Graph-specific TTD task implementations.

Implements DraftGenerator, Denoiser, and Merger for ArgumentationGraph
artefacts. Used to extract and refine the argumentation graph from
expert responses.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Sequence, Any
import copy
import uuid

from consensus.config import SamplingConfig
from consensus.diffusion.protocols import RetrievalResult, IdentifiedGap
from consensus.diffusion.state import DiffusionState
from consensus.domain.models import (
    ArgumentationGraph,
    ExpertResponse,
    GraphEdge,
    GraphNode,
    SourceReference,
    VerificationSummary,
    SCHEMA_VERSION,
)
from consensus.domain.utils import deduplicate_sources
from consensus.verification.quote_verifier import verify_quote
from consensus.io.xml_io import extract_xml_block, parse_xml, parse_partial_resolution_xml, parse_gap_elements
from consensus.llm.client import LLMClient
from consensus.logging_utils import set_llm_context, format_llm_context
from consensus.summarise.prompts import PromptRenderer
from consensus.domain.utils import get_response_text

logger = logging.getLogger(__name__)



def verify_graph_quotes(
    graph: ArgumentationGraph,
    responses: Sequence[ExpertResponse],
) -> tuple[ArgumentationGraph, VerificationSummary]:
    """Verify all evidence quotes in a graph against source expert responses.

    For each SourceReference in every node and edge, runs deterministic
    substring/Levenshtein verification against the corresponding expert's
    response text. Updates verification fields and flags nodes where ALL
    evidence quotes failed as ungrounded.

    Args:
        graph: The argumentation graph to verify.
        responses: Original expert responses (source of truth).

    Returns:
        Tuple of (verified graph with updated SourceReferences, summary).
    """
    # Build expert_id -> response text map
    response_map: dict[str, str] = {}
    for r in responses:
        rid = getattr(r, "expert_id", getattr(r, "response_id", ""))
        response_map[rid] = get_response_text(r)

    total = 0
    verified = 0
    paraphrased = 0
    failed = 0
    absent = 0

    def _verify_refs(
        refs: tuple[SourceReference, ...],
    ) -> tuple[tuple[SourceReference, ...], bool]:
        """Verify a tuple of SourceReferences. Returns (updated_refs, any_passed)."""
        nonlocal total, verified, paraphrased, failed, absent
        new_refs: list[SourceReference] = []
        any_passed = False

        for ref in refs:
            source_text = response_map.get(ref.source_id, "")
            # Skip system-generated references
            if ref.source_id == "system" or ref.source_id == "system_resolution":
                new_refs.append(ref)
                continue

            result = verify_quote(ref.quote, source_text)
            total += 1

            if result.status == "verified":
                verified += 1
                any_passed = True
            elif result.status == "paraphrased":
                paraphrased += 1
                any_passed = True
            elif result.status == "absent":
                absent += 1
            else:
                failed += 1

            new_refs.append(SourceReference(
                source_id=ref.source_id,
                quote=ref.quote,
                confidence=ref.confidence,
                verification_status=result.status,
                match_score=result.match_score,
                matched_text=result.matched_text,
            ))

        return tuple(new_refs), any_passed

    # Verify nodes
    new_nodes: list[GraphNode] = []
    for node in graph.nodes:
        new_evidence, any_passed = _verify_refs(node.evidence)
        # Flag as ungrounded if ALL evidence quotes failed and there is evidence
        node_type = node.node_type
        if node.evidence and not any_passed and node.node_type == "claim":
            logger.warning(
                "Node %s flagged as ungrounded: all %d evidence quotes failed verification",
                node.node_id, len(node.evidence),
            )
        new_nodes.append(GraphNode(
            node_id=node.node_id,
            node_type=node_type,
            text=node.text,
            sources=node.sources,
            evidence=new_evidence,
        ))

    # Verify edges
    new_edges: list[GraphEdge] = []
    for edge in graph.edges:
        new_evidence, _ = _verify_refs(edge.evidence)
        new_edges.append(GraphEdge(
            edge_id=edge.edge_id,
            edge_type=edge.edge_type,
            from_node=edge.from_node,
            to_node=edge.to_node,
            sources=edge.sources,
            evidence=new_evidence,
        ))

    verified_graph = ArgumentationGraph(
        schema_version=graph.schema_version,
        study_id=graph.study_id,
        round_id=graph.round_id,
        question_id=graph.question_id,
        generated_at=graph.generated_at,
        model=graph.model,
        prompt_version=graph.prompt_version,
        code_version=graph.code_version,
        nodes=tuple(new_nodes),
        edges=tuple(new_edges),
        node_annotations=graph.node_annotations,
    )

    summary = VerificationSummary(
        total_quotes=total,
        verified_count=verified,
        near_match_count=paraphrased,
        failed_count=failed,
        absent_count=absent,
    )

    logger.info(
        "Quote verification: %d total, %d verified, %d paraphrased, %d failed, %d absent (%.0f%% pass rate)",
        total, verified, paraphrased, failed, absent, summary.verification_rate * 100,
    )

    return verified_graph, summary


class GraphDraftGenerator:
    """Generates initial ArgumentationGraph drafts from expert responses.

    Uses a map-reduce strategy:
    1. Extract atomic graphs from each expert individually (Map).
    2. Merge them into a unified graph.
    3. Resolve cross-expert relationships (Reduce/Refine).
    """

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
        code_version: str,
    ) -> None:
        """Initialize the generator.

        Args:
            llm_client: Client for LLM calls.
            prompt_renderer: Renderer for prompt templates.
            code_version: Git commit hash for provenance.
        """
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer
        self._code_version = code_version

    async def generate(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        n_drafts: int,
        sampling_configs: Sequence[SamplingConfig] | None = None,
    ) -> list[ArgumentationGraph]:
        """Generate N initial graph extractions in parallel.

        Each draft represents a complete extraction pass.
        
        Process (per draft, all drafts run in parallel):
        1. For each response: extract single-expert graph (parallelized)
        2. Merge all single-expert graphs
        3. Run resolution pass to find cross-expert edges

        Args:
            question: The question being addressed.
            responses: Expert responses to extract from.
            n_drafts: Number of drafts to generate.
            sampling_configs: Optional sampling configs for each draft.
                If provided, must have length n_drafts.

        Returns:
            List of initial ArgumentationGraph drafts.
        """
        logger.info("Generating %d graph extraction drafts in parallel", n_drafts)
        
        # Create tasks for all drafts
        tasks = []
        for i in range(n_drafts):
            sampling = sampling_configs[i] if sampling_configs else None
            task = asyncio.create_task(
                self._generate_single_draft(question, responses, i, n_drafts, sampling),
                name=f"draft_{i+1}",
            )
            tasks.append(task)
        
        # Run all drafts in parallel
        drafts = await asyncio.gather(*tasks)
        return list(drafts)
    
    async def _generate_single_draft(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        draft_index: int,
        total_drafts: int,
        sampling: SamplingConfig | None = None,
    ) -> ArgumentationGraph:
        """Generate a single complete draft (extract + merge + resolve).
        
        Args:
            question: The question being addressed.
            responses: Expert responses to extract from.
            draft_index: 0-based index of this draft.
            total_drafts: Total number of drafts being generated.
            sampling: Optional sampling config for this draft.
            
        Returns:
            Complete ArgumentationGraph for this draft.
        """
        draft_num = draft_index + 1
        # Set context for this draft
        set_llm_context(trajectory=f"draft_{draft_num}")
        logger.info(
            "Starting graph extraction draft %d/%d%s",
            draft_num, total_drafts,
            f" (temp={sampling.temperature:.2f})" if sampling else ""
        )
        
        # Phase 1: Map (Extract from each expert with bounded concurrency)
        _EXTRACT_CONCURRENCY = 10
        sem = asyncio.Semaphore(_EXTRACT_CONCURRENCY)

        async def _bounded_extract(resp, draft_idx, samp):
            async with sem:
                return await self._a_extract_single_expert(question, resp, draft_idx, samp)

        tasks = []
        for j, response in enumerate(responses):
            expert_id = getattr(response, "expert_id", getattr(response, "response_id", f"expert_{j+1}"))
            logger.info("  [draft_%d] [%d/%d] Queueing extraction for %s", draft_num, j + 1, len(responses), expert_id)
            task = asyncio.create_task(
                _bounded_extract(response, draft_index, sampling),
                name=f"draft_{draft_num}_extract_{expert_id}",
            )
            tasks.append(task)

        # Run parallel extraction (max 10 concurrent)
        # Use return_exceptions=True so one expert failure doesn't kill the draft
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        # Filter out failed extractions and log failures
        expert_graphs: list[ArgumentationGraph] = []
        failed_experts: list[str] = []
        for j, result in enumerate(raw_results):
            expert_id = getattr(responses[j], "expert_id", getattr(responses[j], "response_id", f"expert_{j+1}"))
            if isinstance(result, Exception):
                failed_experts.append(expert_id)
                logger.error(
                    "[draft_%d] Expert %s extraction failed: %s",
                    draft_num, expert_id, result,
                )
            else:
                expert_graphs.append(result)
                logger.info("Extracted %d nodes, %d edges from expert %s", len(result.nodes), len(result.edges), expert_id)

        if failed_experts:
            logger.warning(
                "[draft_%d] %d/%d expert extractions failed: %s — continuing with %d successful",
                draft_num, len(failed_experts), len(responses),
                failed_experts, len(expert_graphs),
            )

        # Only fail the draft if ALL extractions failed
        if not expert_graphs:
            raise RuntimeError(
                f"Draft {draft_num}: all {len(responses)} expert extractions failed"
            )

        # Phase 2: Merge
        logger.info("[draft_%d] Merging %d individual graphs", draft_num, len(expert_graphs))
        merged_graph = self._merge_graphs(expert_graphs)
        logger.debug("  [draft_%d] Merged graph has %d nodes and %d edges", draft_num, len(merged_graph.nodes), len(merged_graph.edges))

        # Phase 3: Resolve (Find cross-expert relationships)
        # Only resolve if we have multiple experts
        if len(responses) > 1:
            logger.info("[draft_%d] Resolving cross-expert relationships...", draft_num)
            pre_resolution_edges = len(merged_graph.edges)
            final_graph = await self._resolve_relationships(question, merged_graph, sampling)
            cross_expert_edges = len(final_graph.edges) - pre_resolution_edges
            logger.info("Resolution added %d cross-expert edges", cross_expert_edges)
            logger.info("[draft_%d] Resolution complete: %d nodes, %d edges", draft_num, len(final_graph.nodes), len(final_graph.edges))
        else:
            final_graph = merged_graph

        # Phase 4: Verify quotes against original expert responses
        logger.info("[draft_%d] Verifying evidence quotes against source text...", draft_num)
        final_graph, verification_summary = verify_graph_quotes(final_graph, responses)
        logger.info(
            "[draft_%d] Verification complete: %.0f%% pass rate",
            draft_num, verification_summary.verification_rate * 100,
        )

        return final_graph

    async def _a_extract_single_expert(
        self,
        question: str,
        response: ExpertResponse,
        draft_index: int,
        sampling: SamplingConfig | None = None,
        max_retries: int = 3,
    ) -> ArgumentationGraph:
        """Asynchronously extract graph from a single expert response.
        
        Includes retry logic with exponential backoff to ensure each expert
        is represented in the final graph.
        """
        template_path = self._prompt_renderer.template_path.parent / "extraction_single.mustache"
        renderer = PromptRenderer(template_path)

        response_text = ""
        if hasattr(response, "response") and not hasattr(response, "claims"):
            response_text = response.response # type: ignore
        else:
            # Reconstruct text from structured response as fallback
            response_text = "\n".join(list(response.claims) + list(response.evidence))

        expert_id = getattr(response, "expert_id", getattr(response, "response_id", "unknown"))

        prompt = renderer.render(
            question=question,
            expert_id=expert_id,
            response=response_text
        )

        # Set context for this extraction
        set_llm_context(phase=f"extract:{expert_id}")
        
        last_error: Exception | None = None
        for attempt in range(max_retries):
            llm_response = await self._llm_client.a_generate(prompt, sampling=sampling)
            if not llm_response.content or not llm_response.content.strip():
                ctx = format_llm_context()
                logger.warning("%s LLM returned empty response for expert %s extraction", ctx, expert_id)
                # Treat as empty graph — retry logic will handle
                result = self._parse_extraction(
                    llm_output="<graph><nodes/><edges/></graph>",
                    model=llm_response.model,
                    draft_index=draft_index,
                    expert_id=expert_id,
                    suppress_warning=True,
                )
                if attempt < max_retries - 1:
                    backoff = 2 ** attempt
                    await asyncio.sleep(backoff)
                continue
            
            result = self._parse_extraction(
                llm_output=llm_response.content,
                model=llm_response.model,
                draft_index=draft_index,
                expert_id=expert_id,
                suppress_warning=(attempt < max_retries - 1),  # Only warn on final failure
            )
            
            # Check if extraction succeeded (has nodes)
            if result.nodes:
                return result
            
            # Extraction failed (empty graph) - retry with backoff
            if attempt < max_retries - 1:
                backoff = 2 ** attempt  # 1s, 2s, 4s
                ctx = format_llm_context()
                logger.info(
                    "%s Extraction returned empty graph, retrying in %ds (attempt %d/%d)",
                    ctx, backoff, attempt + 1, max_retries
                )
                await asyncio.sleep(backoff)
        
        # All retries exhausted - return empty graph with warning
        ctx = format_llm_context()
        logger.warning(
            "%s EXTRACTION FAILED: All %d attempts returned empty graph for %s",
            ctx, max_retries, expert_id
        )
        return result  # Return last (empty) result

    def _extract_single_expert(
        self,
        question: str,
        response: ExpertResponse,
        draft_index: int,
    ) -> ArgumentationGraph:
        """Extract graph from a single expert response (synchronous wrapper)."""
        import asyncio
        return asyncio.run(self._a_extract_single_expert(question, response, draft_index))

    def _parse_extraction(
        self,
        llm_output: str,
        model: str,
        draft_index: int,
        expert_id: str,
        suppress_warning: bool = False,
    ) -> ArgumentationGraph:
        """Parse LLM extraction output into ArgumentationGraph.
        
        Args:
            llm_output: Raw LLM response.
            model: Model identifier.
            draft_index: Which draft this is for.
            expert_id: Expert being extracted.
            suppress_warning: If True, don't log warning on failure (used during retries).
        """
        try:
            xml_content = extract_xml_block(llm_output)
            root = parse_xml(xml_content)
        except Exception as e:
            # Return empty graph on failure
            if not suppress_warning:
                ctx = format_llm_context()
                logger.warning("%s HEURISTIC FALLBACK: extraction parse failed (%s), returning empty graph", ctx, e)
            return ArgumentationGraph(
                schema_version=SCHEMA_VERSION,
                study_id="", round_id="", question_id="",
                generated_at=datetime.now(timezone.utc),
                model=model, prompt_version="v1/single", code_version=self._code_version,
                nodes=(), edges=()
            )

        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        node_annotations: list[tuple[str, str, str]] = []

        # Parse Nodes
        nodes_elem = root.find("nodes")
        if nodes_elem is not None:
            for node_elem in nodes_elem.findall("node"):
                node_id = node_elem.get("id") or f"n_{uuid.uuid4().hex[:6]}"
                # Namespace node ID with expert to avoid collisions before merge
                node_id = f"{expert_id}_{node_id}" 
                
                node_type = node_elem.get("type", "claim")
                text_elem = node_elem.find("text")
                text = text_elem.text.strip() if text_elem is not None and text_elem.text else ""

                # Extract evidence_type annotation for evidence_quote nodes
                if node_type == "evidence_quote":
                    ev_type = node_elem.get("evidence_type")
                    if ev_type in ("research_finding", "personal_experience", "case_study", "statistic"):
                        node_annotations.append((node_id, "evidence_type", ev_type))

                # Sources should be strictly the expert
                sources = (expert_id,)

                evidence: list[SourceReference] = []
                evidence_elem = node_elem.find("evidence")
                if evidence_elem is not None:
                    for qt in evidence_elem.findall("quote"):
                        quote_text = (qt.text or "").strip()
                        if quote_text:
                            evidence.append(SourceReference(source_id=expert_id, quote=quote_text))

                nodes.append(GraphNode(
                    node_id=node_id,
                    node_type=node_type, # type: ignore
                    text=text,
                    sources=sources,
                    evidence=tuple(evidence)
                ))

        # Parse Edges
        edges_elem = root.find("edges")
        if edges_elem is not None:
            for edge_elem in edges_elem.findall("edge"):
                edge_id = edge_elem.get("id") or f"e_{uuid.uuid4().hex[:6]}"
                edge_type = edge_elem.get("type", "supports")
                from_node = edge_elem.get("from", "").strip()
                to_node = edge_elem.get("to", "").strip()
                
                if from_node and to_node:
                    # Apply namespacing
                    from_node = f"{expert_id}_{from_node}"
                    to_node = f"{expert_id}_{to_node}"
                    
                    evidence: list[SourceReference] = []
                    evidence_elem = edge_elem.find("evidence")
                    if evidence_elem is not None:
                        for qt in evidence_elem.findall("quote"):
                            quote_text = (qt.text or "").strip()
                            if quote_text:
                                evidence.append(SourceReference(source_id=expert_id, quote=quote_text))

                    # Extract edge strength annotation
                    edge_strength = edge_elem.get("strength")
                    if edge_strength in ("strong", "moderate", "weak"):
                        node_annotations.append((edge_id, "edge_strength", edge_strength))

                    edges.append(GraphEdge(
                        edge_id=edge_id,
                        edge_type=edge_type, # type: ignore
                        from_node=from_node,
                        to_node=to_node,
                        sources=(expert_id,),
                        evidence=tuple(evidence)
                    ))

        return ArgumentationGraph(
            schema_version=SCHEMA_VERSION,
            study_id="", round_id="", question_id="",
            generated_at=datetime.now(timezone.utc),
            model=model,
            prompt_version="v1/single",
            code_version=self._code_version,
            nodes=tuple(nodes),
            edges=tuple(edges),
            node_annotations=tuple(node_annotations),
        )

    def _merge_graphs(self, graphs: list[ArgumentationGraph]) -> ArgumentationGraph:
        """Merge multiple graphs into one (concatenation)."""
        all_nodes = []
        all_edges = []
        all_annotations: list[tuple[str, str, str]] = []
        for g in graphs:
            all_nodes.extend(g.nodes)
            all_edges.extend(g.edges)
            all_annotations.extend(g.node_annotations)
        
        # Basic container
        if not graphs:
            return ArgumentationGraph(
                schema_version=SCHEMA_VERSION,
                study_id="", round_id="", question_id="",
                generated_at=datetime.now(timezone.utc),
                model="merged", prompt_version="", code_version=self._code_version,
                nodes=(), edges=()
            )
            
        template = graphs[0]
        return ArgumentationGraph(
            schema_version=template.schema_version,
            study_id=template.study_id,
            round_id=template.round_id,
            question_id=template.question_id,
            generated_at=datetime.now(timezone.utc),
            model=template.model,
            prompt_version=template.prompt_version,
            code_version=self._code_version,
            nodes=tuple(all_nodes),
            edges=tuple(all_edges),
            node_annotations=tuple(all_annotations),
        )

    async def _resolve_relationships(
        self,
        question: str,
        graph: ArgumentationGraph,
        sampling: SamplingConfig | None = None,
    ) -> ArgumentationGraph:
        """Identify cross-expert relationships and merge identical claims."""
        template_path = self._prompt_renderer.template_path.parent / "resolution.mustache"
        renderer = PromptRenderer(template_path)

        # Prepare claims context
        claims_data = [
            {"node_id": n.node_id, "text": n.text, "sources": list(n.sources)}
            for n in graph.nodes if n.node_type == "claim"
        ]

        prompt = renderer.render(
            question=question,
            claims=claims_data
        )

        set_llm_context(phase="resolution")
        llm_response = await self._llm_client.a_generate(prompt, sampling=sampling)
        
        return self._apply_resolution(graph, llm_response.content)

    def _apply_resolution(self, graph: ArgumentationGraph, llm_output: str) -> ArgumentationGraph:
        """Apply the resolution edges and merges to the graph.
        
        Uses partial XML recovery to salvage results from truncated output.
        """
        ctx = format_llm_context()
        
        # Use partial recovery parser - handles both complete and truncated XML
        result = parse_partial_resolution_xml(llm_output)
        
        if result.error:
            logger.warning(
                "%s HEURISTIC FALLBACK: resolution parse failed (%s), returning unresolved graph",
                ctx, result.error
            )
            return graph
        
        if result.was_truncated:
            logger.warning(
                "%s PARTIAL RECOVERY: resolution XML was truncated, recovered %d edges and %d merges",
                ctx, len(result.edges), len(result.merges)
            )
        
        new_edges = list(graph.edges)
        
        # 1. Apply Edges (Cross-expert)
        added_edges = 0
        for from_id, to_id, etype, reasoning in result.edges:
            new_edges.append(GraphEdge(
                edge_id=f"res_{uuid.uuid4().hex[:6]}",
                edge_type=etype,  # type: ignore
                from_node=from_id,
                to_node=to_id,
                sources=("system_resolution",),
                evidence=(SourceReference(source_id="system", quote=reasoning),)
            ))
            added_edges += 1
        if added_edges:
            logger.info("  Added %d cross-expert edges", added_edges)

        # 2. Handle Merges
        node_map = {n.node_id: n for n in graph.nodes}
        remap: dict[str, str] = {}  # old_id -> new_id

        merge_count = 0
        for canonical_id, merge_ids, _reasoning in result.merges:
            if not canonical_id or canonical_id not in node_map:
                continue

            canonical_node = node_map[canonical_id]
            
            for mid in merge_ids:
                if mid in node_map and mid != canonical_id:
                    target = node_map[mid]
                    logger.debug("  Merging node %s into %s", mid, canonical_id)
                    # Merge metadata into canonical
                    new_sources = tuple(set(canonical_node.sources + target.sources))
                    new_evidence = canonical_node.evidence + target.evidence
                    
                    canonical_node = GraphNode(
                        node_id=canonical_node.node_id,
                        node_type=canonical_node.node_type,
                        text=canonical_node.text,
                        sources=new_sources,
                        evidence=new_evidence
                    )
                    node_map[canonical_id] = canonical_node
                    remap[mid] = canonical_id
                    if mid in node_map:
                        del node_map[mid]
                    merge_count += 1
        if merge_count:
            logger.info("  Merged %d duplicate claims", merge_count)

        # Rebuild graph with remapped edges
        final_nodes = list(node_map.values())
        final_edges = []
        
        for edge in new_edges:
            u = remap.get(edge.from_node, edge.from_node)
            v = remap.get(edge.to_node, edge.to_node)
            
            if u != v and u in node_map and v in node_map:
                final_edges.append(GraphEdge(
                    edge_id=edge.edge_id,
                    edge_type=edge.edge_type,
                    from_node=u,
                    to_node=v,
                    sources=edge.sources,
                    evidence=edge.evidence
                ))

        # Remap node_annotations through merges and filter to surviving nodes
        final_node_ids = {n.node_id for n in final_nodes}
        final_edge_ids = {e.edge_id for e in final_edges}
        remapped_annotations: list[tuple[str, str, str]] = []
        for node_id, key, value in graph.node_annotations:
            mapped_id = remap.get(node_id, node_id)
            if mapped_id in final_node_ids or mapped_id in final_edge_ids:
                remapped_annotations.append((mapped_id, key, value))

        return ArgumentationGraph(
            schema_version=graph.schema_version,
            study_id=graph.study_id,
            round_id=graph.round_id,
            question_id=graph.question_id,
            generated_at=datetime.now(timezone.utc),
            model=graph.model,
            prompt_version=graph.prompt_version,
            code_version=graph.code_version,
            nodes=tuple(final_nodes),
            edges=tuple(final_edges),
            node_annotations=tuple(remapped_annotations),
        )


class GraphDenoiser:
    """Refines ArgumentationGraph through denoising steps.

    Each step identifies gaps (missing claims, unsupported edges, etc.)
    and uses retrieved context to improve the graph.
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
        draft: ArgumentationGraph,
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> list[IdentifiedGap]:
        """Identify gaps in the current graph using LLM analysis.

        Uses gap_identify.mustache template to generate targeted queries
        for missing content, weak evidence, or structural issues.

        Args:
            draft: Current graph draft.
            fitness_feedback: Optional fitness evaluation feedback.
            sampling: Optional sampling configuration.

        Returns:
            List of identified gaps with retrieval queries.
        """
        from consensus.io.xml_io import extract_xml_block
        from consensus.summarise.template_utils import format_graph_for_template
        import xml.etree.ElementTree as ET
        
        template_path = self._prompt_renderer.template_path.parent / "gap_identify.mustache"
        renderer = PromptRenderer(template_path)
        
        context: dict[str, Any] = {
            "draft": format_graph_for_template(draft),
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
    
    def _heuristic_identify(self, draft: ArgumentationGraph) -> list[IdentifiedGap]:
        """Fallback heuristic gap identification when LLM fails.
        
        Args:
            draft: Current graph draft.
            
        Returns:
            List of identified gaps with queries.
        """
        gaps: list[str] = []

        # Check for claims without evidence
        for node in draft.nodes:
            if node.node_type == "claim" and not node.evidence:
                gaps.append(f"Missing evidence for claim: {node.text[:50]}...")

        # Check for evidence nodes not linked to claims
        claim_ids = {n.node_id for n in draft.nodes if n.node_type == "claim"}
        linked_evidence = {e.from_node for e in draft.edges if e.edge_type == "supports"}

        for node in draft.nodes:
            if node.node_type == "evidence_quote" and node.node_id not in linked_evidence:
                gaps.append(f"Unlinked evidence: {node.text[:50]}...")

        # Check for potential missing conflict relations
        if len(claim_ids) > 1:
            attack_edges = [e for e in draft.edges if e.edge_type == "attacks"]
            if not attack_edges:
                gaps.append("No conflict relations identified - check for disagreements")

        # Add general coverage check
        gaps.append("Check for claims in source material not yet extracted")

        # Wrap as IdentifiedGap objects (using description as query for now)
        return [IdentifiedGap(description=g, query=g) for g in gaps]


    def _apply_patch(
        self,
        draft: ArgumentationGraph,
        patch_xml: str,
    ) -> ArgumentationGraph:
        """Apply a patch XML to the graph, preserving existing verification status.

        Operates on a deep copy — the original draft is not mutated.
        All operations are atomic: if any fails validation, the entire patch is rejected.

        Args:
            draft: Current argumentation graph.
            patch_xml: XML string containing patch operations.

        Returns:
            New ArgumentationGraph with patch applied.

        Raises:
            ValueError: If patch references non-existent nodes/edges or is malformed.
        """
        import xml.etree.ElementTree as ET

        root = ET.fromstring(patch_xml)

        # Deep copy to avoid mutating original
        nodes = list(copy.deepcopy(draft.nodes))
        edges = list(copy.deepcopy(draft.edges))
        node_annotations = list(draft.node_annotations)
        node_map = {n.node_id: i for i, n in enumerate(nodes)}
        edge_map = {e.edge_id: i for i, e in enumerate(edges)}

        # Collect new node IDs from <add> section for edge validation
        add_elem = root.find("add")
        new_node_ids: set[str] = set()
        if add_elem is not None:
            for node_elem in add_elem.findall("node"):
                nid = node_elem.get("id", "")
                if nid:
                    new_node_ids.add(nid)

        # --- ADD operations ---
        if add_elem is not None:
            for node_elem in add_elem.findall("node"):
                node_id = node_elem.get("id", f"new_{uuid.uuid4().hex[:6]}")
                node_type = node_elem.get("type", "claim")
                text_elem = node_elem.find("text")
                text = text_elem.text.strip() if text_elem is not None and text_elem.text else ""

                sources: list[str] = []
                sources_elem = node_elem.find("sources")
                if sources_elem is not None:
                    for s in sources_elem.findall("source"):
                        if s.text:
                            sources.append(s.text.strip())

                evidence: list[SourceReference] = []
                evidence_elem = node_elem.find("evidence")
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

                # Extract evidence_type annotation for evidence_quote nodes
                if node_type == "evidence_quote":
                    ev_type = node_elem.get("evidence_type")
                    if ev_type in ("research_finding", "personal_experience", "case_study", "statistic"):
                        node_annotations.append((node_id, "evidence_type", ev_type))

                new_node = GraphNode(
                    node_id=node_id,
                    node_type=node_type,  # type: ignore
                    text=text,
                    sources=tuple(sources),
                    evidence=tuple(evidence),
                )
                nodes.append(new_node)
                node_map[node_id] = len(nodes) - 1

            for edge_elem in add_elem.findall("edge"):
                edge_id = edge_elem.get("id", f"new_e_{uuid.uuid4().hex[:6]}")
                edge_type = edge_elem.get("type", "supports")
                from_node = edge_elem.get("from", "")
                to_node = edge_elem.get("to", "")

                # Validate references: must exist in current graph or in this patch's adds
                if from_node not in node_map and from_node not in new_node_ids:
                    raise ValueError(f"Edge references non-existent from_node: {from_node}")
                if to_node not in node_map and to_node not in new_node_ids:
                    raise ValueError(f"Edge references non-existent to_node: {to_node}")

                # Extract edge strength annotation
                edge_strength = edge_elem.get("strength")
                if edge_strength in ("strong", "moderate", "weak"):
                    node_annotations.append((edge_id, "edge_strength", edge_strength))

                new_edge = GraphEdge(
                    edge_id=edge_id,
                    edge_type=edge_type,  # type: ignore
                    from_node=from_node,
                    to_node=to_node,
                    sources=(),
                    evidence=(),
                )
                edges.append(new_edge)
                edge_map[edge_id] = len(edges) - 1

        # --- MODIFY operations ---
        modify_elem = root.find("modify")
        if modify_elem is not None:
            for node_elem in modify_elem.findall("node"):
                node_id = node_elem.get("id", "")
                if node_id not in node_map:
                    raise ValueError(f"Modify references non-existent node: {node_id}")

                idx = node_map[node_id]
                node = nodes[idx]
                new_evidence = list(node.evidence)
                new_text = node.text
                new_sources = list(node.sources)

                # Check for unrecognised modify: must have known sub-operations
                known_tags = {"add_evidence", "update_text", "add_source"}
                child_tags = {child.tag for child in node_elem}
                if child_tags and not child_tags & known_tags:
                    raise ValueError(f"Modify node {node_id} has no recognised sub-operations: {child_tags}")

                # add_evidence
                for ae in node_elem.findall("add_evidence"):
                    for qt in ae.findall("quote"):
                        source_id = qt.get("source", "")
                        quote_text = (qt.text or "").strip()
                        if source_id and quote_text:
                            new_evidence.append(SourceReference(
                                source_id=source_id,
                                quote=quote_text,
                                verification_status="unverified",
                                match_score=-1.0,
                            ))

                # update_text
                ut = node_elem.find("update_text")
                if ut is not None and ut.text:
                    new_text = ut.text.strip()

                # add_source
                for as_elem in node_elem.findall("add_source"):
                    if as_elem.text:
                        new_sources.append(as_elem.text.strip())

                nodes[idx] = GraphNode(
                    node_id=node.node_id,
                    node_type=node.node_type,
                    text=new_text,
                    sources=tuple(new_sources),
                    evidence=deduplicate_sources(new_evidence),
                )

            for edge_elem in modify_elem.findall("edge"):
                edge_id = edge_elem.get("id", "")
                if edge_id not in edge_map:
                    raise ValueError(f"Modify references non-existent edge: {edge_id}")

                idx = edge_map[edge_id]
                edge = edges[idx]

                ut = edge_elem.find("update_type")
                if ut is not None and ut.text:
                    edges[idx] = GraphEdge(
                        edge_id=edge.edge_id,
                        edge_type=ut.text.strip(),  # type: ignore
                        from_node=edge.from_node,
                        to_node=edge.to_node,
                        sources=edge.sources,
                        evidence=edge.evidence,
                    )

        # --- REMOVE operations ---
        remove_elem = root.find("remove")
        removed_node_ids: set[str] = set()
        removed_edge_ids: set[str] = set()
        if remove_elem is not None:
            for node_elem in remove_elem.findall("node"):
                node_id = node_elem.get("id", "")
                if node_id and node_id not in node_map:
                    raise ValueError(f"Remove references non-existent node: {node_id}")
                removed_node_ids.add(node_id)

            for edge_elem in remove_elem.findall("edge"):
                edge_id = edge_elem.get("id", "")
                if edge_id and edge_id not in edge_map:
                    raise ValueError(f"Remove references non-existent edge: {edge_id}")
                removed_edge_ids.add(edge_id)

        # Apply removals: remove nodes and any edges referencing removed nodes
        nodes = [n for n in nodes if n.node_id not in removed_node_ids]
        edges = [e for e in edges
                 if e.edge_id not in removed_edge_ids
                 and e.from_node not in removed_node_ids
                 and e.to_node not in removed_node_ids]

        # Filter out annotations for removed nodes
        remaining_node_ids = {n.node_id for n in nodes}
        node_annotations = [a for a in node_annotations if a[0] in remaining_node_ids]

        return ArgumentationGraph(
            schema_version=draft.schema_version,
            study_id=draft.study_id,
            round_id=draft.round_id,
            question_id=draft.question_id,
            generated_at=datetime.now(timezone.utc),
            model=draft.model,
            prompt_version=draft.prompt_version,
            code_version=draft.code_version,
            nodes=tuple(nodes),
            edges=tuple(edges),
            node_annotations=tuple(node_annotations),
        )

    async def resolve(
        self,
        draft: ArgumentationGraph,
        gaps: list[IdentifiedGap],
        retrieved: list[RetrievalResult],
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> ArgumentationGraph:
        """Perform one denoising step on the graph using LLM synthesis.

        Uses patch-based resolution when incremental_resolve is enabled,
        falling back to full regeneration on failure or when disabled.

        Args:
            draft: Current graph draft.
            gaps: Identified gaps from identify step.
            retrieved: Context retrieved for this step.
            fitness_feedback: Optional fitness evaluation feedback.
            sampling: Optional sampling configuration.

        Returns:
            Refined graph.
        """
        from consensus.io.xml_io import extract_xml_block
        from consensus.summarise.template_utils import format_graph_for_template
        import xml.etree.ElementTree as ET
        
        # If no retrieved content, return draft unchanged
        if not retrieved:
            return draft
        
        # Try patch-based resolution first if enabled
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
            "draft": format_graph_for_template(draft),
            "gaps": gaps_data,
            "retrieved": retrieved_data,
        }
        
        if fitness_feedback:
            context["fitness_feedback"] = fitness_feedback
        
        prompt = renderer.render(**context)
        response = await self._llm_client.a_generate(prompt, sampling=sampling)
        
        # Parse XML response to get refined graph
        try:
            xml_content = extract_xml_block(response.content)
            root = ET.fromstring(xml_content)
            
            # Parse nodes
            nodes: list[GraphNode] = []
            nodes_elem = root.find("nodes")
            if nodes_elem is not None:
                for node_elem in nodes_elem.findall("node"):
                    node_id = node_elem.get("id", f"n_{uuid.uuid4().hex[:6]}")
                    node_type = node_elem.get("type", "claim")
                    
                    text_elem = node_elem.find("text")
                    text = text_elem.text.strip() if text_elem is not None and text_elem.text else ""
                    
                    sources = []
                    sources_elem = node_elem.find("sources")
                    if sources_elem is not None:
                        for source_elem in sources_elem.findall("source"):
                            if source_elem.text:
                                sources.append(source_elem.text.strip())
                    
                    evidence_refs = []
                    evidence_elem = node_elem.find("evidence")
                    if evidence_elem is not None:
                        for quote_elem in evidence_elem.findall("quote"):
                            source_id = quote_elem.get("source", "")
                            quote_text = quote_elem.text.strip() if quote_elem.text else ""
                            if source_id and quote_text:
                                evidence_refs.append(SourceReference(
                                    source_id=source_id,
                                    quote=quote_text
                                ))
                    
                    nodes.append(GraphNode(
                        node_id=node_id,
                        node_type=node_type,  # type: ignore
                        text=text,
                        sources=tuple(sources),
                        evidence=tuple(evidence_refs)
                    ))
            
            # Parse edges
            edges: list[GraphEdge] = []
            edges_elem = root.find("edges")
            if edges_elem is not None:
                for edge_elem in edges_elem.findall("edge"):
                    edge_id = edge_elem.get("id", f"e_{uuid.uuid4().hex[:6]}")
                    edge_type = edge_elem.get("type", "supports")
                    from_node = edge_elem.get("from", "")
                    to_node = edge_elem.get("to", "")
                    
                    sources = []
                    sources_elem = edge_elem.find("sources")
                    if sources_elem is not None:
                        for source_elem in sources_elem.findall("source"):
                            if source_elem.text:
                                sources.append(source_elem.text.strip())
                    
                    edges.append(GraphEdge(
                        edge_id=edge_id,
                        edge_type=edge_type,  # type: ignore
                        from_node=from_node,
                        to_node=to_node,
                        sources=tuple(sources),
                        evidence=()
                    ))
            
            return ArgumentationGraph(
                schema_version=draft.schema_version,
                study_id=draft.study_id,
                round_id=draft.round_id,
                question_id=draft.question_id,
                generated_at=datetime.now(timezone.utc),
                model=draft.model,
                prompt_version=draft.prompt_version,
                code_version=draft.code_version,
                nodes=tuple(nodes),
                edges=tuple(edges),
                node_annotations=draft.node_annotations,
            )
            
        except Exception as e:
            ctx = format_llm_context()
            logger.warning("%s HEURISTIC FALLBACK: gap_resolve parse failed (%s), using heuristic", ctx, e)
            logger.debug("XML content was: %s", response.content[:500])
            return self._heuristic_resolve(draft, retrieved)
    

    async def _resolve_patch(
        self,
        draft: ArgumentationGraph,
        gaps: list[IdentifiedGap],
        retrieved: list[RetrievalResult],
        fitness_feedback: str | None = None,
        sampling: SamplingConfig | None = None,
    ) -> ArgumentationGraph:
        """Resolve gaps using patch-based approach (preserves verification status).

        Args:
            draft: Current graph draft.
            gaps: Identified gaps.
            retrieved: Retrieved content.
            fitness_feedback: Optional fitness feedback.
            sampling: Optional sampling config.

        Returns:
            Patched graph with existing verification preserved.

        Raises:
            Exception: On any patch failure (caller falls back to full regen).
        """
        from consensus.io.xml_io import extract_xml_block
        from consensus.summarise.template_utils import format_graph_for_template
        import xml.etree.ElementTree as ET

        template_path = self._prompt_renderer.template_path.parent / "gap_resolve_patch.mustache"
        renderer = PromptRenderer(template_path)

        retrieved_data = [
            {"source_id": r.source_id, "source_type": r.source_type, "content": r.content}
            for r in retrieved
        ]
        gaps_data = [{"description": g.description, "query": g.query} for g in gaps]

        context: dict[str, Any] = {
            "draft": format_graph_for_template(draft),
            "gaps": gaps_data,
            "retrieved": retrieved_data,
        }
        if fitness_feedback:
            context["fitness_feedback"] = fitness_feedback

        prompt = renderer.render(**context)
        response = await self._llm_client.a_generate(prompt, sampling=sampling)

        xml_content = extract_xml_block(response.content)
        root = ET.fromstring(xml_content)

        # If LLM returned full <graph> instead of <patch>, fall back
        if root.tag == "graph":
            ctx = format_llm_context()
            logger.warning("%s LLM returned <graph> instead of <patch>, falling back to full-regen parser", ctx)
            raise ValueError("LLM returned full graph instead of patch")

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
        draft: ArgumentationGraph,
        retrieved: list[RetrievalResult],
    ) -> ArgumentationGraph:
        """Fallback heuristic gap resolution when LLM fails.
        
        Args:
            draft: Current graph draft.
            retrieved: Retrieved content.
            
        Returns:
            Refined graph.
        """
        # Collect new nodes from retrieved content
        new_nodes = list(draft.nodes)
        new_edges = list(draft.edges)

        existing_texts = {n.text.lower() for n in draft.nodes}

        # Step used to namespace new nodes to avoid collisions
        step_prefix = f"r_{uuid.uuid4().hex[:4]}"

        for i, result in enumerate(retrieved):
            # Add new content as nodes if not already present
            if result.content.lower() not in existing_texts:
                node_id = f"{step_prefix}_{i}"

                # Determine node type based on source
                if "claim" in result.source_type:
                    node_type = "claim"
                else:
                    node_type = "evidence_quote"

                # Extract source_id from compound ID
                source_id = result.source_id.split(":")[0]

                new_node = GraphNode(
                    node_id=node_id,
                    node_type=node_type, # type: ignore
                    text=result.content,
                    sources=(source_id,),
                    evidence=(
                        SourceReference(
                            source_id=source_id,
                            quote=result.content[:100],
                        ),
                    ) if node_type == "claim" else (),
                )
                new_nodes.append(new_node)
                existing_texts.add(result.content.lower())

        return ArgumentationGraph(
            schema_version=draft.schema_version,
            study_id=draft.study_id,
            round_id=draft.round_id,
            question_id=draft.question_id,
            generated_at=datetime.now(timezone.utc),
            model=draft.model,
            prompt_version=draft.prompt_version,
            code_version=draft.code_version,
            nodes=tuple(new_nodes),
            edges=tuple(new_edges),
            node_annotations=draft.node_annotations,
        )


class GraphMerger:
    """Merges multiple ArgumentationGraph candidates.

    Combines nodes and edges from all candidates, deduplicating
    by semantic similarity and preserving the best evidence.
    """

    def __init__(self, similarity_threshold: float = 0.8) -> None:
        """Initialize the merger.

        Args:
            similarity_threshold: Threshold for considering nodes duplicates.
        """
        self._similarity_threshold = similarity_threshold

    async def merge(
        self,
        candidates: Sequence[DiffusionState[ArgumentationGraph]],
    ) -> ArgumentationGraph:
        """Merge multiple graph candidates into one.

        Strategy:
        1. Collect all nodes from all candidates
        2. Deduplicate by text similarity
        3. Merge evidence for duplicate nodes
        4. Collect and deduplicate edges

        Args:
            candidates: Final states from parallel trajectories.

        Returns:
            Merged ArgumentationGraph.
        """
        if not candidates:
            raise ValueError("No candidates to merge")

        # Use first candidate as template for metadata
        template = candidates[0].current_draft

        # Collect all nodes
        all_nodes: dict[str, GraphNode] = {}  # text_key -> node
        for state in candidates:
            graph = state.current_draft
            for node in graph.nodes:
                key = node.text.lower().strip()
                if key not in all_nodes:
                    all_nodes[key] = node
                else:
                    # Merge evidence from duplicate
                    existing = all_nodes[key]
                    merged_evidence = existing.evidence + node.evidence
                    merged_sources = tuple(set(existing.sources + node.sources))
                    all_nodes[key] = GraphNode(
                        node_id=existing.node_id,
                        node_type=existing.node_type,
                        text=existing.text,
                        sources=merged_sources,
                        evidence=merged_evidence,
                    )

        # Collect all edges (deduplicate by from/to/type)
        all_edges: dict[str, GraphEdge] = {}
        for state in candidates:
            graph = state.current_draft
            for edge in graph.edges:
                key = f"{edge.from_node}:{edge.to_node}:{edge.edge_type}"
                if key not in all_edges:
                    all_edges[key] = edge

        # Merge node_annotations from all candidates
        all_annotations: list[tuple[str, str, str]] = []
        for state in candidates:
            all_annotations.extend(state.current_draft.node_annotations)

        return ArgumentationGraph(
            schema_version=template.schema_version,
            study_id=template.study_id,
            round_id=template.round_id,
            question_id=template.question_id,
            generated_at=datetime.now(timezone.utc),
            model=template.model,
            prompt_version=template.prompt_version,
            code_version=template.code_version,
            nodes=tuple(all_nodes.values()),
            edges=tuple(all_edges.values()),
            node_annotations=tuple(all_annotations),
        )

