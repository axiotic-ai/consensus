"""Synthesis strategies implementing different summarisation approaches.

This module implements the Strategy pattern for synthesis, allowing runtime selection
of different approaches:
1. SinglePromptStrategy: Direct one-shot synthesis (baseline)
2. DiffusionStrategy: Iterative refinement using Test-Time Diffusion (TTD)
3. CommitteeStrategy: Multi-agent consensus (future work)
"""

from __future__ import annotations

import asyncio
import logging

from dataclasses import replace
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

from consensus.config import EmbeddingConfig
from consensus.diffusion.graph_tasks import (
    GraphDenoiser,
    GraphDraftGenerator,
    GraphMerger,
    verify_graph_quotes,
)
from consensus.diffusion.narrative_tasks import (
    NarrativeDenoiser,
    NarrativeDraftGenerator,
    NarrativeMerger,
    parse_narrative_to_statements,
    sanitise_narrative,
)
from consensus.diffusion.retrieval import HybridRetriever, ResponseOnlyRetriever, SemanticRetriever
from consensus.diffusion.runner import TTDConfig, TTDRunner
from consensus.diffusion.synthesis_tasks import (
    SynthesisDenoiser,
    SynthesisDraftGenerator,
    SynthesisMerger,
)
from consensus.domain.models import (
    ArgumentationGraph,
    ExpertResponse,
    GraphEdge,
    GraphNode,
    PipelineResult,
    ProvenanceSummary,
    SCHEMA_VERSION,
    Synthesis,
    VerificationSummary,
    Claim,
    MinorityReport,
    SourceReference,
)
from consensus.io.checkpoints import CheckpointManager
from consensus.io.xml_io import extract_xml_block, parse_xml
from consensus.llm.client import LLMClient
from consensus.domain.utils import get_response_text
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import format_expert_responses
from consensus.llm.cost_tracker import CostTracker
from consensus.verification.quote_verifier import verify_quote

logger = logging.getLogger(__name__)

# Fitness evaluation dimension constants
GRAPH_FITNESS_DIMENSIONS = [
    "groundedness", "coverage", "atomicity",
    "non_redundancy", "relation_coherence", "dissent_preservation",
]
SYNTHESIS_FITNESS_DIMENSIONS = [
    "completeness", "dissent_visibility", "faithfulness",
    "neutrality", "structural_clarity", "traceability",
]
NARRATIVE_FITNESS_DIMENSIONS = [
    "completeness", "dissent_visibility", "faithfulness",
    "neutrality", "structural_clarity", "traceability",
]

def _enrich_citations(synthesis: Synthesis) -> Synthesis:
    """Extract external references (URLs, DOIs, bracketed citations) from all source quotes.

    Iterates claims → sources, calls extract_external_references on each quote,
    and returns a new Synthesis with enriched SourceReferences via replace().
    Shared between DiffusionStrategy and CommitteeStrategy.
    """
    from consensus.summarise.citations import extract_external_references

    new_claims: list[Claim] = []
    for claim in synthesis.claims:
        new_sources: list[SourceReference] = []
        for src in claim.sources:
            if src.external_references:
                new_sources.append(src)
                continue
            ext_refs = extract_external_references(src.quote)
            if ext_refs:
                new_sources.append(replace(src, external_references=ext_refs))
            else:
                new_sources.append(src)
        new_claims.append(replace(claim, sources=tuple(new_sources)))
    return replace(synthesis, claims=tuple(new_claims))


def _normalise_source_ids(
    synthesis: Synthesis,
    responses: Sequence[ExpertResponse],
    graph: ArgumentationGraph | None = None,
) -> Synthesis:
    """Normalise graph node IDs back to plain expert IDs.

    TTD graph extraction namespaces node IDs as ``{expert_id}_{node_id}``
    (e.g. ``expert_01_c001``) or ``{expert_id}_{node_id}:evidence_0``.
    This function strips those suffixes so that synthesis output only
    contains canonical expert IDs.
    """
    valid_ids = {
        getattr(r, "expert_id", getattr(r, "response_id", ""))
        for r in responses
    }
    if not valid_ids:
        return synthesis

    # Build node→sources lookup from graph for fallback resolution
    node_sources: dict[str, tuple[str, ...]] = {}
    if graph:
        for node in graph.nodes:
            node_sources[node.node_id] = node.sources

    # Sort longest-first so 'expert_01' doesn't match before 'expert_010'
    sorted_ids = sorted(valid_ids, key=len, reverse=True)

    def _normalise(source_id: str) -> str:
        # Strip :evidence_N (or similar) suffix first
        bare = source_id.split(":")[0] if ":" in source_id else source_id

        # Strip 'new_' prefix (graph denoiser generates new_{node_id})
        if bare.startswith("new_"):
            bare = bare[4:]

        # Try matching against known expert IDs
        for eid in sorted_ids:
            if bare == eid:
                return eid
            if bare.startswith(eid + "_") or bare.startswith(eid + ":"):
                return eid

        # Also try original source_id without stripping (backward compat)
        for eid in sorted_ids:
            if source_id == eid:
                return eid
            if source_id.startswith(eid + "_") or source_id.startswith(eid + ":"):
                return eid

        # Fallback: resolve via graph node provenance
        # Try the original source_id, then stripped variants
        for candidate in dict.fromkeys([source_id, source_id.split(":")[0], bare, f"new_{bare}"]):
            if candidate in node_sources:
                expert_sources = [s for s in node_sources[candidate] if s in valid_ids]
                if expert_sources:
                    return expert_sources[0]

        return source_id

    def _dedup_sources(sources: tuple[SourceReference, ...]) -> tuple[SourceReference, ...]:
        # NOTE: Uses exact (source_id, quote) match intentionally — called after
        # _normalise() has already resolved compound graph-node IDs to base expert
        # IDs.  No case/whitespace normalisation needed at this stage since quotes
        # come from a single upstream source (the LLM synthesis), not merged across
        # multiple candidates.  See deduplicate_sources() in domain/utils.py for
        # the normalising variant used during multi-candidate merge paths.
        seen: set[tuple[str, str]] = set()
        result: list[SourceReference] = []
        for s in sources:
            key = (s.source_id, s.quote)
            if key not in seen:
                seen.add(key)
                result.append(s)
        return tuple(result)

    new_claims = []
    for claim in synthesis.claims:
        new_sources = tuple(replace(s, source_id=_normalise(s.source_id)) for s in claim.sources)
        new_sources = _dedup_sources(new_sources)
        new_claims.append(replace(claim, sources=new_sources))

    # Also normalise areas_of_agreement and areas_of_disagreement source_ids
    new_agreements = []
    for area in synthesis.areas_of_agreement:
        if hasattr(area, 'sources') and area.sources:
            new_src = tuple(replace(s, source_id=_normalise(s.source_id)) for s in area.sources)
            new_src = _dedup_sources(new_src)
            new_agreements.append(replace(area, sources=new_src))
        else:
            new_agreements.append(area)

    new_disagreements = []
    for area in synthesis.areas_of_disagreement:
        if hasattr(area, 'sources') and area.sources:
            new_src = tuple(replace(s, source_id=_normalise(s.source_id)) for s in area.sources)
            new_src = _dedup_sources(new_src)
            new_disagreements.append(replace(area, sources=new_src))
        else:
            new_disagreements.append(area)

    return replace(
        synthesis,
        claims=tuple(new_claims),
        areas_of_agreement=tuple(new_agreements),
        areas_of_disagreement=tuple(new_disagreements),
    )


def _verify_synthesis_quotes(
    synthesis: Synthesis,
    responses: Sequence[ExpertResponse],
) -> Synthesis:
    """Verify all source quotes in synthesis claims against expert responses.

    Returns a new Synthesis with updated verification_status, match_score,
    and matched_text fields on each SourceReference.
    """
    # Build source_id -> response text map
    response_map: dict[str, str] = {}
    for r in responses:
        rid = getattr(r, "expert_id", getattr(r, "response_id", ""))
        response_map[rid] = get_response_text(r)

    new_claims: list[Claim] = []
    for claim in synthesis.claims:
        new_sources: list[SourceReference] = []
        for ref in claim.sources:
            source_text = response_map.get(ref.source_id, "")
            if ref.source_id in ("system", "system_resolution") or not source_text:
                new_sources.append(ref)
                continue

            result = verify_quote(ref.quote, source_text)
            new_sources.append(SourceReference(
                source_id=ref.source_id,
                quote=ref.quote,
                confidence=ref.confidence,
                verification_status=result.status,
                match_score=result.match_score,
                matched_text=result.matched_text,
            ))

        new_claims.append(replace(claim, sources=tuple(new_sources)))

    return replace(synthesis, claims=tuple(new_claims))


def _build_verification_summary(synthesis: Synthesis) -> VerificationSummary:
    """Build a VerificationSummary by counting verification statuses across all claims."""
    total = 0
    verified = 0
    near_match = 0
    failed = 0
    absent = 0
    for claim in synthesis.claims:
        for ref in claim.sources:
            status = getattr(ref, 'verification_status', None)
            if status is None or ref.source_id in ('system', 'system_resolution'):
                continue
            total += 1
            if status == 'verified':
                verified += 1
            elif status == 'paraphrased':
                near_match += 1
            elif status == 'failed':
                failed += 1
            elif status == 'absent':
                absent += 1
    return VerificationSummary(
        total_quotes=total,
        verified_count=verified,
        near_match_count=near_match,
        failed_count=failed,
        absent_count=absent,
    )

def _compute_agreement_level(corroboration_count: int | None, panel_size: int | None) -> str | None:
    """Deterministic agreement level from corroboration ratio. Returns None if inputs missing."""
    if corroboration_count is None or panel_size is None or panel_size <= 0:
        return None
    ratio = corroboration_count / panel_size
    if ratio >= 0.75:
        return "consensus"
    elif ratio >= 0.50:
        return "majority"
    elif ratio >= 0.15:
        return "divided"
    else:
        return "minority"


def _compute_minority_reports(
    synthesis: Synthesis,
    graph: ArgumentationGraph,
    responses: Sequence[ExpertResponse],
) -> Synthesis:
    """Identify experts not represented in synthesis and build minority reports from graph.

    Mechanically compares experts referenced in synthesis claims against all input
    experts. For each missing expert, extracts their positions from graph nodes
    where they are a source. Zero LLM calls.
    """
    all_experts = {
        getattr(r, "expert_id", getattr(r, "response_id", ""))
        for r in responses
    }

    # Experts already covered in claims
    covered = {
        s.source_id for c in synthesis.claims for s in c.sources
        if s.source_id not in ("system", "system_resolution")
    }
    # Also covered if already in existing minority reports
    for mr in synthesis.minority_reports:
        covered.update(mr.expert_ids)

    missing = all_experts - covered
    if not missing:
        return synthesis

    # Build a map: expert_id → list of graph node texts (claims only)
    expert_positions: dict[str, list[str]] = {eid: [] for eid in missing}
    for node in graph.nodes:
        if node.node_type != "claim":
            continue
        for src_id in node.sources:
            if src_id in expert_positions:
                expert_positions[src_id].append(node.text)

    # Build MinorityReport for each missing expert with graph-derived positions
    # Deduplicate: collect all expert_ids already in existing reports
    existing_expert_ids: set[str] = set()
    for mr in synthesis.minority_reports:
        existing_expert_ids.update(mr.expert_ids)
    missing -= existing_expert_ids  # Remove any that already have reports

    new_reports: list[MinorityReport] = list(synthesis.minority_reports)
    for expert_id in sorted(missing):
        positions = expert_positions.get(expert_id, [])
        if positions:
            # Concatenate positions (take up to 5 to avoid bloat)
            position_text = " | ".join(positions[:5])
            if len(positions) > 5:
                position_text += f" | ... (+{len(positions) - 5} more)"
        else:
            position_text = "(no claim nodes found in graph)"

        new_reports.append(MinorityReport(
            expert_ids=(expert_id,),
            position=position_text,
            reasoning="Position not adopted into majority synthesis.",
        ))

    # Final dedup: keep first report per expert_id (LLM-generated preferred over mechanical)
    # Only skip if ALL experts in a report are already covered — preserves multi-expert reports
    # that introduce at least one new expert
    seen_experts: set[str] = set()
    deduped_reports: list[MinorityReport] = []
    for mr in new_reports:
        report_experts = set(mr.expert_ids)
        if report_experts.issubset(seen_experts):
            continue
        seen_experts.update(mr.expert_ids)
        deduped_reports.append(mr)

    logger.info(
        "Minority reports: %d expert(s) not in synthesis claims, %d reports total (%d deduped)",
        len(missing), len(deduped_reports), len(new_reports) - len(deduped_reports),
    )

    return replace(synthesis, minority_reports=tuple(deduped_reports))


def _text_similarity(a: str, b: str) -> float:
    """Compute text similarity ratio between two strings (0.0–1.0).

    Uses SequenceMatcher ratio (>=0.75) AND Jaccard word overlap (>=0.3)
    to prevent thematic matches from inflating corroboration counts.
    """
    a_clean, b_clean = a.lower().strip(), b.lower().strip()
    seq_ratio = SequenceMatcher(None, a_clean, b_clean).ratio()
    if seq_ratio < 0.75:
        return 0.0
    # Jaccard on word sets as secondary filter
    words_a = set(a_clean.split())
    words_b = set(b_clean.split())
    if not words_a or not words_b:
        return seq_ratio
    jaccard = len(words_a & words_b) / len(words_a | words_b)
    if jaccard < 0.3:
        return 0.0
    return seq_ratio



def _compute_dissent_minority_reports(
    synthesis: Synthesis,
    responses: Sequence[ExpertResponse],
    graph: ArgumentationGraph | None,
) -> Synthesis:
    """Generate minority reports for claims with agreement_level='minority'.

    Unlike _compute_minority_reports() which checks for missing experts,
    this checks for minority-position claims and extracts the dissenting
    expert positions.
    """
    minority_claims = [c for c in synthesis.claims if c.agreement_level == "minority"]
    if not minority_claims:
        return synthesis

    existing_expert_ids = {eid for mr in synthesis.minority_reports for eid in mr.expert_ids}
    new_reports = list(synthesis.minority_reports)

    for claim in minority_claims:
        # Get expert IDs from this claim's sources
        expert_ids = sorted({
            s.source_id for s in claim.sources
            if s.source_id not in ("system", "system_resolution")
        })
        # Skip if already covered by existing minority reports
        if set(expert_ids) <= existing_expert_ids:
            continue

        # Build position text from claim + sources
        position = claim.text
        reasoning = f"Claim supported by {len(expert_ids)}/{claim.panel_size} experts ({claim.corroboration_count} corroborations). "
        if claim.counterarguments:
            reasoning += f"Counterarguments: {'; '.join(claim.counterarguments[:3])}"

        new_reports.append(MinorityReport(
            expert_ids=tuple(expert_ids),
            position=position,
            reasoning=reasoning,
        ))
        existing_expert_ids.update(expert_ids)

    return replace(synthesis, minority_reports=tuple(new_reports))


async def _post_process_synthesis(
    synthesis: Synthesis,
    responses: Sequence[ExpertResponse],
    graph: ArgumentationGraph,
    *,
    context: "SynthesisContext",
    llm_client: LLMClient,
    quote_resolve_template: Path,
    revision_template: Path,
    revision_partials_dir: Path | None = None,
    cost_tracker: CostTracker | None = None,
    graph_context: str | None = None,
) -> Synthesis:
    """Shared post-processing pipeline for TTD and Committee strategies.

    Unified order:
    1. Normalise source IDs (graph node IDs → expert IDs)
    2. Enrich panel_size on claims
    3. Quote resolution (dimensional confinement)
    4. Quote verification against original responses
    5. Expert coverage gate → optional revision pass → re-verify
    6. Citation extraction (URLs, DOIs, bracketed refs)
    7. Minority reports from graph
    """
    from consensus.resolution.quote_resolver import QuoteResolver
    from consensus.summarise.committee.aggregation import check_expert_coverage, run_revision

    panel_size = len(responses)

    # 1. Normalise source IDs
    synthesis = _normalise_source_ids(synthesis, responses, graph=graph)

    # 2. Panel size enrichment
    synthesis = replace(synthesis, claims=tuple(
        replace(c, panel_size=panel_size) for c in synthesis.claims
    ))

    # 2b. Deterministic agreement_level from corroboration ratio
    enriched_claims = []
    for c in synthesis.claims:
        level = _compute_agreement_level(c.corroboration_count, c.panel_size)
        if level is not None:
            enriched_claims.append(replace(c, agreement_level=level))
        else:
            enriched_claims.append(c)  # preserve LLM label if data missing
    synthesis = replace(synthesis, claims=tuple(enriched_claims))

    # 3. Quote resolution
    logger.info("Post-processing: quote resolution via dimensional confinement")
    quote_renderer = PromptRenderer(quote_resolve_template)
    resolver = QuoteResolver(llm_client=llm_client, prompt_renderer=quote_renderer)
    synthesis = await resolver.resolve(synthesis, responses)

    # 4. Quote verification
    synthesis = _verify_synthesis_quotes(synthesis, responses)
    verified_count = sum(
        1 for c in synthesis.claims for s in c.sources
        if s.verification_status in ("verified", "paraphrased")
    )
    total_quotes = sum(len(c.sources) for c in synthesis.claims)
    logger.info(
        "Quote verification: %d/%d quotes verified or paraphrased",
        verified_count, total_quotes,
    )

    # 5. Expert coverage gate
    coverage, missing = check_expert_coverage(synthesis, responses)
    logger.info(
        "Expert coverage: %.0f%% (%d/%d), missing: %s",
        coverage * 100, len(responses) - len(missing),
        len(responses), sorted(missing) if missing else "none",
    )

    if missing:
        if revision_template.exists():
            logger.info("Triggering revision pass for %d missing expert(s)", len(missing))
            renderer_rev = PromptRenderer(revision_template, partials_dir=revision_partials_dir)
            synthesis = await run_revision(
                llm_client=llm_client,
                prompt_renderer=renderer_rev,
                synthesis=synthesis,
                missing_expert_ids=missing,
                responses=responses,
                context=context,
                cost_tracker=cost_tracker,
                panel_size=panel_size,
                graph_context=graph_context,
            )
            coverage2, missing2 = check_expert_coverage(synthesis, responses)
            logger.info(
                "Post-revision coverage: %.0f%% (%d/%d), still missing: %s",
                coverage2 * 100, len(responses) - len(missing2),
                len(responses), sorted(missing2) if missing2 else "none",
            )
            # Re-verify quotes after revision
            synthesis = _verify_synthesis_quotes(synthesis, responses)
        else:
            logger.warning("Revision template not found at %s — skipping", revision_template)

    # 6. Citation extraction
    synthesis = _enrich_citations(synthesis)

    # 7. Minority reports
    synthesis = _compute_minority_reports(synthesis, graph, responses)

    # 8. Dissent-based minority reports (for minority-agreement claims)
    synthesis = _compute_dissent_minority_reports(synthesis, responses, graph)

    return synthesis


@runtime_checkable
class SynthesisContext(Protocol):
    """Protocol matching PipelineContext attributes needed by strategies."""
    study_id: str
    round_id: str
    question_id: str
    question_text: str
    code_version: str
    force_restart: bool
@runtime_checkable
class SynthesisStrategy(Protocol):
    """Protocol for synthesis strategies."""

    async def run(
        self,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
    ) -> PipelineResult:
        """Run the synthesis strategy.

        Args:
            context: Context with study/question info.
            responses: Expert responses to synthesise.

        Returns:
            PipelineResult containing synthesis and optionally a graph.
        """
        ...
class DiffusionStrategy:
    """The standard Test-Time Diffusion (TTD) strategy.
    
    Orchestrates the full synthesis process:
    1. Graph extraction: Use TTD to extract argumentation graph
    2. Synthesis generation: Use TTD to generate synthesis from graph
    3. Narrative generation: Use TTD to generate narrative

    Supports optional semantic retrieval via Jina embeddings for improved
    retrieval quality over the default keyword-based approach.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        prompts_dir: Path,
        ttd_config: TTDConfig,
        artefacts_dir: Path,
        embedding_config: EmbeddingConfig | None = None,
    ) -> None:
        """Initialize the diffusion strategy.

        Args:
            llm_client: Client for LLM calls.
            prompts_dir: Base directory for prompts.
            ttd_config: Configuration for TTD.
            artefacts_dir: Directory for output artefacts.
            embedding_config: Optional embedding config for semantic retrieval.
                If provided with a valid Jina API key, uses SemanticRetriever.
                Otherwise falls back to keyword-based HybridRetriever.
        """
        self._llm_client = llm_client
        self._prompts_dir = prompts_dir
        self._ttd_config = ttd_config
        self._artefacts_dir = artefacts_dir
        self._embedding_config = embedding_config

        # Initialize embedding client if config provided
        self._embedding_client = None
        if embedding_config and embedding_config.jina_api_key:
            try:
                from consensus.llm.embedding import JinaEmbeddingClient
                self._embedding_client = JinaEmbeddingClient(embedding_config)
                logger.info("Semantic retrieval enabled (Jina embeddings)")
            except Exception as e:
                logger.warning("Failed to initialize embedding client: %s", e)
                logger.warning("Falling back to keyword-based retrieval")

    async def run(
        self,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
    ) -> PipelineResult:
        logger.info(
            "Starting DiffusionStrategy run. Study=%s, Round=%s, Question=%s",
            context.study_id,
            context.round_id,
            context.question_id,
        )

        # Initialize cost tracker for the full pipeline run
        model_name = getattr(getattr(self._llm_client, "_config", None), "model", "")
        self._cost_tracker = CostTracker(model_name=model_name)

        # Wire cost tracker into LLM client for automatic call recording
        if hasattr(self._llm_client, '_cost_tracker'):
            self._llm_client._cost_tracker = self._cost_tracker

        # Initialize checkpoint manager
        checkpoint_manager = CheckpointManager(
            base_dir=self._artefacts_dir / ".checkpoints",
            context=context, # type: ignore[arg-type] # Protocol vs Concrete
            force_restart=context.force_restart,
        )

        # Stage 1: Extract argumentation graph via TTD
        logger.info("Stage 1: Argumentation graph extraction")
        # Ensure we await the coroutine returned by _extract_graph
        graph = await self._extract_graph(context, responses, checkpoint_manager)
        
        # Verify graph is not a coroutine (debugging aid for user's issue)
        if hasattr(graph, '__await__'):
            logger.error("FATAL: _extract_graph returned a coroutine!")
            # This should be unreachable if await works, but helps diagnose partial awaits
            graph = await graph # type: ignore

        # Belt-and-suspenders: re-verify graph quotes after extraction+denoise
        #   The patch-based resolver preserves verification status, but full-regen
        #   fallback or merge may have lost it. Re-verify to be safe.
        graph, _post_extract_verification = verify_graph_quotes(graph, responses)
        logger.info("Graph extraction complete. Nodes=%d, Edges=%d", len(graph.nodes), len(graph.edges))

        # Fill in context fields
        graph = ArgumentationGraph(
            schema_version=graph.schema_version,
            study_id=context.study_id,
            round_id=context.round_id,
            question_id=context.question_id,
            generated_at=graph.generated_at,
            model=graph.model,
            prompt_version=graph.prompt_version,
            code_version=context.code_version,
            nodes=graph.nodes,
            edges=graph.edges,
        )

        # Stage 2: Generate synthesis via TTD (using graph for retrieval)
        logger.info("Stage 2: Generating synthesis from graph")
        synthesis = await self._generate_synthesis(context, responses, graph, checkpoint_manager)
        logger.info(
            "Synthesis generation complete. Claims=%d, Agreements=%d, Disagreements=%d",
            len(synthesis.claims),
            len(synthesis.areas_of_agreement),
            len(synthesis.areas_of_disagreement),
        )

        # Shared post-processing: normalise → panel_size → quote resolve →
        # verify → coverage/revision → citations → minority reports
        logger.info("Stage 2.5: Post-processing synthesis")

        # Build graph context for revision (TTD-specific: enrich with graph node positions)
        def _build_graph_context(missing_ids: set[str]) -> str | None:
            graph_lines: list[str] = []
            for eid in sorted(missing_ids):
                expert_claims = [
                    n.text for n in graph.nodes
                    if n.node_type == "claim" and eid in n.sources
                ]
                if expert_claims:
                    graph_lines.append(f"**{eid}** contributed these positions:")
                    for i, ct in enumerate(expert_claims, 1):
                        graph_lines.append(f"  {i}. {ct}")
                else:
                    graph_lines.append(f"**{eid}**: (no claim nodes found in graph)")
            return "\n".join(graph_lines) if graph_lines else None

        # Pre-compute graph context for all experts (revision will filter to missing)
        from consensus.summarise.committee.aggregation import check_expert_coverage as _cov_check
        _, pre_missing = _cov_check(synthesis, responses)
        graph_context_str = _build_graph_context(pre_missing) if pre_missing else None

        synthesis = await _post_process_synthesis(
            synthesis, responses, graph,
            context=context,
            llm_client=self._llm_client,
            quote_resolve_template=self._prompts_dir / "synthesis" / "quote_resolve.mustache",
            revision_template=self._prompts_dir / "committee" / "aggregator_revision.mustache",
            cost_tracker=self._cost_tracker,
            graph_context=graph_context_str,
        )

        # Stage 3: Generate narrative via TTD
        logger.info("Stage 3: Generating narrative from synthesis")
        narrative = await self._generate_narrative_ttd(context, synthesis, responses, checkpoint_manager)
        logger.info("Narrative generation complete. Length=%d", len(narrative))

        # Parse narrative into statements with provenance tracking
        narrative_statements, provenance = parse_narrative_to_statements(narrative, synthesis)
        logger.info(
            "Provenance: %d/%d statements cited, %d invalid refs",
            provenance.cited_count, provenance.total_statements,
            len(provenance.invalid_citations),
        )

        # Sanitise hallucinated citations from narrative
        if provenance.invalid_citations:
            narrative, narrative_statements = sanitise_narrative(
                narrative, narrative_statements, provenance.invalid_citations,
            )
            logger.info(
                "Sanitised %d hallucinated citation(s) from narrative",
                len(provenance.invalid_citations),
            )

        # Fill in context fields and narrative
        synthesis = replace(
            synthesis,
            study_id=context.study_id,
            round_id=context.round_id,
            question_id=context.question_id,
            code_version=context.code_version,
            narrative=narrative,
            narrative_statements=narrative_statements,
        )

        # Log cost summary
        cost_summary = self._cost_tracker.summary() if self._cost_tracker else None
        if cost_summary:
            logger.info(
                "Pipeline cost: %d calls, %d input tokens, %d output tokens",
                cost_summary["total_calls"],
                cost_summary["total_input_tokens"],
                cost_summary["total_output_tokens"],
            )

        verification_summary = _build_verification_summary(synthesis)
        provenance_summary = ProvenanceSummary(
            total_statements=provenance.total_statements,
            cited_count=provenance.cited_count,
            uncited_count=provenance.uncited_count,
            invalid_citations=provenance.invalid_citations,
        )

        return PipelineResult(
            graph=graph,
            synthesis=synthesis,
            cost_summary=cost_summary,
            verification_summary=verification_summary,
            provenance_summary=provenance_summary,
        )

    async def _extract_graph(
        self,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
        checkpoint_manager: CheckpointManager | None = None,
    ) -> ArgumentationGraph:
        """Extract argumentation graph using TTD."""
        # Note: renderer is used to locate template directory; actual templates loaded internally
        graph_renderer = PromptRenderer(self._prompts_dir / "graph" / "extraction_single.mustache")
        
        draft_generator = GraphDraftGenerator(
            llm_client=self._llm_client,
            prompt_renderer=graph_renderer,
            code_version=context.code_version,
        )
        denoiser = GraphDenoiser(
            llm_client=self._llm_client,
            prompt_renderer=graph_renderer,
            incremental_resolve=self._ttd_config.incremental_resolve,
        )

        # Use semantic retrieval if embedding client available
        retriever: ResponseOnlyRetriever | SemanticRetriever
        if self._embedding_client is not None:
            retriever = SemanticRetriever(self._embedding_client)
            # Index responses for retrieval during graph extraction
            await retriever.index_responses(responses)
            logger.info("Indexed %d responses for semantic retrieval", len(responses))
        else:
            retriever = ResponseOnlyRetriever()

        merger = GraphMerger()

        from consensus.diffusion.fitness import LLMFitnessEvaluator, GraphFitnessEvaluation
        
        dimensions = GRAPH_FITNESS_DIMENSIONS
        
        fitness_renderers = {
            dim: PromptRenderer(self._prompts_dir / "graph" / "fitness_evaluation" / f"{dim}.mustache")
            for dim in dimensions
        }
        
        fitness_evaluator = LLMFitnessEvaluator(
            llm_client=self._llm_client,
            dimension_prompt_renderers=fitness_renderers,
            dimensions=dimensions,
            evaluation_class=GraphFitnessEvaluation,
        )

        ttd: TTDRunner[ArgumentationGraph] = TTDRunner(
            draft_generator=draft_generator,
            gap_identifier=denoiser,
            gap_resolver=denoiser,
            retriever=retriever,
            merger=merger,
            config=self._ttd_config,
            fitness_evaluator=fitness_evaluator,
            cost_tracker=getattr(self, "_cost_tracker", None),
        )

        return await ttd.run(
            question=context.question_text,
            responses=responses,
            graph=None,
            checkpoint_manager=checkpoint_manager,
            stage="graph_extraction",
            artefact_type="graph",
        )

    async def _generate_synthesis(
        self,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
        graph: ArgumentationGraph,
        checkpoint_manager: CheckpointManager | None = None,
    ) -> Synthesis:
        """Generate synthesis using TTD with graph for retrieval."""
        # Note: renderer is used to locate template directory; actual templates loaded internally
        synthesis_renderer = PromptRenderer(self._prompts_dir / "synthesis" / "draft.mustache")

        draft_generator = SynthesisDraftGenerator(
            llm_client=self._llm_client,
            prompt_renderer=synthesis_renderer,
            code_version=context.code_version,
            graph=graph if self._ttd_config.use_graph_draft else None,
            use_graph_draft=self._ttd_config.use_graph_draft,
        )
        denoiser = SynthesisDenoiser(
            llm_client=self._llm_client,
            prompt_renderer=synthesis_renderer,
            incremental_resolve=self._ttd_config.incremental_resolve,
        )

        # Use semantic retrieval if embedding client available
        retriever: HybridRetriever | SemanticRetriever
        if self._embedding_client is not None:
            retriever = SemanticRetriever(self._embedding_client)
            # Index both responses and graph for synthesis stage
            await retriever.index_responses(responses)
            await retriever.index_graph(graph)
            logger.info(
                "Indexed %d responses and %d graph nodes for semantic retrieval",
                len(responses),
                len(graph.nodes),
            )
        else:
            retriever = HybridRetriever()

        merger = SynthesisMerger()

        from consensus.diffusion.fitness import LLMFitnessEvaluator, SynthesisFitnessEvaluation
        
        dimensions = SYNTHESIS_FITNESS_DIMENSIONS
        
        fitness_renderers = {
            dim: PromptRenderer(self._prompts_dir / "synthesis" / "fitness_evaluation" / f"{dim}.mustache")
            for dim in dimensions
        }
        
        fitness_evaluator = LLMFitnessEvaluator(
            llm_client=self._llm_client,
            dimension_prompt_renderers=fitness_renderers,
            dimensions=dimensions,
            evaluation_class=SynthesisFitnessEvaluation,
        )

        ttd: TTDRunner[Synthesis] = TTDRunner(
            draft_generator=draft_generator,
            gap_identifier=denoiser,
            gap_resolver=denoiser,
            retriever=retriever,
            merger=merger,
            config=self._ttd_config,
            fitness_evaluator=fitness_evaluator,
            cost_tracker=getattr(self, "_cost_tracker", None),
        )

        return await ttd.run(
            question=context.question_text,
            responses=responses,
            graph=graph,
            checkpoint_manager=checkpoint_manager,
            stage="synthesis_generation",
            artefact_type="synthesis",
        )

    async def _generate_narrative_ttd(
        self,
        context: SynthesisContext,
        synthesis: Synthesis,
        responses: Sequence[ExpertResponse],
        checkpoint_manager: CheckpointManager | None = None,
    ) -> str:
        """Generate narrative using TTD with synthesis as context."""
        narrative_renderer = PromptRenderer(self._prompts_dir / "narrative" / "draft.mustache")

        draft_generator = NarrativeDraftGenerator(
            llm_client=self._llm_client,
            prompt_renderer=narrative_renderer,
        )
        denoiser = NarrativeDenoiser(
            llm_client=self._llm_client,
            prompt_renderer=narrative_renderer,
            context_synthesis=synthesis,
        )
        # Use semantic retrieval if embedding client available (matching graph/synthesis pattern)
        if self._embedding_client is not None:
            retriever: ResponseOnlyRetriever | SemanticRetriever = SemanticRetriever(self._embedding_client)
            # Index expert responses for narrative retrieval
            await retriever.index_responses(responses)
            logger.info("Indexed %d responses for narrative semantic retrieval", len(responses))
        else:
            retriever = ResponseOnlyRetriever()
        
        merger = NarrativeMerger(
            llm_client=self._llm_client,
            prompt_renderer=narrative_renderer,
            context_synthesis=synthesis,
        )

        from consensus.diffusion.fitness import LLMFitnessEvaluator, SynthesisFitnessEvaluation
        
        dimensions = NARRATIVE_FITNESS_DIMENSIONS
        
        fitness_renderers = {
            dim: PromptRenderer(self._prompts_dir / "narrative" / "fitness_evaluation" / f"{dim}.mustache")
            for dim in dimensions
        }
        
        fitness_evaluator = LLMFitnessEvaluator(
            llm_client=self._llm_client,
            dimension_prompt_renderers=fitness_renderers,
            dimensions=dimensions,
            evaluation_class=SynthesisFitnessEvaluation,
        )

        ttd: TTDRunner[str] = TTDRunner(
            draft_generator=draft_generator,
            gap_identifier=denoiser,
            gap_resolver=denoiser,
            retriever=retriever,
            merger=merger,
            config=self._ttd_config,
            fitness_evaluator=fitness_evaluator,
            cost_tracker=getattr(self, "_cost_tracker", None),
        )

        return await ttd.run(
            question=context.question_text,
            responses=[synthesis], # type: ignore[list-item]
            graph=None,
            checkpoint_manager=checkpoint_manager,
            stage="narrative_generation",
            artefact_type="narrative",
        )
class SinglePromptStrategy:
    """Baseline strategy using a single LLM prompt."""

    def __init__(
        self,
        llm_client: LLMClient,
        prompts_dir: Path,
    ) -> None:
        self._llm_client = llm_client
        # The caller (pipeline.py) should ensure prompts_dir is the root or correct base.
        # For SinglePrompt, we expect prompts_dir to allow reaching summarise/v1/main.mustache.
        self._renderer = PromptRenderer(prompts_dir / "summarise" / "v1" / "main.mustache")

    async def run(
        self,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
    ) -> PipelineResult:
        logger.info("Running SinglePromptStrategy")
        
        prompt = self._renderer.render(
            question=context.question_text,
            responses=format_expert_responses(list(responses)),
            response_count=len(responses),
        )

        llm_response = await self._llm_client.a_generate(prompt)
        
        try:
            xml_content = extract_xml_block(llm_response.content)
            root = parse_xml(xml_content)
            
            synthesis = self._parse_synthesis_xml(root, context, llm_response.model)
            graph = self._create_empty_graph(context, llm_response.model)
            
            # Verify synthesis quotes
            synthesis = _verify_synthesis_quotes(synthesis, responses)
            return PipelineResult(graph=graph, synthesis=synthesis)
            
        except Exception as e:
            logger.error("Failed to parse single prompt response: %s", e)
            logger.debug("Raw response: %s", llm_response.content)
            raise ValueError(f"Single prompt strategy failed to produce valid output: {e}") from e

    def _create_empty_graph(self, context: SynthesisContext, model: str) -> ArgumentationGraph:
        now = datetime.now(timezone.utc)
        return ArgumentationGraph(
            schema_version=SCHEMA_VERSION,
            study_id=context.study_id,
            round_id=context.round_id,
            question_id=context.question_id,
            generated_at=now,
            model=model,
            prompt_version=self._renderer.version,
            code_version=context.code_version,
            nodes=(),
            edges=(),
        )

    def _parse_synthesis_xml(self, root: Any, context: SynthesisContext, model: str) -> Synthesis:
        def get_text(elem: Any, default: str = "") -> str:
            if elem is not None and elem.text:
                return elem.text.strip()
            return default

        narrative = get_text(root.find("narrative"))
        
        claims = []
        for claim_elem in root.findall(".//claim"):
            sources = []
            for src in claim_elem.findall(".//source"):
                sources.append(SourceReference(
                    source_id=src.get("id", "unknown"),
                    quote=get_text(src)
                ))
            
            counterarguments = []
            for ca in claim_elem.findall(".//counterargument"):
                counterarguments.append(get_text(ca))

            claims.append(Claim(
                claim_id=claim_elem.get("id", "unknown"),
                text=get_text(claim_elem.find("text")),
                sources=tuple(sources),
                agreement_level=get_text(claim_elem.find("agreement_level"), "divided"), # type: ignore
                counterarguments=tuple(counterarguments)
            ))

        areas_agreement = [get_text(a) for a in root.findall(".//areas_of_agreement/area")]
        areas_disagreement = [get_text(a) for a in root.findall(".//areas_of_disagreement/area")]
        uncertainties = [get_text(u) for u in root.findall(".//uncertainties/uncertainty")]

        return Synthesis(
            schema_version=SCHEMA_VERSION,
            study_id=context.study_id,
            round_id=context.round_id,
            question_id=context.question_id,
            generated_at=datetime.now(timezone.utc),
            model=model,
            prompt_version=self._renderer.version,
            code_version=context.code_version,
            claims=tuple(claims),
            areas_of_agreement=tuple(areas_agreement),
            areas_of_disagreement=tuple(areas_disagreement),
            uncertainties=tuple(uncertainties),
            narrative=narrative,
        )
class CommitteeStrategy:
    """Deliberative multi-agent synthesis via dimensional confinement.

    Three rounds: independent analysis → cross-review → aggregation.
    Agents are confined to quality dimensions (faithfulness, completeness, tension)
    with binding negative constraints to prevent echo-chamber convergence.
    """

    _GRAPH_EXTRACTION_TIMEOUT: int = 300  # seconds; raised from 120 for N≥50

    def __init__(
        self,
        llm_client: LLMClient,
        prompts_dir: Path,
        artefacts_dir: Path,
        num_agents: int = 5,
        max_claims_per_agent: int = 12,
        cost_tracker: CostTracker | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        n_runs: int = 3,
        merge_best: bool = False,
        extract_graph: bool = True,
        two_pass: bool = False,
    ) -> None:
        self._llm_client = llm_client
        self._prompts_dir = prompts_dir
        self._artefacts_dir = artefacts_dir
        self._num_agents = num_agents
        self._max_claims_per_agent = max_claims_per_agent
        self._cost_tracker = cost_tracker
        self._checkpoint_manager = checkpoint_manager
        self._n_runs = n_runs
        self._merge_best = merge_best
        self._extract_graph_enabled = extract_graph
        self._two_pass = two_pass

    def _save_deliberation_per_persona(
        self,
        deliberation: "DeliberationRecord",
        context: SynthesisContext,
    ) -> None:
        """Save per-persona R1 claims and R2 reviews as YAML for Möbius decomposition."""
        from consensus.summarise.committee.models import (
            claim_to_dict,
            review_to_dict,
            DeliberationRecord,
        )
        from consensus.io.yaml_io import save_yaml

        out_dir = self._artefacts_dir / "committee_personas"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Round 1 per-persona
        for agent_name, claims in deliberation.round_1_claims.items():
            data = {
                "persona": agent_name,
                "round": 1,
                "num_claims": len(claims),
                "claims": [claim_to_dict(c) for c in claims],
            }
            save_yaml(data, out_dir / f"r1_{agent_name}.yaml")

        # Round 2 per-persona
        for agent_name, reviews in deliberation.round_2_reviews.items():
            if not reviews:
                continue
            data = {
                "persona": agent_name,
                "round": 2,
                "num_reviews": len(reviews),
                "reviews": [review_to_dict(r) for r in reviews],
            }
            save_yaml(data, out_dir / f"r2_{agent_name}.yaml")

        logger.info(
            "Saved per-persona deliberation to %s (%d R1, %d R2 files)",
            out_dir,
            len(deliberation.round_1_claims),
            sum(1 for r in deliberation.round_2_reviews.values() if r),
        )

    async def run(
        self,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
    ) -> PipelineResult:
        # Best-of-N ensemble dispatch
        if self._n_runs > 1:
            from consensus.summarise.committee.ensemble import run_best_of_n
            return await run_best_of_n(
                strategy=self,
                context=context,
                responses=responses,
                n=self._n_runs,
                merge=self._merge_best,
            )

        return await self._run_single(context, responses)

    async def _run_single(
        self,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
    ) -> PipelineResult:
        """Run a single committee pipeline (no ensemble dispatch)."""
        from consensus.summarise.committee.models import (
            AgentClaim,
            DeliberationRecord,
        )
        from consensus.summarise.committee.orchestrator import RoundOrchestrator
        from consensus.summarise.committee.personas import get_personas

        logger.info(
            "Starting CommitteeStrategy run. Study=%s, Round=%s, Question=%s",
            context.study_id, context.round_id, context.question_id,
        )

        # Initialise cost tracker
        model_name = getattr(getattr(self._llm_client, "_config", None), "model", "")
        cost_tracker = self._cost_tracker or CostTracker(model_name=model_name)
        if hasattr(self._llm_client, '_cost_tracker'):
            self._llm_client._cost_tracker = cost_tracker

        # Build prompt renderers
        # Committee templates are at prompts/committee/ — resolve from prompts_dir
        committee_dir = self._prompts_dir / "committee"
        if not committee_dir.exists():
            # prompts_dir might be prompts/diffusion/v1; walk up to prompts/
            for parent in self._prompts_dir.parents:
                candidate = parent / "committee"
                if candidate.exists():
                    committee_dir = candidate
                    break
        partials_dir = committee_dir  # partials are _*.mustache in same dir
        renderer_r1 = PromptRenderer(committee_dir / "round1_analyst.mustache", partials_dir=partials_dir)
        renderer_r2 = PromptRenderer(committee_dir / "round2_reviewer.mustache", partials_dir=partials_dir)
        renderer_agg = PromptRenderer(committee_dir / "aggregator.mustache", partials_dir=partials_dir)

        personas = get_personas(self._num_agents)

        # Build two-pass renderers if enabled
        renderer_pass1 = None
        renderer_pass2 = None
        if self._two_pass:
            pass1_path = committee_dir / "claim_extractor.mustache"
            pass2_path = committee_dir / "claim_synthesiser.mustache"
            if pass1_path.exists() and pass2_path.exists():
                renderer_pass1 = PromptRenderer(pass1_path, partials_dir=partials_dir)
                renderer_pass2 = PromptRenderer(pass2_path, partials_dir=partials_dir)
                logger.info("Two-pass aggregation enabled with claim_extractor + claim_synthesiser templates")
            else:
                logger.warning(
                    "Two-pass aggregation requested but templates missing (pass1=%s, pass2=%s); falling back to single-pass",
                    pass1_path.exists(), pass2_path.exists(),
                )

        # Scale claims cap with panel size to ensure all experts can be cited.
        # For small panels (N<=20), the configured default (12) suffices.
        # For large panels (N=50), each agent needs >=25 slots to avoid
        # aggressive consolidation that silences individual expert voices.
        effective_max_claims = max(
            self._max_claims_per_agent,
            (len(responses) + 1) // 2,  # ~1 claim per 2 experts minimum
        )
        if effective_max_claims != self._max_claims_per_agent:
            logger.info(
                "Scaling max_claims_per_agent: %d -> %d (panel size %d)",
                self._max_claims_per_agent, effective_max_claims, len(responses),
            )

        orchestrator = RoundOrchestrator(
            llm_client=self._llm_client,
            prompt_renderer_r1=renderer_r1,
            prompt_renderer_r2=renderer_r2,
            prompt_renderer_agg=renderer_agg,
            personas=personas,
            max_claims_per_agent=effective_max_claims,
            cost_tracker=cost_tracker,
            checkpoint_manager=self._checkpoint_manager,
            two_pass=self._two_pass and renderer_pass1 is not None,
            prompt_renderer_pass1=renderer_pass1,
            prompt_renderer_pass2=renderer_pass2,
        )

        # Run graph extraction in parallel with deliberation (R1+R2).
        # Graph extraction (~8-13s) completes within R1's shadow (~20-30s).
        # After deliberation, await graph and inject summary into aggregation.
        extracted_graph: ArgumentationGraph | None = None

        if self._extract_graph_enabled:
            async def _safe_extract_graph() -> ArgumentationGraph | None:
                """Graph extraction with graceful failure."""
                try:
                    return await self._extract_graph(context, responses)
                except Exception:
                    logger.warning(
                        "Parallel graph extraction failed; will fall back to deliberation graph",
                        exc_info=True,
                    )
                    return None

            # Phase A: graph + deliberation in parallel
            graph_task = asyncio.create_task(_safe_extract_graph())
            deliberation = await orchestrator.deliberate(context, responses)

            # Phase B: await graph, inject into aggregation
            try:
                extracted_graph = await asyncio.wait_for(graph_task, timeout=self._GRAPH_EXTRACTION_TIMEOUT)
            except (asyncio.TimeoutError, Exception) as e:
                logger.warning("Graph extraction timed out or failed: %s — proceeding without graph", e)
                extracted_graph = None

            graph_summary = self._compact_graph_summary(extracted_graph) if extracted_graph else None
            if graph_summary:
                logger.info("Injecting graph summary (%d chars) into aggregation prompt", len(graph_summary))
            synthesis = await orchestrator.aggregate(
                deliberation, context, responses, graph_summary=graph_summary,
            )
        else:
            synthesis, deliberation = await orchestrator.orchestrate(context, responses)

        # --- Save per-persona deliberation outputs for Möbius decomposition ---
        self._save_deliberation_per_persona(deliberation, context)

        # --- Post-processing (shared pipeline) ---

        # Resolve graph: use extracted graph if available, else deliberation-derived
        if extracted_graph is not None:
            graph = replace(
                extracted_graph,
                study_id=context.study_id,
                round_id=context.round_id,
                question_id=context.question_id,
                code_version=context.code_version,
            )
            logger.info(
                "Using extracted graph: %d nodes, %d edges",
                len(graph.nodes), len(graph.edges),
            )
        else:
            logger.warning(
                "Graph extraction unavailable; falling back to deliberation-derived graph"
            )
            graph = self._build_graph_from_deliberation(deliberation, context, model_name)

        # Resolve quote_resolve template path (fallback chain)
        quote_resolve_path = self._prompts_dir / "synthesis" / "quote_resolve.mustache"
        if not quote_resolve_path.exists():
            quote_resolve_path = self._prompts_dir / "diffusion" / "v1" / "synthesis" / "quote_resolve.mustache"

        synthesis = await _post_process_synthesis(
            synthesis, responses, graph,
            context=context,
            llm_client=self._llm_client,
            quote_resolve_template=quote_resolve_path,
            revision_template=committee_dir / "aggregator_revision.mustache",
            revision_partials_dir=partials_dir,
            cost_tracker=cost_tracker,
        )

        # Committee-specific enrichment: corroboration counts + evidence types
        if extracted_graph is not None:
            synthesis = self._enrich_from_graph(synthesis, graph, responses)

        # 4. Narrative: parse statements + sanitise
        narrative_statements, provenance = parse_narrative_to_statements(
            synthesis.narrative, synthesis,
        )
        logger.info(
            "Provenance: %d/%d statements cited, %d invalid refs",
            provenance.cited_count, provenance.total_statements,
            len(provenance.invalid_citations),
        )

        if provenance.invalid_citations:
            narrative, narrative_statements = sanitise_narrative(
                synthesis.narrative, narrative_statements, provenance.invalid_citations,
            )
            logger.info(
                "Sanitised %d hallucinated citation(s) from narrative",
                len(provenance.invalid_citations),
            )
        else:
            narrative = synthesis.narrative

        # 5. Rebuild synthesis with narrative statements
        synthesis = replace(
            synthesis,
            study_id=context.study_id,
            round_id=context.round_id,
            question_id=context.question_id,
            code_version=context.code_version,
            narrative=narrative,
            narrative_statements=narrative_statements,
        )

        cost_summary = cost_tracker.summary()
        logger.info(
            "Committee pipeline cost: %d calls, %d input tokens, %d output tokens",
            cost_summary["total_calls"],
            cost_summary["total_input_tokens"],
            cost_summary["total_output_tokens"],
        )

        verification_summary = _build_verification_summary(synthesis)
        provenance_summary_obj = ProvenanceSummary(
            total_statements=provenance.total_statements,
            cited_count=provenance.cited_count,
            uncited_count=provenance.uncited_count,
            invalid_citations=provenance.invalid_citations,
        )

        return PipelineResult(
            graph=graph,
            synthesis=synthesis,
            cost_summary=cost_summary,
            verification_summary=verification_summary,
            provenance_summary=provenance_summary_obj,
            deliberation=deliberation,
        )

    async def _extract_graph(
        self,
        context: SynthesisContext,
        responses: Sequence[ExpertResponse],
    ) -> ArgumentationGraph:
        """Extract argumentation graph from expert responses (no TTD denoise).

        Reuses GraphDraftGenerator with n_drafts=1: extract per-expert graphs
        in parallel, merge, resolve cross-expert edges, verify quotes.
        Runs in parallel with Round 1 at zero added wall-clock cost.
        """
        # Locate extraction template
        graph_template = self._prompts_dir / "graph" / "extraction_single.mustache"
        if not graph_template.exists():
            for parent in self._prompts_dir.parents:
                candidate = parent / "graph" / "extraction_single.mustache"
                if candidate.exists():
                    graph_template = candidate
                    break

        renderer = PromptRenderer(graph_template)
        generator = GraphDraftGenerator(
            llm_client=self._llm_client,
            prompt_renderer=renderer,
            code_version=context.code_version,
        )

        # Single draft — extract + merge + resolve, no TTD denoise
        drafts = await generator.generate(
            question=context.question_text,
            responses=responses,
            n_drafts=1,
        )
        graph = drafts[0]
        logger.info(
            "Graph extraction complete (committee parallel): %d nodes, %d edges",
            len(graph.nodes), len(graph.edges),
        )

        # Coverage gate: ensure all experts represented
        represented = {s for n in graph.nodes for s in n.sources if n.node_type == "claim"}
        all_experts = {getattr(r, 'expert_id', getattr(r, 'response_id', f'expert_{i}')) for i, r in enumerate(responses)}
        missing = all_experts - represented

        if missing:
            logger.warning("Graph missing %d/%d experts: %s — re-extracting", len(missing), len(all_experts), missing)
            missing_responses = [r for r in responses if getattr(r, 'expert_id', getattr(r, 'response_id', '')) in missing]
            if missing_responses:
                supp_drafts = await generator.generate(question=context.question_text, responses=missing_responses, n_drafts=1)
                graph = generator._merge_graphs([graph, supp_drafts[0]])
                if len(responses) > 1:
                    graph = await generator._resolve_relationships(context.question_text, graph)
                graph, _ = verify_graph_quotes(graph, responses)
                logger.info("Coverage gate: re-extracted %d missing experts, now %d nodes, %d edges", len(missing), len(graph.nodes), len(graph.edges))

        return graph

    @staticmethod
    def _compact_graph_summary(graph: ArgumentationGraph) -> str | None:
        """Render extracted graph as LLM-readable text for the aggregator prompt.

        Structures output per-claim with inline text (no opaque IDs).
        Only attack edges are included — supports/refines/depends_on are noise.
        Hard cap at 80,000 characters with progressive degradation.

        Returns None if graph has no claim nodes.
        """
        _CHAR_CAP = 80_000

        claims = [n for n in graph.nodes if n.node_type == "claim"]
        if not claims:
            return None

        # Build lookup structures
        node_map: dict[str, GraphNode] = {n.node_id: n for n in graph.nodes}

        # Edge strength from annotations
        strength_map: dict[str, str] = {}
        for ann in graph.node_annotations:
            if len(ann) == 3 and ann[1] == "edge_strength":
                strength_map[ann[0]] = ann[2]

        # Only attack edges matter for aggregation
        attacks = [e for e in graph.edges if e.edge_type == "attacks"]

        # Index attacks by target claim
        attacks_on: dict[str, list[GraphEdge]] = {}
        for e in attacks:
            attacks_on.setdefault(e.to_node, []).append(e)

        def _truncate(text: str, limit: int = 80) -> str:
            return text[:limit].rstrip() + "…" if len(text) > limit else text

        def _expert_label(sources: tuple[str, ...]) -> str:
            """Turn ('expert_03', 'expert_07') into 'experts 3, 7'."""
            nums = sorted({s.split("_")[-1].lstrip("0") or "0" for s in sources})
            return f"expert{'s' if len(nums) != 1 else ''} {', '.join(nums)}"

        def _render_claims(claim_list: list[GraphNode], text_limit: int = 80) -> str:
            total_experts = len({s for c in claims for s in c.sources})
            lines = [
                f"# Argumentation Graph ({len(claims)} claims, {len(attacks)} conflicts)\n",
            ]
            for c in claim_list:
                n_sources = len(c.sources)
                label = _expert_label(c.sources) if c.sources else "unknown"
                single_flag = " ⚠ SINGLE-EXPERT" if n_sources == 1 else ""
                lines.append(
                    f"CLAIM: \"{_truncate(c.text, text_limit)}\"\n"
                    f"  Supported by: {label} ({n_sources}/{total_experts}){single_flag}"
                )
                # Inline attack edges targeting this claim
                for atk in attacks_on.get(c.node_id, []):
                    attacker = node_map.get(atk.from_node)
                    if not attacker:
                        continue
                    strength = strength_map.get(atk.edge_id, "")
                    strength_label = f" [{strength}]" if strength else ""
                    atk_label = _expert_label(attacker.sources) if attacker.sources else "unknown"
                    lines.append(
                        f"  Challenged by: {atk_label} — \"{_truncate(attacker.text, text_limit)}\"{strength_label}"
                    )
                lines.append("")  # blank separator

            return "\n".join(lines)

        # --- Progressive degradation to fit under cap ---

        # Pass 1: full render
        result = _render_claims(claims)
        if len(result) <= _CHAR_CAP:
            return result

        # Pass 2: drop weak attack edges (edges are less critical than claims)
        logger.warning(
            "Graph summary exceeds %d chars (%d); dropping weak attacks",
            _CHAR_CAP, len(result),
        )
        weak_edge_ids = {eid for eid, s in strength_map.items() if s == "weak"}
        attacks_on = {
            nid: [e for e in edges if e.edge_id not in weak_edge_ids]
            for nid, edges in attacks_on.items()
        }
        result = _render_claims(claims)
        if len(result) <= _CHAR_CAP:
            return result

        # Pass 3: aggressively truncate claim text
        logger.warning("Graph summary still over cap; truncating claim text to 40 chars")
        result = _render_claims(claims, text_limit=40)
        if len(result) <= _CHAR_CAP:
            return result

        # Final: hard truncate
        logger.warning("Graph summary hard-truncated to %d chars", _CHAR_CAP)
        return result[:_CHAR_CAP]

    def _enrich_from_graph(
        self,
        synthesis: Synthesis,
        graph: ArgumentationGraph,
        responses: Sequence[ExpertResponse],
    ) -> Synthesis:
        """Add mechanical corroboration counts and evidence type annotations from graph.

        Mechanical counts OVERWRITE LLM-reported corroboration counts.
        Text similarity threshold 0.6 (conservative — false negatives undercount).

        Note: normalisation, panel_size, citations, and minority reports are handled
        by the shared _post_process_synthesis() pipeline.
        """
        # Corroboration: match claims to graph nodes by text overlap
        new_claims: list[Claim] = []
        for claim in synthesis.claims:
            matching = [
                n for n in graph.nodes
                if n.node_type == "claim"
                and _text_similarity(claim.text, n.text) > 0.6
            ]
            if matching:
                sources = set()
                for n in matching:
                    sources.update(n.sources)
                sources.discard("system")
                sources.discard("system_resolution")
                new_claims.append(replace(
                    claim,
                    corroboration_count=len(sources),
                ))
            else:
                new_claims.append(claim)

        # Evidence type annotations: propagate from graph nodes to claims
        ev_type_map: dict[str, str] = {}
        for ann in graph.node_annotations:
            if len(ann) == 3 and ann[1] == "evidence_type":
                ev_type_map[ann[0]] = ann[2]

        claim_annotations: list[tuple[str, str, str]] = []
        for claim in new_claims:
            matching_ev = [
                n for n in graph.nodes
                if n.node_type == "evidence_quote"
                and any(
                    _text_similarity(claim.text, n.text) > 0.4
                    or any(_text_similarity(src.quote, n.text) > 0.6 for src in claim.sources if src.quote)
                    for _ in [None]
                )
                and n.node_id in ev_type_map
            ]
            for n in matching_ev:
                claim_annotations.append((claim.claim_id, "evidence_type", ev_type_map[n.node_id]))

        enriched = replace(synthesis, claims=tuple(new_claims), claim_annotations=tuple(claim_annotations))

        logger.info(
            "Mechanical enrichment: %d claims enriched with corroboration counts",
            sum(1 for c in new_claims if c.corroboration_count > 0),
        )

        return enriched

    @staticmethod
    def _build_graph_from_deliberation(
        deliberation: Any,
        context: SynthesisContext,
        model: str,
    ) -> ArgumentationGraph:
        """Build a minimal ArgumentationGraph from the deliberation record.

        Creates nodes from R1 claims and edges from R2 cross-review relationships.
        """
        from datetime import datetime, timezone
        from consensus.summarise.committee.models import AgentClaim, CrossReviewResult

        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []

        # Nodes from R1 claims
        for agent_name, claims in deliberation.round_1_claims.items():
            for claim in claims:
                sources = tuple(ref.source_id for ref in claim.evidence)
                evidence = tuple(
                    SourceReference(
                        source_id=ref.source_id,
                        quote=ref.quote,
                        confidence=ref.confidence,
                    )
                    for ref in claim.evidence
                )
                nodes.append(GraphNode(
                    node_id=claim.claim_id,
                    node_type="claim",
                    text=claim.text,
                    sources=sources,
                    evidence=evidence,
                ))

        # Edges from R2 reviews
        # Only create edges where both endpoints exist as claim nodes.
        edge_type_map = {
            "agree": "supports",
            "challenge": "attacks",
            "refine": "refines",
            "irreconcilable": "attacks",
        }
        node_ids = {n.node_id for n in nodes}
        edge_count = 0
        for agent_name, reviews in deliberation.round_2_reviews.items():
            # Find this reviewer's first claim to use as from_node
            agent_claims = deliberation.round_1_claims.get(agent_name, ())
            if not agent_claims:
                continue
            default_from = agent_claims[0].claim_id
            for review in reviews:
                if review.target_claim_id not in node_ids:
                    continue
                # Use reviewer's first claim as from_node (both endpoints exist)
                from_node = default_from if default_from in node_ids else None
                if from_node is None:
                    continue
                edge_count += 1
                edges.append(GraphEdge(
                    edge_id=f"E-{edge_count:03d}",
                    edge_type=edge_type_map.get(review.verdict, "supports"),
                    from_node=from_node,
                    to_node=review.target_claim_id,
                    sources=(agent_name,),
                ))

        return ArgumentationGraph(
            schema_version=SCHEMA_VERSION,
            study_id=context.study_id,
            round_id=context.round_id,
            question_id=context.question_id,
            generated_at=datetime.now(timezone.utc),
            model=model,
            prompt_version="committee_v1",
            code_version=context.code_version,
            nodes=tuple(nodes),
            edges=tuple(edges),
        )
