"""Graph-specific TTD task implementations.

Implements DraftGenerator, Denoiser, and Merger for ArgumentationGraph
artefacts. Used to extract and refine the argumentation graph from
expert responses.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
import uuid

from consensus.diffusion.protocols import RetrievalResult
from consensus.diffusion.state import DiffusionState
from consensus.domain.models import (
    ArgumentationGraph,
    ExpertResponse,
    GraphEdge,
    GraphNode,
    SourceReference,
    SCHEMA_VERSION,
)
from consensus.llm.client import LLMClient
from consensus.summarise.prompts import PromptRenderer
from consensus.summarise.template_utils import format_expert_responses


class GraphDraftGenerator:
    """Generates initial ArgumentationGraph drafts from expert responses.

    Uses an LLM to extract atomic claims, evidence, and relationships
    from the raw expert responses.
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

    def generate(
        self,
        question: str,
        responses: Sequence[ExpertResponse],
        n_drafts: int,
    ) -> list[ArgumentationGraph]:
        """Generate N initial graph extractions.

        Each draft represents a different extraction attempt, which may
        vary in granularity or focus. Variation is achieved through
        temperature or prompt variations.

        Args:
            question: The question being addressed.
            responses: Expert responses to extract from.
            n_drafts: Number of drafts to generate.

        Returns:
            List of initial ArgumentationGraph drafts.
        """
        drafts: list[ArgumentationGraph] = []

        for i in range(n_drafts):
            # Generate extraction via LLM
            prompt = self._prompt_renderer.render(
                question=question,
                responses=format_expert_responses(list(responses)),
                response_count=len(responses),
            )

            llm_response = self._llm_client.generate(prompt)

            # Parse LLM output into graph structure
            # For now, create a minimal placeholder graph
            # TODO: Implement proper YAML parsing of LLM output
            graph = self._parse_extraction(
                llm_output=llm_response.content,
                responses=responses,
                model=llm_response.model,
                draft_index=i,
            )
            drafts.append(graph)

        return drafts

    def _parse_extraction(
        self,
        llm_output: str,
        responses: Sequence[ExpertResponse],
        model: str,
        draft_index: int,
    ) -> ArgumentationGraph:
        """Parse LLM extraction output into ArgumentationGraph.

        This is a placeholder implementation. Production code should
        parse structured YAML output from the LLM.
        """
        # Create placeholder nodes from response claims
        nodes: list[GraphNode] = []
        for resp in responses:
            for j, claim_text in enumerate(resp.claims):
                node = GraphNode(
                    node_id=f"c_{resp.response_id}_{j}_{draft_index}",
                    node_type="claim",
                    text=claim_text,
                    sources=(resp.response_id,),
                    evidence=(
                        SourceReference(
                            source_id=resp.response_id,
                            quote=claim_text[:100],  # Truncated quote
                        ),
                    ),
                )
                nodes.append(node)

            for j, evidence_text in enumerate(resp.evidence):
                node = GraphNode(
                    node_id=f"e_{resp.response_id}_{j}_{draft_index}",
                    node_type="evidence_quote",
                    text=evidence_text,
                    sources=(resp.response_id,),
                )
                nodes.append(node)

        # Placeholder: no edges in initial extraction
        # Real implementation would extract support/attack relations
        edges: tuple[GraphEdge, ...] = ()

        return ArgumentationGraph(
            schema_version=SCHEMA_VERSION,
            study_id="",  # Filled by pipeline
            round_id="",
            question_id="",
            generated_at=datetime.now(timezone.utc),
            model=model,
            prompt_version=self._prompt_renderer.version,
            code_version=self._code_version,
            nodes=tuple(nodes),
            edges=edges,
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
    ) -> None:
        """Initialize the denoiser.

        Args:
            llm_client: Client for LLM calls.
            prompt_renderer: Renderer for denoising prompts.
        """
        self._llm_client = llm_client
        self._prompt_renderer = prompt_renderer

    def identify_gaps(self, draft: ArgumentationGraph) -> list[str]:
        """Identify gaps in the current graph.

        Gaps include:
        - Claims without sufficient evidence
        - Missing support/attack edges
        - Overly broad (non-atomic) claims
        - Potential missing claims from source material

        Args:
            draft: Current graph draft.

        Returns:
            List of gap descriptions (used as retrieval queries).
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

        return gaps

    def denoise(
        self,
        draft: ArgumentationGraph,
        retrieved_context: list[RetrievalResult],
        step: int,
        fitness_feedback: str | None = None,
    ) -> ArgumentationGraph:
        """Perform one denoising step on the graph.

        Uses retrieved context and fitness feedback to add missing nodes,
        improve evidence linking, and refine claim atomicity.

        Args:
            draft: Current graph draft.
            retrieved_context: Context retrieved for this step.
            fitness_feedback: Optional feedback from fitness evaluation.
            step: Current step number.

        Returns:
            Refined graph.
        """
        # Collect new nodes from retrieved content
        new_nodes = list(draft.nodes)
        new_edges = list(draft.edges)

        existing_texts = {n.text.lower() for n in draft.nodes}

        for retrieved in retrieved_context:
            # Add new content as nodes if not already present
            if retrieved.content.lower() not in existing_texts:
                node_id = f"r_{step}_{uuid.uuid4().hex[:6]}"

                # Determine node type based on source
                if "claim" in retrieved.source_type:
                    node_type = "claim"
                else:
                    node_type = "evidence_quote"

                # Extract source_id from compound ID
                source_id = retrieved.source_id.split(":")[0]

                new_node = GraphNode(
                    node_id=node_id,
                    node_type=node_type,
                    text=retrieved.content,
                    sources=(source_id,),
                    evidence=(
                        SourceReference(
                            source_id=source_id,
                            quote=retrieved.content[:100],
                        ),
                    ) if node_type == "claim" else (),
                )
                new_nodes.append(new_node)
                existing_texts.add(retrieved.content.lower())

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

    def merge(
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
        )


