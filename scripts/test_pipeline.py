#!/usr/bin/env python3
"""Test script for the TTD pipeline with prose expert responses.

Runs the full graph extraction and synthesis pipeline using the
prose-aware prompts and generated expert opinions.

Usage:
    PYTHONPATH=src python scripts/test_pipeline.py \
        --responses tests/fixtures/experts/ai_education_q1/all_responses.yaml \
        --question tests/fixtures/experts/ai_education_q1/question.yaml \
        --output tests/fixtures/outputs/ai_education_test \
        --method diffusion

    # Custom TTD parameters (fewer drafts/steps for faster iteration)
    PYTHONPATH=src python scripts/test_pipeline.py \
        --responses tests/fixtures/experts/ai_education_q1/all_responses.yaml \
        --question tests/fixtures/experts/ai_education_q1/question.yaml \
        --output artefacts/test_run \
        --method diffusion \
        --n-drafts 2 --n-steps 2

    # Single Prompt Method
    PYTHONPATH=src python scripts/test_pipeline.py \
        --responses tests/fixtures/experts/ai_education_q1/all_responses.yaml \
        --question tests/fixtures/experts/ai_education_q1/question.yaml \
        --output tests/fixtures/outputs/ai_education_test \
        --method single_prompt
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from consensus import configure_logging
from consensus.config import EmbeddingConfig, LLMConfig, SamplingConfig, OutputConfig
from consensus.domain.models import ArgumentationGraph, Synthesis
from consensus.llm.openrouter import OpenRouterClient
from consensus.summarise.pipeline import SynthesisPipeline, PipelineContext
from consensus.diffusion.runner import TTDConfig
from consensus.io.checkpoints import CheckpointManager
from consensus.diffusion.state_io import serialize_artefact

configure_logging()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes for prose responses
# ---------------------------------------------------------------------------


@dataclass
class ProseResponse:
    """A long-form prose response from an expert.

    Attributes:
        expert_id: Identifier for the expert.
        question_id: The question being answered.
        response: The full prose response.
    """

    expert_id: str
    question_id: str
    response: str


@dataclass
class QuestionContext:
    """Context for the question being addressed.
    
    Attributes:
        question_id: Identifier for the question.
        question_text: The full question text.
    """

    question_id: str
    question_text: str


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_prose_responses(path: Path) -> list[ProseResponse]:
    """Load prose responses from YAML file."""
    with open(path) as f:
        data = yaml.safe_load(f)

    responses = []
    for item in data:
        responses.append(
            ProseResponse(
                expert_id=item["expert_id"],
                question_id=item["question_id"],
                response=item["response"],
            )
        )

    logger.info("Loaded %d prose responses from %s", len(responses), path)
    return responses


def load_question(path: Path) -> QuestionContext:
    """Load question context from YAML file."""
    with open(path) as f:
        data = yaml.safe_load(f)

    return QuestionContext(
        question_id=data["question_id"],
        question_text=data["question"],
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def save_yaml(data: Any, path: Path) -> None:
    """Save data to YAML file via the canonical artefact serialiser."""
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(data, (ArgumentationGraph, Synthesis)):
        data = serialize_artefact(data)
        # The "type" discriminator is for checkpoint round-trips, not artefacts
        data.pop("type", None)

    with open(path, "w") as f:
        yaml.dump(
            data,
            f,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
            width=100,
        )
    logger.info("Saved: %s", path)


def _git_code_version() -> str:
    """Short git commit hash for provenance, or 'unknown' outside a repo."""
    import subprocess

    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


async def main_async() -> int:
    """Main async entry point."""
    parser = argparse.ArgumentParser(
        description="Test synthesis pipeline with prose expert responses",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--responses", "-r", type=Path, required=True,
        help="Path to all_responses.yaml with prose responses",
    )

    parser.add_argument(
        "--question", "-q", type=Path, required=True,
        help="Path to question.yaml",
    )

    parser.add_argument(
        "--output", "-o", type=Path, default=Path("tests/fixtures/outputs/test"),
        help="Output directory for results",
    )

    parser.add_argument(
        "--study-id", type=str, default=None,
        help="Study identifier for provenance (default: output directory name)",
    )

    parser.add_argument(
        "--round-id", type=str, default="1",
        help="Delphi round identifier for provenance (default: 1)",
    )

    parser.add_argument(
        "--method", "-m", type=str, default="diffusion",
        choices=["diffusion", "single_prompt", "committee"],
        help="Synthesis strategy to use (default: diffusion)",
    )

    parser.add_argument(
        "--graph", "-g", type=Path,
        help="Path to existing graph.yaml (for synthesis-only mode, only applies to diffusion)",
    )

    parser.add_argument(
        "--graph-only", action="store_true",
        help="Only run graph extraction, skip synthesis (only applies to diffusion)",
    )

    parser.add_argument(
        "--synthesis-only", action="store_true",
        help="Only run synthesis (requires --graph) (only applies to diffusion)",
    )

    parser.add_argument(
        "--force-restart", action="store_true",
        help="Force restart by clearing existing checkpoints",
    )

    # TTD configuration (only used for diffusion method)
    parser.add_argument(
        "--n-drafts", type=int, default=None,
        help="Number of parallel drafts for TTD (default: from TTDConfig)",
    )

    parser.add_argument(
        "--n-steps", type=int, default=None,
        help="Number of denoising steps per draft for TTD (default: from TTDConfig)",
    )

    parser.add_argument(
        "--fitness-final-only", action="store_true",
        help="Only evaluate fitness on the final step (reduces LLM calls for TTD)",
    )

    parser.add_argument(
        "--committee-runs", type=int, default=3,
        help="Number of parallel Committee runs for best-of-N ensemble (default: 3)",
    )

    parser.add_argument(
        "--committee-merge", action="store_true",
        help="Merge top 2 committee runs instead of picking the best",
    )

    parser.add_argument(
        "--no-graph", action="store_true",
        help="Disable parallel graph extraction for Committee (baseline comparison)",
    )

    args = parser.parse_args()

    # Validate arguments
    if args.synthesis_only and not args.graph:
        logger.error("--synthesis-only requires --graph path")
        return 1

    if args.method != "diffusion" and (args.graph_only or args.synthesis_only):
        logger.warning("Graph-only and synthesis-only flags are ignored for non-diffusion methods")

    # Load data
    try:
        responses = load_prose_responses(args.responses)
        question = load_question(args.question)
    except Exception as e:
        logger.error("Failed to load input files: %s", e)
        return 1

    # Initialize LLM client
    try:
        config = LLMConfig.from_env()
        client = OpenRouterClient(config)
    except Exception as e:
        logger.error("Failed to initialize LLM client: %s", e)
        logger.error("Make sure OPENROUTER_API_KEY and CONSENSUS_MODEL are set")
        return 1

    # Configure TTD (use CLI args if provided, else defaults from TTDConfig)
    ttd_kwargs: dict[str, Any] = {}
    if args.n_drafts is not None:
        ttd_kwargs["n_initial_drafts"] = args.n_drafts
    if args.n_steps is not None:
        ttd_kwargs["n_denoise_steps"] = args.n_steps
    if args.fitness_final_only:
        ttd_kwargs["fitness_final_only"] = True
    
    ttd_config = TTDConfig(**ttd_kwargs)

    # Configure embeddings (optional - enabled if JINA_API_KEY is set)
    embedding_config: EmbeddingConfig | None = None
    try:
        embedding_config = EmbeddingConfig.from_env()
        if embedding_config.jina_api_key:
            logger.info("Semantic retrieval enabled (JINA_API_KEY found)")
        else:
            embedding_config = None
    except Exception:
        pass  # No embedding config available

    # Initialize Pipeline
    pipeline = SynthesisPipeline(
        llm_client=client,
        llm_config=config,
        output_config=OutputConfig(artefacts_dir=str(args.output)),
        ttd_config=ttd_config,
        embedding_config=embedding_config,
        method=args.method,
        committee_n_runs=args.committee_runs,
        committee_merge=args.committee_merge,
        extract_graph=not getattr(args, 'no_graph', False),
    )

    context = PipelineContext(
        study_id=args.study_id or args.output.name,
        round_id=args.round_id,
        question_id=question.question_id,
        question_text=question.question_text,
        code_version=_git_code_version(),
        force_restart=args.force_restart,
    )

    # Run pipeline
    graph = None
    synthesis = None

    if args.method == "diffusion" and args.graph_only:
        # We need to access the strategy directly for partial runs, which is a bit leaky but fine for testing
        logger.info("Running Graph Extraction (TTD)...")
        # Initialize checkpointer manually for this specific access pattern
        checkpoint_manager = CheckpointManager(
            base_dir=Path(args.output) / ".checkpoints",
            context=context,
            force_restart=args.force_restart,
        )
        graph = await pipeline._strategy._extract_graph(context, responses, checkpoint_manager) # type: ignore
        save_yaml(graph, args.output / "graph.yaml")
    
    elif args.method == "diffusion" and args.synthesis_only:
        logger.error("Loading graph from file not fully implemented in this script version.")
        return 1
        
    else:
        # Run Full Pipeline
        logger.info("Running Full Pipeline (%s)...", args.method)
        try:
            result = await pipeline.run_full(context, responses) # type: ignore
            graph = result.graph
            synthesis = result.synthesis
            
            # Save outputs
            if graph and len(graph.nodes) > 0:
                save_yaml(graph, args.output / "graph.yaml")
            
            save_yaml(synthesis, args.output / "synthesis.yaml")
            
        except NotImplementedError as e:
            logger.error(str(e))
            return 1
        except Exception as e:
            logger.exception("Pipeline failed: %s", e)
            return 1

    # Save metadata
    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "method": args.method,
        "question_id": question.question_id,
        "num_responses": len(responses),
        "model": config.model,
        "graph_nodes": len(graph.nodes) if graph else 0,
        "graph_edges": len(graph.edges) if graph else 0,
        "synthesis_claims": len(synthesis.claims) if synthesis else 0,
    }
    
    if args.method == "diffusion":
        metadata["ttd_config"] = {
            "n_initial_drafts": ttd_config.n_initial_drafts,
            "n_denoise_steps": ttd_config.n_denoise_steps,
        }
        
    save_yaml(metadata, args.output / "metadata.yaml")

    # Generate trajectory summary for TTD runs
    if args.method == "diffusion":
        checkpoints_dir = args.output / ".checkpoints"
        if checkpoints_dir.exists():
            try:
                from scripts.backfill_trajectory_summaries import build_trajectory_summary
                traj_summary = build_trajectory_summary(checkpoints_dir)
                summary_path = args.output / "trajectory_summary.json"
                import json
                with open(summary_path, "w") as f:
                    json.dump(traj_summary, f, indent=2)
                logger.info("Trajectory summary saved to: %s", summary_path)
            except Exception as e:
                logger.warning("Failed to generate trajectory summary: %s", e)

    logger.info("=== Pipeline Complete ===")
    logger.info("Output saved to: %s", args.output)
    return 0


def main() -> int:
    import asyncio
    return asyncio.run(main_async())


if __name__ == "__main__":
    sys.exit(main())
