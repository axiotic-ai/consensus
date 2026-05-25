#!/usr/bin/env python3
"""CLI for generating expert personas and responses.

Two-stage pipeline:
1. Generate expert personas from tarot card draws
2. Generate long-form responses from each persona

Usage:
    # Generate everything (personas + responses)
    python -m scripts.generate_experts.run --output tests/fixtures/experts/ai_education_q1

    # Generate only personas
    python -m scripts.generate_experts.run --personas-only --output tests/fixtures/experts/ai_education_q1

    # Generate responses from existing personas
    python -m scripts.generate_experts.run --responses-only --personas tests/fixtures/experts/ai_education_q1/personas.yaml

    # Custom number of experts
    python -m scripts.generate_experts.run --num-experts 5 --output tests/fixtures/experts/small_test
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from scripts.generate_experts.generator import (
    ExpertGenerator,
    ExpertPersona,
    GenerationConfig,
    dict_to_persona,
    persona_to_dict,
    response_to_dict,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Default question
# ---------------------------------------------------------------------------

DEFAULT_QUESTION = """How can we best prepare for integrating AI into the education system? What traps, pitfalls, and goldmines could we run into?

Consider the perspectives of students, teachers, administrators, policymakers, and technology providers. Address both near-term implementation challenges and longer-term systemic implications."""

DEFAULT_QUESTION_ID = "ai_education_q1"


# ---------------------------------------------------------------------------
# YAML helpers
# ---------------------------------------------------------------------------


def save_yaml(data: Any, path: Path) -> None:
    """Save data to YAML file with nice formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(
            data,
            f,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
            width=80,
        )
    logger.info("Saved: %s", path)


def load_yaml(path: Path) -> Any:
    """Load data from YAML file."""
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Main functions
# ---------------------------------------------------------------------------


def generate_and_save_personas(
    generator: ExpertGenerator,
    config: GenerationConfig,
    output_dir: Path,
) -> list[ExpertPersona]:
    """Generate personas and save to YAML.

    Args:
        generator: The expert generator.
        config: Generation configuration.
        output_dir: Directory to save output files.

    Returns:
        List of generated personas.
    """
    logger.info("Generating %d expert personas...", config.num_experts)
    personas = generator.generate_personas(config)

    # Save all personas to a single file
    personas_data = [persona_to_dict(p) for p in personas]
    save_yaml(personas_data, output_dir / "personas.yaml")

    # Also save question metadata
    question_data = {
        "question_id": config.question_id,
        "question": config.question,
        "num_experts": config.num_experts,
    }
    save_yaml(question_data, output_dir / "question.yaml")

    return personas


def generate_and_save_responses(
    generator: ExpertGenerator,
    personas: list[ExpertPersona],
    config: GenerationConfig,
    output_dir: Path,
) -> None:
    """Generate responses and save to YAML.

    Args:
        generator: The expert generator.
        personas: List of expert personas.
        config: Generation configuration.
        output_dir: Directory to save output files.
    """
    logger.info("Generating responses from %d experts...", len(personas))
    responses = generator.generate_responses(personas, config)

    # Save each response to a separate file
    responses_dir = output_dir / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)

    for response in responses:
        response_data = response_to_dict(response)
        save_yaml(response_data, responses_dir / f"{response.expert_id}.yaml")

    # Also save a combined file
    all_responses = [response_to_dict(r) for r in responses]
    save_yaml(all_responses, output_dir / "all_responses.yaml")


def load_personas(path: Path) -> list[ExpertPersona]:
    """Load personas from YAML file.

    Args:
        path: Path to personas.yaml file.

    Returns:
        List of ExpertPersona objects.
    """
    data = load_yaml(path)
    return [dict_to_persona(d) for d in data]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate expert personas and responses for Delphi consultation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("tests/fixtures/experts/ai_education_q1"),
        help="Output directory for generated files",
    )

    parser.add_argument(
        "--num-experts",
        "-n",
        type=int,
        default=12,
        help="Number of experts to generate (default: 12)",
    )

    parser.add_argument(
        "--question",
        "-q",
        type=str,
        default=DEFAULT_QUESTION,
        help="The consultation question",
    )

    parser.add_argument(
        "--question-id",
        type=str,
        default=DEFAULT_QUESTION_ID,
        help="Identifier for the question",
    )

    parser.add_argument(
        "--personas-only",
        action="store_true",
        help="Generate only personas, skip response generation",
    )

    parser.add_argument(
        "--responses-only",
        action="store_true",
        help="Generate only responses from existing personas",
    )

    parser.add_argument(
        "--personas",
        type=Path,
        help="Path to existing personas.yaml (for --responses-only)",
    )

    parser.add_argument(
        "--no-reversed",
        action="store_true",
        help="Disable reversed tarot cards",
    )

    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()

    # Set random seed if provided
    if args.seed is not None:
        import random
        random.seed(args.seed)
        logger.info("Using random seed: %d", args.seed)

    # Validate arguments
    if args.responses_only and args.personas_only:
        logger.error("Cannot use both --personas-only and --responses-only")
        return 1

    if args.responses_only and not args.personas:
        # Try default location
        default_personas = args.output / "personas.yaml"
        if default_personas.exists():
            args.personas = default_personas
        else:
            logger.error("--responses-only requires --personas path or existing personas.yaml in output dir")
            return 1

    # Create generator and config
    try:
        # Use higher temperature for persona generation to increase diversity
        from consensus.config import SamplingConfig
        persona_sampling = SamplingConfig(
            temperature=1.2,  # High diversity for varied personas
            top_p=0.95,
            top_k=100,
        )
        generator = ExpertGenerator(persona_sampling=persona_sampling)
    except ValueError as e:
        logger.error("Failed to initialize generator: %s", e)
        logger.error("Make sure OPENROUTER_API_KEY and CONSENSUS_MODEL are set")
        return 1

    config = GenerationConfig(
        question=args.question,
        question_id=args.question_id,
        num_experts=args.num_experts,
        allow_reversed=not args.no_reversed,
    )

    # Execute pipeline
    if args.responses_only:
        # Load existing personas and generate responses
        logger.info("Loading personas from %s", args.personas)
        personas = load_personas(args.personas)
        generate_and_save_responses(generator, personas, config, args.output)
    elif args.personas_only:
        # Generate only personas
        generate_and_save_personas(generator, config, args.output)
    else:
        # Full pipeline: personas then responses
        personas = generate_and_save_personas(generator, config, args.output)
        generate_and_save_responses(generator, personas, config, args.output)

    logger.info("Done! Output saved to %s", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())

