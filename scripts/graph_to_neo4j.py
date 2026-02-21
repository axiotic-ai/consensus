#!/usr/bin/env python3
"""Export an ArgumentationGraph to Neo4j Cypher format.

Reads a graph from either:
- A saved graph.yaml file (from test_pipeline.py output)
- A checkpoint state.yaml or initial_drafts.yaml file

Outputs Cypher that can be pasted into Neo4j Browser or run via cypher-shell.

Usage:
    # From a saved graph.yaml
    PYTHONPATH=src python scripts/graph_to_neo4j.py \
        --input artefacts/my_run/graph.yaml \
        --output graph.cypher

    # From a checkpoint state (uses current_artefact)
    PYTHONPATH=src python scripts/graph_to_neo4j.py \
        --input artefacts/my_run/.checkpoints/test/1/q1/graph_extraction/state.yaml \
        --output graph.cypher

    # From initial_drafts.yaml (uses first draft)
    PYTHONPATH=src python scripts/graph_to_neo4j.py \
        --input artefacts/my_run/.checkpoints/.../initial_drafts.yaml \
        --draft 0 \
        --output graph.cypher

    # Print to stdout instead of file
    PYTHONPATH=src python scripts/graph_to_neo4j.py \
        --input artefacts/my_run/graph.yaml
"""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

import yaml

# Handle broken pipe gracefully (e.g., when piped to head)
signal.signal(signal.SIGPIPE, signal.SIG_DFL)

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from consensus.diffusion.state_io import deserialize_artefact
from consensus.domain.models import ArgumentationGraph
from consensus.io.neo4j_export import to_cypher


def load_graph_from_yaml(path: Path, draft_index: int | None = None) -> ArgumentationGraph:
    """Load ArgumentationGraph from various YAML formats.

    Supports:
    - Direct graph.yaml (has 'type: graph' at top level with nodes/edges)
    - Checkpoint state.yaml (has 'current_artefact' key)
    - initial_drafts.yaml (list of graphs, select by draft_index)

    Args:
        path: Path to the YAML file.
        draft_index: For initial_drafts.yaml, which draft to use (0-indexed).

    Returns:
        Deserialized ArgumentationGraph.

    Raises:
        ValueError: If the file format is unrecognized.
    """
    with open(path) as f:
        data = yaml.safe_load(f)

    # Case 1: Direct graph (has 'type: graph' and 'nodes')
    if isinstance(data, dict) and data.get("type") == "graph" and "nodes" in data:
        return deserialize_artefact(data, "graph")  # type: ignore[return-value]

    # Case 2: Checkpoint state.yaml (has 'current_artefact')
    if isinstance(data, dict) and "current_artefact" in data:
        artefact_data = data["current_artefact"]
        # Ensure it has the type field
        if "type" not in artefact_data:
            artefact_data["type"] = "graph"
        return deserialize_artefact(artefact_data, "graph")  # type: ignore[return-value]

    # Case 3: initial_drafts.yaml (list of graphs)
    if isinstance(data, list) and len(data) > 0:
        idx = draft_index if draft_index is not None else 0
        if idx >= len(data):
            raise ValueError(f"Draft index {idx} out of range (file has {len(data)} drafts)")
        draft_data = data[idx]
        if "type" not in draft_data:
            draft_data["type"] = "graph"
        return deserialize_artefact(draft_data, "graph")  # type: ignore[return-value]

    # Case 4: Checkpoint state with trajectories
    if isinstance(data, dict) and "trajectories" in data:
        # Use the first trajectory's current_draft
        trajectories = data["trajectories"]
        if trajectories and len(trajectories) > 0:
            idx = draft_index if draft_index is not None else 0
            if idx >= len(trajectories):
                raise ValueError(f"Draft index {idx} out of range ({len(trajectories)} trajectories)")
            traj = trajectories[idx]
            if "current_draft" in traj:
                draft_data = traj["current_draft"]
                if "type" not in draft_data:
                    draft_data["type"] = "graph"
                return deserialize_artefact(draft_data, "graph")  # type: ignore[return-value]

    raise ValueError(
        f"Unrecognized YAML format in {path}. "
        "Expected graph.yaml, state.yaml, or initial_drafts.yaml"
    )


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Export ArgumentationGraph to Neo4j Cypher format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--input", "-i", type=Path, required=True,
        help="Path to graph.yaml, state.yaml, or initial_drafts.yaml",
    )

    parser.add_argument(
        "--output", "-o", type=Path,
        help="Output path for Cypher file (default: print to stdout)",
    )

    parser.add_argument(
        "--draft", "-d", type=int, default=None,
        help="Draft index to use when reading initial_drafts.yaml or state.yaml (0-indexed, default: 0)",
    )

    args = parser.parse_args()

    # Load graph
    try:
        graph = load_graph_from_yaml(args.input, args.draft)
    except Exception as e:
        print(f"Error loading graph: {e}", file=sys.stderr)
        return 1

    # Generate Cypher
    cypher = to_cypher(graph)

    # Output
    if args.output:
        args.output.write_text(cypher)
        print(f"Wrote Cypher to: {args.output}")
        print(f"  {len(graph.nodes)} nodes, {len(graph.edges)} relationships")
    else:
        print(cypher)

    return 0


if __name__ == "__main__":
    sys.exit(main())
