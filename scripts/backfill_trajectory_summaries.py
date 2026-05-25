#!/usr/bin/env python3
"""Backfill trajectory_summary.json for existing TTD artefact directories.

Walks artefacts/adversarial_*_ttd*/ directories that have .checkpoints/ but
no trajectory_summary.json, and generates the summary from checkpoint data.

Also importable: `from scripts.backfill_trajectory_summaries import build_trajectory_summary`
"""

import json
import re
import sys
from pathlib import Path

import yaml


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _normalize_source_id(raw: str) -> str:
    """Normalize node-style source_ids to base expert_id.
    
    e.g. 'expert_02_c001:expert_02' -> 'expert_02'
         'expert_04_c005' -> 'expert_04'
         'expert_01' -> 'expert_01'
    """
    m = re.match(r"(expert_\d+)", raw)
    return m.group(1) if m else raw


def _extract_graph_coverage(draft: dict) -> dict[str, int]:
    """Count expert citations from graph nodes."""
    coverage: dict[str, int] = {}
    for node in draft.get("nodes", []):
        for src in node.get("sources", []):
            sid = _normalize_source_id(str(src))
            coverage[sid] = coverage.get(sid, 0) + 1
    return dict(sorted(coverage.items()))


def _extract_synthesis_coverage(draft: dict) -> dict[str, int]:
    """Count expert citations from synthesis claims."""
    coverage: dict[str, int] = {}
    for claim in draft.get("claims", []):
        sources = claim.get("sources", claim.get("source_ids", []))
        for src in sources:
            if isinstance(src, dict):
                sid = _normalize_source_id(str(src.get("source_id", "")))
            else:
                sid = _normalize_source_id(str(src))
            if sid:
                coverage[sid] = coverage.get(sid, 0) + 1
    return dict(sorted(coverage.items()))


def _extract_fitness(trajectory: dict) -> dict:
    """Extract fitness scores from the last denoising step."""
    steps = trajectory.get("steps", [])
    if not steps:
        return {}
    last_step = steps[-1]
    fe = last_step.get("fitness_evaluation", {})
    if not fe or not isinstance(fe, dict):
        return {}
    scores = {}
    for k, v in fe.items():
        if k == "type":
            continue
        if isinstance(v, dict) and "score" in v:
            scores[v.get("dimension", k)] = v["score"]
        elif isinstance(v, (int, float)):
            scores[k] = v
    return scores


def build_trajectory_summary(checkpoints_dir: Path) -> dict:
    """Build trajectory summary from a .checkpoints/ directory.
    
    Expects structure: .checkpoints/<study_id>/<round_id>/<question_id>/<stage>/state.yaml
    Returns the summary dict ready for JSON serialization.
    """
    # Find all stage state.yaml files
    stage_files: dict[str, Path] = {}
    for state_path in sorted(checkpoints_dir.rglob("state.yaml")):
        stage_name = state_path.parent.name
        if stage_name in ("graph_extraction", "synthesis_generation", "narrative_generation"):
            stage_files[stage_name] = state_path

    if not stage_files:
        raise ValueError(f"No stage state.yaml files found in {checkpoints_dir}")

    summary: dict = {"stages": {}}
    final_expert_coverage = {}

    stage_order = ["graph_extraction", "synthesis_generation", "narrative_generation"]
    for stage_name in stage_order:
        if stage_name not in stage_files:
            continue

        state = _load_yaml(stage_files[stage_name])
        trajectories = state.get("trajectories", [])
        if not trajectories:
            continue

        stage_info: dict = {
            "n_trajectories": len(trajectories),
            "trajectories": {},
            "winning_trajectory": None,
        }

        for i, traj in enumerate(trajectories):
            tid = traj.get("trajectory_id", f"traj_{i+1:02d}")
            traj_info: dict = {}

            draft = traj.get("current_draft", {})
            if not isinstance(draft, dict):
                draft = {}

            if stage_name == "graph_extraction":
                nodes = draft.get("nodes", [])
                traj_info["n_items"] = len(nodes)
                traj_info["expert_coverage"] = _extract_graph_coverage(draft)
            elif stage_name == "synthesis_generation":
                claims = draft.get("claims", [])
                traj_info["n_items"] = len(claims)
                traj_info["expert_coverage"] = _extract_synthesis_coverage(draft)
            elif stage_name == "narrative_generation":
                text = draft.get("text", "")
                if isinstance(text, str):
                    traj_info["length"] = len(text)
                else:
                    traj_info["length"] = 0

            traj_info["fitness_scores"] = _extract_fitness(traj)
            stage_info["trajectories"][tid] = traj_info

        # First trajectory is the winner (sorted best-first by _weighted_select)
        if trajectories:
            winner_id = trajectories[0].get("trajectory_id", "traj_01")
            stage_info["winning_trajectory"] = winner_id

            # Track final expert coverage from winning synthesis
            if stage_name == "synthesis_generation":
                final_expert_coverage = stage_info["trajectories"].get(
                    winner_id, {}
                ).get("expert_coverage", {})

        summary["stages"][stage_name] = stage_info

    summary["final_expert_coverage"] = final_expert_coverage
    return summary


def backfill_all(artefacts_dir: Path, force: bool = False) -> list[str]:
    """Walk all adversarial TTD directories and generate missing summaries.
    
    Returns list of status messages.
    """
    results = []
    
    for d in sorted(artefacts_dir.iterdir()):
        if not d.is_dir():
            continue
        if not d.name.startswith("adversarial_"):
            continue
        if "_ttd" not in d.name:
            continue
        
        checkpoints = d / ".checkpoints"
        summary_path = d / "trajectory_summary.json"
        
        if not checkpoints.exists():
            results.append(f"SKIP {d.name} — no .checkpoints/")
            continue
        
        if summary_path.exists() and not force:
            results.append(f"SKIP {d.name} — trajectory_summary.json already exists")
            continue
        
        try:
            summary = build_trajectory_summary(checkpoints)
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
            n_stages = len(summary.get("stages", {}))
            results.append(f"OK   {d.name} — {n_stages} stages written")
        except Exception as e:
            results.append(f"ERR  {d.name} — {e}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Backfill trajectory summaries for TTD runs")
    parser.add_argument("--artefacts-dir", type=Path, default=Path("artefacts"),
                        help="Directory containing artefact directories")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing trajectory_summary.json files")
    args = parser.parse_args()
    
    results = backfill_all(args.artefacts_dir, force=args.force)
    for r in results:
        print(r)
    
    ok_count = sum(1 for r in results if r.startswith("OK"))
    err_count = sum(1 for r in results if r.startswith("ERR"))
    print(f"\nDone: {ok_count} generated, {err_count} errors, {len(results) - ok_count - err_count} skipped")
