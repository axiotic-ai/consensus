# Checkpointing and Recovery

This document describes the checkpointing mechanism implemented in the synthesis pipeline to ensure robustness and auditability.

## Overview

The synthesis process (extracting argumentation graphs and generating syntheses) is computationally expensive and involves multiple LLM calls. To prevent loss of progress due to failures or restarts, the system implements a structured checkpointing mechanism.

## Checkpoint Structure

Checkpoints are stored in the `artefacts/.checkpoints/` directory, organized by study, round, and question:

```text
artefacts/
└── .checkpoints/
    └── <study_id>/
        └── <round_id>/
            └── <question_id>/
                ├── graph_extraction/
                │   ├── initial_drafts.yaml
                │   └── trajectories/
                │       └── traj_01.yaml
                │       └── traj_02.yaml
                ├── synthesis_generation/
                │   ├── initial_drafts.yaml
                │   └── trajectories/
                │       └── traj_01.yaml
                └── narrative_generation/
                    ├── initial_drafts.yaml
                    └── trajectories/
                        └── traj_01.yaml
```

### Components

1.  **Initial Drafts**: The first N candidate drafts generated at the start of each stage are persisted.
2.  **Trajectory State**: Each parallel evolution trajectory is persisted after every denoising step. This includes:
    *   The current version of the artefact.
    *   The full audit trail of gaps identified, queries made, and items retrieved.
    *   Fitness evaluation scores and rationales.

## Recovery Logic

When a pipeline run starts, it initializes a `CheckpointManager`. The system then:

1.  **Stage Skipping**: If a final result for a stage (e.g., the final graph) is already present in the checkpoints, the stage can be resumed or its output used as input for the next stage.
2.  **Trajectory Resumption**: Within a stage, the `TTDRunner` checks for existing trajectory checkpoints. If found, it resumes the trajectory from its last completed step rather than starting from step 0.
3.  **Deterministic IDs**: Trajectories use deterministic IDs (`traj_01`, `traj_02`, etc.) based on their index to ensure consistency across restarts.

## Force Restart

To bypass existing checkpoints and start a fresh run, use the `force_restart` flag in the `PipelineContext`:

```python
context = PipelineContext(
    study_id="my_study",
    round_id="1",
    question_id="Q1",
    force_restart=True  # This will clear existing checkpoints for this question
)
```

Setting `force_restart=True` will cause the `CheckpointManager` to delete the `.checkpoints/<study>/<round>/<question>/` directory before starting.

## Audit and Traceability

Persisting intermediate trajectory states provides a rich audit trail for the synthesis process. Researchers can inspect `traj_XX.yaml` files to understand how a claim evolved and which specific expert responses influenced its refinement at each step.


