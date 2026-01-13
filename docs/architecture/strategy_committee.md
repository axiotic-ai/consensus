# Committee Strategy

**Note**: This strategy is currently in the design phase. It represents the "Multi-Agent" approach to synthesis.

## Overview

The Committee Strategy simulates a panel of experts debating the synthesis. Instead of a single model acting as a neutral summarizer, it instantiates multiple LLM agents with distinct personas or perspectives to critique, refine, and vote on the content.

## Conceptual Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Committee Strategy                     │
│                                                             │
│   ┌─────────┐      ┌─────────┐      ┌─────────┐             │
│   │ Agent A │      │ Agent B │      │ Agent C │             │
│   │(Skeptic)│      │(Builder)│      │(Critic) │             │
│   └───┬─────┘      └───┬─────┘      └───┬─────┘             │
│       │                │                │                   │
│       ▼                ▼                ▼                   │
│   ┌──────────────────────────────────────────────────┐      │
│   │                 Debate / Critique                │      │
│   │  "Claim X is unsupported by Expert 3's view..."  │      │
│   └────────────────────────┬─────────────────────────┘      │
│                            │                                │
│                            ▼                                │
│   ┌──────────────────────────────────────────────────┐      │
│   │               Consensus Aggregator               │      │
│   │   (Synthesizes the committee's final output)     │      │
│   └──────────────────────────────────────────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

## Planned Workflow

1.  **Persona Instantiation**: Create agents with diverse roles (e.g., "The Pedant" checks citations, "The Big Picture" checks narrative flow, "The Dissenter" ensures minority views are kept).
2.  **Initial Draft**: Generate a baseline draft (similar to Single Prompt or TTD).
3.  **Critique Round**: Each agent critiques the draft based on their persona.
4.  **Refinement**: The draft is updated to address the critiques.
5.  **Voting/Approval**: Agents vote on whether the synthesis accurately reflects the source material.
6.  **Finalize**: Produce the final `Synthesis` artefact.

## Goals

- **Reduce Bias**: By explicitly including diverse personas, we aim to prevent the "neutral voice" bias of RLHF models.
- **Improve Dissent Preservation**: Specific agents can be tasked with ensuring minority opinions are not smoothed over.
- **Self-Correction**: Multi-turn debate allows for correcting errors before the final output is produced.

## Integration

This strategy will implement the `SynthesisStrategy` protocol, serving as a drop-in replacement for `DiffusionStrategy` or `SinglePromptStrategy` within the pipeline.
