# System Overview

**Note**: This document provides a high-level "birds-eye view" of the Consensus Engine architecture, explaining how the different modules fit together to transform expert responses into synthesised knowledge.

## Core Purpose

The system accepts a set of **Expert Responses** (textual answers to a specific question) and produces:
1.  An **Argumentation Graph** (structured map of claims, evidence, and relations).
2.  A **Synthesis** (structured claims, areas of agreement/disagreement, and uncertainties).
3.  A **Narrative** (cohesive prose generated from the synthesis via TTD critique/refine loop).

## High-Level Architecture

The system is layered to separate domain logic, control flow, and external integrations.

```
┌─────────────────────────────────────────────────────────────┐
│                    Application Layer                        │
│             (Scripts, API Endpoints, CLI)                   │
└──────────────┬───────────────────────────────┬──────────────┘
               │                               │
               ▼                               ▼
┌─────────────────────────────┐  ┌────────────────────────────┐
│      Synthesis Pipeline     │  │       IO & Config          │
│ (Orchestrates the workflow) │  │ (Loading/Saving Artefacts) │
└──────────────┬──────────────┘  └────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────┐
│                     Strategy Layer                          │
│        (Interchangeable Synthesis Algorithms)               │
│                                                             │
│  ┌──────────────┐  ┌──────────────────┐  ┌───────────────┐  │
│  │ SinglePrompt │  │ Diffusion (TTD)  │  │   Committee   │  │
│  └──────────────┘  └─────────┬────────┘  └───────────────┘  │
│                              │                              │
└──────────────────────────────┼──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                    Diffusion Engine                         │
│             (Iterative Refinement Logic)                    │
│                                                             │
│   Runner ──▶ Agents ──▶ Retrieval ──▶ Fitness Evaluation    │
└──────────────┬───────────────────────────────┬──────────────┘
               │                               │
               ▼                               ▼
┌─────────────────────────────┐  ┌────────────────────────────┐
│        Domain Models        │  │        LLM Client          │
│ (Graph, Synthesis, Claim)   │  │ (Provider Abstractions)    │
└─────────────────────────────┘  └────────────────────────────┘
```

## Key Modules

### 1. Domain (`src/consensus/domain/`)
Defines the core data structures used throughout the system. These are Python dataclasses with type annotations.
- `ArgumentationGraph`: Nodes (Claims, Evidence) and Edges (Support, Attack).
- `Synthesis`: The final output structure (Narrative + structured lists).
- `ExpertResponse`: Input data wrapper.

### 2. Summarise (`src/consensus/summarise/`)
Contains the high-level `SynthesisPipeline` and the `SynthesisStrategy` implementations.
- **Pipeline**: Configures the environment, loads data, selects a strategy, and saves results.
- **Strategies**:
    - `SinglePromptStrategy`: Fast, one-shot generation.
    - `DiffusionStrategy`: High-quality, iterative generation using TTD.
    - `CommitteeStrategy`: (Future) Multi-agent debate.

### 3. Diffusion (`src/consensus/diffusion/`)
The core engine for the Test-Time Diffusion (TTD) strategy. It implements a generic iterative refinement process.
- **Runner**: Orchestrates the "Draft -> Denoise -> Merge" loop.
- **Protocols**: Defines interfaces for `DraftGenerator`, `GapIdentifier`, `Retriever`, etc.
- **Tasks**: Concrete implementations of protocols for specific artefacts (Graph vs. Synthesis).
- **Fitness**: "LLM-as-a-Judge" modules to score and guide the refinement.

### 4. IO (`src/consensus/io/`)
Handles data persistence.
- **Checkpoints**: Manages state saving/resuming for long-running TTD processes.
- **YAML/XML**: specialized parsers and serializers for the custom file formats.

### 5. LLM (`src/consensus/llm/`)
Abstracts the LLM provider (e.g., OpenRouter, OpenAI, Anthropic). Handles rate limiting, retries, and schema validation.

## Data Flow (Diffusion Strategy)

1.  **Input**: `PipelineContext` + List of `ExpertResponse`.
2.  **Graph Extraction**:
    - TTD Runner generates candidate graphs.
    - Refines them by retrieving evidence from raw responses.
    - Merges into a single `ArgumentationGraph`.
3.  **Synthesis Generation**:
    - TTD Runner generates candidate syntheses.
    - Refines them by retrieving from BOTH the `ArgumentationGraph` and raw responses.
    - Merges into a final `Synthesis` object.
4.  **Narrative Generation**:
    - Generates a cohesive prose narrative based on the structured `Synthesis`.
5.  **Output**: Final `PipelineResult` saved to YAML.

## Design Principles

- **Type Safety**: Heavy use of Python type hints, Protocols, and dataclasses.
- **Immutability**: Domain models are largely immutable; mutations happen via creating new versions (functional style).
- **Auditability**: The TTD process records every step (gaps found, queries run, fitness scores) to provide a transparent "chain of thought" for the final output.
- **Modularity**: Strategies and LLM backends are swappable via dependency injection.
