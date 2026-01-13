# Single Prompt Strategy

**Note**: This is the baseline synthesis strategy, providing a fast, one-shot generation approach for comparison with more complex iterative methods like Test-Time Diffusion (TTD).

## Overview

The Single Prompt Strategy implements a direct "Context-to-Synthesis" approach. It formats all expert responses into a single large prompt and asks the LLM to generate the complete synthesis (claims, agreements, disagreements, narrative) in one pass.

## Architecture

This strategy is stateless and synchronous.

```
┌──────────────────────────────────────┐
│          Pipeline Input              │
│ (Question + List of ExpertResponses) │
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│        SinglePromptStrategy          │
│                                      │
│  1. Format all responses into text   │
│  2. Render 'main.mustache' template  │
│  3. Call LLM (generate)              │
│  4. Parse XML output                 │
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│          PipelineResult              │
│ (Synthesis + Empty Graph)            │
└──────────────────────────────────────┘
```

## Implementation Details

### Prompting
- Uses `prompts/summarise/v1/main.mustache`.
- The prompt instructs the model to output a structured XML format containing:
  - `<narrative>`: A cohesive summary text.
  - `<claims>`: List of claims with citations.
  - `<areas_of_agreement>`
  - `<areas_of_disagreement>`
  - `<uncertainties>`

### Parsing
- The strategy includes a robust XML parser to extract structured data from the LLM response.
- It handles partial or malformed XML where possible, though it generally expects valid output.

### Graph Generation
- Unlike the Diffusion strategy, this strategy **does not** extract a detailed argumentation graph.
- It returns an empty `ArgumentationGraph` object to satisfy the `PipelineResult` contract.

## Use Cases

1.  **Baseline Comparison**: Establishing a quality baseline to measure the improvements offered by TTD.
2.  **Low-Latency Requests**: When a quick summary is needed without the computational cost of iterative refinement.
3.  **Simple Questions**: For questions where expert consensus is high and the volume of text is low.

## Limitations

- **Context Window**: May struggle with very large numbers of expert responses if they exceed the LLM's context window.
- **Hallucination**: Higher risk of ungrounded claims compared to TTD (which verifies groundedness).
- **Nuance**: Less likely to capture subtle disagreements or complex argument structures than graph-based approaches.
