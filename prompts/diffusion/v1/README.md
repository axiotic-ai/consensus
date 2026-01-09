# Diffusion Prompts v1

Version: `v1`

## Purpose

Prompt templates for the Test-Time Diffusion (TTD) pipeline. These templates
guide the LLM through iterative extraction and refinement of argumentation
graphs and syntheses.

## Files

### Graph Generation
- `graph_draft.mustache` - Initial extraction of claims/evidence/relations
- `graph_denoise.mustache` - Identify gaps and refine graph structure
- `graph_merge.mustache` - Merge multiple graph candidates

### Synthesis Generation
- `synthesis_draft.mustache` - Initial synthesis from graph/responses
- `synthesis_denoise.mustache` - Identify ambiguities and refine synthesis
- `synthesis_merge.mustache` - Merge multiple synthesis candidates

## Template Variables

### Common Variables
| Variable | Type | Description |
|----------|------|-------------|
| `question` | string | The question being addressed |
| `responses` | array | Expert responses |

### Graph-Specific Variables
| Variable | Type | Description |
|----------|------|-------------|
| `current_graph` | object | Current graph state (for denoising) |
| `gaps` | array | Identified gaps to address |
| `retrieved_context` | array | Retrieved content for refinement |

### Synthesis-Specific Variables
| Variable | Type | Description |
|----------|------|-------------|
| `graph` | object | Argumentation graph to synthesise from |
| `current_synthesis` | object | Current synthesis state (for denoising) |

## Version History

- **v1** (initial): Basic TTD prompts with gap identification and refinement

