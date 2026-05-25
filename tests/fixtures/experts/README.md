# Expert Fixtures

Generated expert personas and responses for testing the Delphi synthesis pipeline.

## Generation

Expert opinions are generated using a two-stage LLM pipeline with tarot-seeded personas
for diversity.

### Prerequisites

Set environment variables:

```bash
export OPENROUTER_API_KEY="your-api-key"
export CONSENSUS_MODEL="anthropic/claude-sonnet-4"  # or another model
```

### Generate Full Dataset

```bash
# From project root
cd /path/to/consensus
PYTHONPATH=src python -m scripts.generate_experts.run \
    --output tests/fixtures/experts/ai_education_q1 \
    --num-experts 12 \
    --seed 42  # for reproducibility
```

### Generate Personas Only

```bash
PYTHONPATH=src python -m scripts.generate_experts.run \
    --personas-only \
    --output tests/fixtures/experts/ai_education_q1
```

### Generate Responses from Existing Personas

```bash
PYTHONPATH=src python -m scripts.generate_experts.run \
    --responses-only \
    --personas tests/fixtures/experts/ai_education_q1/personas.yaml
```

## Output Structure

```
ai_education_q1/
├── question.yaml           # The consultation question
├── personas.yaml           # All 12 expert personas
├── all_responses.yaml      # Combined responses file
└── responses/
    ├── expert_01.yaml      # Individual response files
    ├── expert_02.yaml
    └── ...
```

## Sample Files

The `*_sample.yaml` files demonstrate the expected output format before running
the generator.

## Tarot Persona Seeding

Each expert persona is generated from a three-card tarot draw:
- **Card 1**: Shapes their worldview/disposition
- **Card 2**: Influences their primary concern/focus
- **Card 3**: Suggests their blind spot or shadow

The LLM interprets the cards (only card names are passed, not meanings) to create
diverse, coherent expert profiles.


