# Ensuring Expert Diversity

## Problem

Initial generations produced many duplicate names (especially "Dr. Amara Okonkwo") and similar personas due to LLM pattern repetition.

## Solutions Implemented

### 1. Enhanced Prompt Instructions

The persona generation prompt now explicitly requests:
- Varied names (different first AND last names, diverse cultural backgrounds)
- Mixed genders, ethnicities, geographic origins
- Varied institution types (R1 universities, liberal arts, international, community colleges, EdTech companies)
- Varied career paths (academics, administrators, entrepreneurs, policy advisors)
- Distinct personalities (introverted, charismatic, skeptical, optimistic)

### 2. Higher Temperature Sampling

Persona generation uses **temperature=1.2** (vs. 0.9 for responses):
```python
persona_sampling = SamplingConfig(
    temperature=1.2,  # High for diversity
    top_p=0.95,
    top_k=100,
)
```

This increases randomness while maintaining coherence.

### 3. Duplicate Name Detection

The generator tracks generated names and:
- Checks for duplicates before accepting a persona
- Automatically regenerates with a new tarot draw if duplicate detected
- Retries up to 3 times per persona
- Logs warnings if duplicates can't be avoided

### 4. Tarot Card Randomness

Each persona gets a fresh 3-card draw from the 78-card deck, with optional reversals (30% probability). This provides:
- 78 × 77 × 76 = 456,456 possible 3-card combinations
- ~2.9 million combinations when including reversals

## Results

You should now see:
- ✅ Unique names across all 12 experts
- ✅ Diverse geographic and cultural backgrounds
- ✅ Mix of institution types and career paths
- ✅ Distinct personalities shaped by different tarot interpretations

## Regenerating with Better Diversity

If you still get duplicates or too much similarity:

```bash
# Regenerate personas only (preserves existing responses)
PYTHONPATH=src python -m scripts.generate_experts.run \
    --personas-only \
    --seed [new-seed] \
    --output tests/fixtures/experts/ai_education_q1

# Use a different seed for different results
# Seed=42, 123, 999, etc. will give different expert sets
```

## Manual Review

After generation, check `personas.yaml`:
```bash
# Extract just the names
grep "^  name:" tests/fixtures/experts/ai_education_q1/personas.yaml
```

If you still see duplicates or insufficient diversity, regenerate with a different seed or manually edit the YAML file before generating responses.


