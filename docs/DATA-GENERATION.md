# Data generation

This generator seeds a synthetic expert panel from tarot draws and feeds the synthesis pipeline. It lives under `scripts/generate_experts/` and writes YAML fixtures for the diffusion, single-prompt, and committee strategies.

This is tooling, not library code. It imports from `consensus.llm.openrouter` and `consensus.config`, but the library's public API does not expose it. Run it as a module from the repository root.

## What it does

A two-stage pipeline builds a panel of fictional experts and their long-form responses to a consultation question.

- Stage 1 — persona generation. For each expert slot, the generator draws three tarot cards, then asks the LLM to write an expert profile whose worldview, primary focus, and blind spot follow the draw.
- Stage 2 — response generation. For each persona, the generator re-prompts the LLM in that persona's voice to produce a 500-800 word response to the consultation question.

The output is a directory of YAML files that the synthesis pipeline's expert-response loaders can read.

## Why tarot

Synthesis quality depends on the input panel covering a wide argument space. Ask an LLM for a "diverse panel of 12 experts" and it collapses to a small set of stereotypes. `scripts/generate_experts/DIVERSITY.md` records duplicate-name collisions (for example, multiple "Dr. Amara Okonkwo" personas) seen before the team added mitigations.

A three-card tarot draw gives a high-entropy, semantically rich seed:

- 78 cards in the deck (22 Major Arcana, 56 Minor Arcana — see `scripts/generate_experts/tarot.py`).
- 78 x 77 x 76 = 456,456 ordered three-card draws without replacement.
- With reversals on (30% per card by default), the seed space grows to about 2.9 million distinct triples. <!-- VERIFY: the 2.9M figure is the rounded result reported in DIVERSITY.md; it is not computed from the source -->

Each card position carries a fixed interpretive role:

1. Worldview or disposition
2. Primary concern or focus
3. Blind spot or shadow

The generator passes the three card names (with "(reversed)" suffix where it applies) to the LLM and asks it to build a persona from them.

## Diversity safeguards

Four mechanisms keep personas distinct.

- High-temperature persona sampling. The generator builds personas with `SamplingConfig(temperature=1.2, top_p=0.95, top_k=100)`. Responses use a separate, calmer config of `temperature=0.9, top_p=0.95` (`generator.py:189-193`).
- Anti-duplication instructions. The persona prompt lists used names and bans several first names that tend to recur (`generator.py:120-141`).
- Duplicate-name detection. After it generates a name, the generator checks it against a `seen_names` set. On a collision, it redraws the tarot spread and re-prompts. It tries up to three times per persona; on exhaustion it keeps the duplicate and logs an error (`generator.py:267-301`).
- Fresh tarot draw per attempt. Each retry pulls a new three-card spread, so a duplicate never re-prompts with the same seed.

## CLI reference

Run from the repository root:

```bash
PYTHONPATH=src python -m scripts.generate_experts.run [options]
```

All arguments come from the `argparse` definitions in `scripts/generate_experts/run.py:174-243`.

| Argument | Short | Default | Description |
| --- | --- | --- | --- |
| `--output` | `-o` | `tests/fixtures/experts/ai_education_q1` | Output directory. Created if missing. |
| `--num-experts` | `-n` | `12` | Number of personas to generate. |
| `--question` | `-q` | The built-in AI-in-education question | Consultation question text. |
| `--question-id` | | `ai_education_q1` | Identifier written into `question.yaml` and each response. |
| `--personas-only` | | off | Generate `personas.yaml` and `question.yaml` only. |
| `--responses-only` | | off | Skip persona generation; produce responses from an existing `personas.yaml`. |
| `--personas` | | none | Path to an existing `personas.yaml` (used with `--responses-only`). If omitted, falls back to `{output}/personas.yaml`. |
| `--no-reversed` | | off | Turn off reversed tarot cards. Cuts the seed space by the reversal multiplier but yields more "upright" personas. |
| `--seed` | | none | Integer seed for `random.seed(...)`. Affects tarot draws only; the LLM is non-deterministic either way. |

You cannot pass both `--personas-only` and `--responses-only`. Passing both exits with code 1.

### Usage patterns

Full pipeline (personas, then responses):

```bash
PYTHONPATH=src python -m scripts.generate_experts.run \
    --output tests/fixtures/experts/my_question \
    --question "What are the drivers of antibiotic resistance?" \
    --question-id antibiotic_resistance_q1 \
    --num-experts 12
```

Personas only (review them before you pay for response generation):

```bash
PYTHONPATH=src python -m scripts.generate_experts.run \
    --personas-only \
    --output tests/fixtures/experts/my_question
```

Responses only (after hand-editing `personas.yaml`):

```bash
PYTHONPATH=src python -m scripts.generate_experts.run \
    --responses-only \
    --personas tests/fixtures/experts/my_question/personas.yaml \
    --output tests/fixtures/experts/my_question
```

Reproducible tarot draws:

```bash
PYTHONPATH=src python -m scripts.generate_experts.run \
    --seed 42 \
    --output tests/fixtures/experts/seed_42
```

The seed drives `random.sample` over the deck and the reversal coin flip. It does not drive the LLM, so persona text varies between runs even with the same seed. <!-- VERIFY: there is no LLM-side seed plumbing in OpenRouterClient as of this writing — confirm before relying on seed for full reproducibility -->

## Output layout

A full pipeline run produces this structure under `--output`:

```
{output}/
├── question.yaml                # question_id, question text, num_experts
├── personas.yaml                # list of all personas (one YAML doc, list of mappings)
├── all_responses.yaml           # list of all responses (one YAML doc, list of mappings)
└── responses/
    ├── expert_01.yaml           # one response per file
    ├── expert_02.yaml
    └── ...
```

The canonical example is `tests/fixtures/experts/ai_education_q1/`. The directory name and the `question_id` inside it can diverge: the checked-in `ai_education_q1` fixture holds a panel whose `question.yaml` records `question_id: sen_crisis_q1` and a Special Educational Needs question. Treat the directory name as a label; the fixture's content is the source of truth. <!-- VERIFY: whether the ai_education_q1 directory will be renamed to sen_crisis_q1 in a future cleanup -->

### Persona schema

Each entry in `personas.yaml` matches the `ExpertPersona` dataclass (`generator.py:29-55`):

```yaml
- expert_id: expert_01
  name: "Dr. Isolde Moreau"
  title: "Senior Research Fellow in Educational Equity and Policy"
  institution: "The Institute for Societal Transformation"
  years_experience: 22
  field: "Educational Policy and Sociology"
  tarot_draw:
    - "Justice (reversed)"
    - "Six of Pentacles (reversed)"
    - "The Devil"
  formative_experiences:
    - "..."
  persona: |
    Multi-line description of personality and communication style.
  perspective: |
    Multi-line description of how the expert approaches the question.
```

The generator sets `expert_id` as `expert_NN` with zero-padded two-digit numbering (`generator.py:268`).

### Response schema

Each file in `responses/` matches the `GeneratedExpertResponse` dataclass (`generator.py:58-70`):

```yaml
expert_id: expert_01
question_id: sen_crisis_q1
response: "Long-form first-person response, 500-800 words."
```

`all_responses.yaml` holds the same content as a single list.

## Configuration

The generator reads from the library's standard configuration. See [CONFIGURATION.md](CONFIGURATION.md) for the canonical reference.

| Variable | Required | Used for |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | Yes | Every LLM call. The request fails at call time if missing. |
| `CONSENSUS_MODEL` | No | Defaults to `google/gemini-2.5-flash`. Any OpenRouter model identifier works. |
| `CONSENSUS_TIMEOUT` | No | Per-request timeout. Default 60 seconds. |
| `CONSENSUS_MAX_RETRIES` | No | Retry attempts on transient OpenRouter errors. Default 3. |
| `CONSENSUS_MAX_TOKENS` | No | Maximum response tokens. Default 128000. |

The generator's own retry loop (three attempts to avoid duplicate names) is separate from `CONSENSUS_MAX_RETRIES`, which governs HTTP-level retries inside `OpenRouterClient`.

The `run.py` startup message tells you to set both `OPENROUTER_API_KEY` and `CONSENSUS_MODEL`, but only `OPENROUTER_API_KEY` is required. `CONSENSUS_MODEL` falls back to the documented default.

## Sampling defaults

`generator.py` sets sampling parameters directly. Environment variables cannot override them. To change them, edit `run.py` or build `ExpertGenerator` with custom `SamplingConfig` instances.

| Stage | temperature | top_p | top_k |
| --- | --- | --- | --- |
| Persona generation | 1.2 | 0.95 | 100 |
| Response generation | 0.9 | 0.95 | 0 (disabled) |

`SamplingConfig.__post_init__` enforces `temperature in [0.0, 2.0]`, `top_p in [0.0, 1.0]`, and `top_k >= 0`. Out-of-range values raise `ValueError` at construction.

## Integration with the synthesis pipeline

The synthesis pipeline supports three strategies: `diffusion` (default), `single_prompt`, and `committee` (`src/consensus/summarise/pipeline.py:73`). All three accept the same fixture layout the generator writes.

To run synthesis on a generated fixture, load the responses from `all_responses.yaml` (or the files in `responses/`) into `ExpertResponse` objects and pass them to `SynthesisPipeline.run(...)`. See [ARCHITECTURE.md](ARCHITECTURE.md) for the full data-flow diagram and the `ExpertResponse` schema.

## Operational notes

- Cost. A 12-expert full run makes at least 12 persona calls plus 12 response calls — 24 LLM round trips at a minimum, more if duplicate retries fire. Response calls are larger (500-800 word outputs) and drive token cost.
- Wall time. The current code runs calls in series (`generator.py:267-302` and `generator.py:367-374`). A 12-expert run takes several minutes against `google/gemini-2.5-flash`. <!-- VERIFY: typical wall time depends on model and OpenRouter routing; benchmark against your model before relying on this estimate -->
- LLM non-determinism. Even with `--seed`, response text differs between runs because the OpenRouter call does not pass a seed.
- YAML parsing fragility. The persona prompt asks the LLM for fenced YAML. The parser pulls the first ` ```yaml ... ``` ` block and falls back to parsing the raw content (`generator.py:384-408`). Malformed YAML yields an empty dict and a "Unknown Expert" placeholder persona — review `personas.yaml` after each run.

## Related documents

- [scripts/generate_experts/DIVERSITY.md](../scripts/generate_experts/DIVERSITY.md) — why the duplicate-detection logic exists, and the original "Dr. Amara Okonkwo" failure mode.
- [ARCHITECTURE.md](ARCHITECTURE.md) — where the generated panel feeds into the synthesis pipeline.
- [CONFIGURATION.md](CONFIGURATION.md) — full environment-variable reference.
