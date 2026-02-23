"""Two-stage expert generator using LLM and tarot-seeded personas.

Stage 1: Generate expert personas from tarot card draws
Stage 2: Generate long-form responses in each expert's voice
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

from consensus.config import LLMConfig, SamplingConfig
from consensus.llm.openrouter import OpenRouterClient

from .tarot import TarotSpread, draw_three

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ExpertPersona:
    """A generated expert persona.

    Attributes:
        expert_id: Unique identifier for the expert.
        name: Full name with title.
        title: Professional title/role.
        institution: Institution name.
        years_experience: Years of professional experience.
        field: Primary field of expertise.
        tarot_draw: The tarot cards used to seed this persona.
        formative_experiences: Key career moments that shaped their views.
        persona: Personality traits and communication style.
        perspective: Summary of their worldview/approach.
    """

    expert_id: str
    name: str
    title: str
    institution: str
    years_experience: int
    field: str
    tarot_draw: list[str]
    formative_experiences: list[str]
    persona: str
    perspective: str


@dataclass
class GeneratedExpertResponse:
    """A generated expert response.

    Attributes:
        expert_id: The expert who wrote this response.
        question_id: The question being answered.
        response: The full long-form response text.
    """

    expert_id: str
    question_id: str
    response: str


@dataclass
class GenerationConfig:
    """Configuration for expert generation.

    Attributes:
        question: The consultation question.
        question_id: Identifier for the question.
        num_experts: Number of experts to generate.
        allow_reversed: Whether tarot cards can be reversed.
        response_length: Target word count for responses.
    """

    question: str
    question_id: str = "q1"
    num_experts: int = 12
    allow_reversed: bool = True
    response_length: tuple[int, int] = (500, 800)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

PERSONA_PROMPT = """You are creating a fictional expert persona for a Delphi consultation on {question}. Use these three tarot cards to shape their worldview, concerns, and blind spots:

Cards: {cards}

Generate a coherent expert profile. Output as YAML with these exact fields:

```yaml
name: "Full Name with Title"
title: "Professional Title"
institution: "Institution Name"
years_experience: "Number of years of experience"
field: "Primary Field of Expertise"
formative_experiences:
  - "First key career moment that shaped their views"
  - "Second formative experience"
  - "Third experience (optional)"
persona: |
  Personality traits and communication style. How they interact
  in professional settings. Intellectual tendencies and quirks.
perspective: |
  5-10 sentence summary of how this expert approaches {question},
  informed by the tarot cards. What they focus on, what they might miss.
```

CRITICAL REQUIREMENTS:
1. The name MUST be completely different from these already-used names: {used_names}
2. Use a DIFFERENT first name AND last name - be CREATIVE with names!
3. Vary cultural background (consider: East Asian, South Asian, European, Latin American, 
   Middle Eastern, African, Pacific Islander, Indigenous, mixed heritage, etc.)
4. Vary gender identity
5. Vary institution types (R1 universities, liberal arts colleges, international universities,
   community colleges, think tanks, EdTech companies, K-12 districts, NGOs, government)
6. Vary career stages (early career, mid-career, senior, emeritus, industry-to-academia)

BANNED NAMES (do NOT use these or any variation):
- Amara Okonkwo
- Elena Vasquez  
- Marcus Chen
- Sarah/Sara Johnson/Williams
- Any name already in the used names list above

Example diverse names to inspire you (but create your OWN unique names):
- Hiroshi Takeda, Priya Sharma, Oluwaseun Adeyemi, Ingrid Svensson, Rafael Morales,
- Fatima Al-Hassan, Mei-Lin Wu, Kofi Mensah, Anastasia Volkov, Tariq Patel,
- Kenji Nakamura, Aisha Rahman, Giovanni Rossi, Yuki Tanaka, Esperanza Cruz

The persona should feel like a real, unique individual you might encounter at a conference."""

RESPONSE_PROMPT = """You are {name}, {title} at {institution}. You have {years_experience} years of experience in {field}.

Your formative experiences:
{formative_experiences}

Your persona: {persona}

Your perspective: {perspective}

You are participating in a Delphi consultation. Write a complete, thoughtful response to this question:

"{question}"

Write in first person, in an appropriate academic/professional register. Let your formative experiences and personality come through naturally. Draw on your expertise and perspective. Be specific with examples and evidence where relevant. Address traps, pitfalls, and opportunities.

Length: {min_words}-{max_words} words.

Write your response directly, without any preamble or meta-commentary."""


# ---------------------------------------------------------------------------
# Generator class
# ---------------------------------------------------------------------------


class ExpertGenerator:
    """Two-stage generator for expert personas and responses."""

    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        sampling: SamplingConfig | None = None,
        persona_sampling: SamplingConfig | None = None,
    ) -> None:
        """Initialize the generator.

        Args:
            llm_config: LLM configuration. If None, loads from environment.
            sampling: Sampling parameters for response generation.
            persona_sampling: Sampling parameters for persona generation.
                Higher temperature for more diversity.
        """
        self._config = llm_config or LLMConfig.from_env()
        self._client = OpenRouterClient(self._config)
        # Higher temperature for response generation
        self._sampling = sampling or SamplingConfig(temperature=0.9, top_p=0.95)
        # Even higher temperature for persona diversity
        self._persona_sampling = persona_sampling or SamplingConfig(
            temperature=1.2, top_p=0.95, top_k=100
        )

    def generate_persona(
        self,
        expert_id: str,
        spread: TarotSpread | None = None,
        used_names: set[str] | None = None,
        question: str = "the consultation topic",
    ) -> ExpertPersona:
        """Generate a single expert persona from a tarot spread.

        Args:
            expert_id: Unique identifier for this expert.
            spread: Tarot spread to use. If None, draws a new spread.
            used_names: Set of names already used (to avoid duplicates).
            question: The consultation question to frame the persona.

        Returns:
            Generated ExpertPersona.
        """
        if spread is None:
            spread = draw_three()

        # Format used names for the prompt
        if used_names:
            names_str = ", ".join(sorted(used_names))
        else:
            names_str = "(none yet - you are creating the first expert)"

        cards_str = str(spread)
        prompt = PERSONA_PROMPT.format(cards=cards_str, used_names=names_str, question=question)

        logger.info("Generating persona %s from cards: %s", expert_id, cards_str)
        # Use higher temperature for persona diversity
        response = self._client.generate(prompt, sampling=self._persona_sampling)

        # Parse the YAML from the response
        persona_data = self._parse_yaml_response(response.content)

        # Extract years of experience (handle "18", "18 years", etc.)
        years_exp = self._parse_years_experience(
            persona_data.get("years_experience", 10)
        )

        return ExpertPersona(
            expert_id=expert_id,
            name=persona_data.get("name", "Unknown Expert"),
            title=persona_data.get("title", "Researcher"),
            institution=persona_data.get("institution", "University"),
            years_experience=years_exp,
            field=persona_data.get("field", "Education"),
            tarot_draw=spread.to_list(),
            formative_experiences=persona_data.get("formative_experiences", []),
            persona=persona_data.get("persona", ""),
            perspective=persona_data.get("perspective", ""),
        )

    def generate_personas(
        self,
        config: GenerationConfig,
        max_retries: int = 3,
    ) -> list[ExpertPersona]:
        """Generate multiple expert personas with duplicate name detection.

        Args:
            config: Generation configuration.
            max_retries: Max attempts to avoid duplicate names per persona.

        Returns:
            List of generated personas.
        """
        personas: list[ExpertPersona] = []
        seen_names: set[str] = set()

        for i in range(config.num_experts):
            expert_id = f"expert_{i + 1:02d}"
            
            # Try to generate a unique persona
            for attempt in range(max_retries):
                spread = draw_three(allow_reversed=config.allow_reversed)
                # Pass used names to help LLM avoid duplicates
                persona = self.generate_persona(expert_id, spread, used_names=seen_names, question=config.question)
                
                # Check for duplicate name
                if persona.name not in seen_names:
                    personas.append(persona)
                    seen_names.add(persona.name)
                    logger.info(
                        "Generated persona %d/%d: %s",
                        i + 1,
                        config.num_experts,
                        persona.name,
                    )
                    break
                else:
                    logger.warning(
                        "Duplicate name '%s' (attempt %d/%d), regenerating...",
                        persona.name,
                        attempt + 1,
                        max_retries,
                    )
                    if attempt == max_retries - 1:
                        # Last attempt - keep it anyway but log warning
                        logger.error(
                            "Failed to generate unique name after %d attempts, keeping '%s'",
                            max_retries,
                            persona.name,
                        )
                        personas.append(persona)

        return personas

    def generate_response(
        self,
        persona: ExpertPersona,
        question: str,
        question_id: str,
        length: tuple[int, int] = (500, 800),
    ) -> GeneratedExpertResponse:
        """Generate a response from an expert persona.

        Args:
            persona: The expert persona to respond as.
            question: The question to answer.
            question_id: Identifier for the question.
            length: (min_words, max_words) target length.

        Returns:
            Generated ExpertResponse.
        """
        # Format formative experiences as bullet points
        experiences_str = "\n".join(
            f"- {exp}" for exp in persona.formative_experiences
        )

        prompt = RESPONSE_PROMPT.format(
            name=persona.name,
            title=persona.title,
            institution=persona.institution,
            years_experience=persona.years_experience,
            field=persona.field,
            formative_experiences=experiences_str,
            persona=persona.persona,
            perspective=persona.perspective,
            question=question,
            min_words=length[0],
            max_words=length[1],
        )

        logger.info("Generating response from %s", persona.name)
        response = self._client.generate(prompt, sampling=self._sampling)

        return GeneratedExpertResponse(
            expert_id=persona.expert_id,
            question_id=question_id,
            response=response.content.strip(),
        )

    def generate_responses(
        self,
        personas: list[ExpertPersona],
        config: GenerationConfig,
    ) -> list[GeneratedExpertResponse]:
        """Generate responses from all personas.

        Args:
            personas: List of expert personas.
            config: Generation configuration.

        Returns:
            List of generated responses.
        """
        responses: list[GeneratedExpertResponse] = []

        for i, persona in enumerate(personas):
            response = self.generate_response(
                persona=persona,
                question=config.question,
                question_id=config.question_id,
                length=config.response_length,
            )
            responses.append(response)
            logger.info(
                "Generated response %d/%d from %s",
                i + 1,
                len(personas),
                persona.name,
            )

        return responses

    def _parse_yaml_response(self, content: str) -> dict[str, Any]:
        """Extract and parse YAML from LLM response.

        Args:
            content: The LLM response text.

        Returns:
            Parsed YAML as a dictionary.
        """
        # Try to extract YAML block
        yaml_match = re.search(r"```yaml\s*(.*?)```", content, re.DOTALL)
        if yaml_match:
            yaml_content = yaml_match.group(1)
        else:
            # Try without code fence
            yaml_content = content

        try:
            data = yaml.safe_load(yaml_content)
            if isinstance(data, dict):
                return data
        except yaml.YAMLError as e:
            logger.warning("Failed to parse YAML: %s", e)

        return {}

    def _parse_years_experience(self, value: Any) -> int:
        """Parse years_experience field which may be int, string, or text.

        Args:
            value: The years_experience value from YAML.

        Returns:
            Integer number of years.
        """
        # If already an int, return it
        if isinstance(value, int):
            return value

        # Convert to string and extract number
        text = str(value)
        
        # Try to extract first number from string
        import re
        match = re.search(r'\d+', text)
        if match:
            return int(match.group())
        
        # Fallback to default
        logger.warning("Could not parse years_experience '%s', using default 10", value)
        return 10


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def persona_to_dict(persona: ExpertPersona) -> dict[str, Any]:
    """Convert ExpertPersona to a dictionary for YAML serialization."""
    return {
        "expert_id": persona.expert_id,
        "name": persona.name,
        "title": persona.title,
        "institution": persona.institution,
        "years_experience": persona.years_experience,
        "field": persona.field,
        "tarot_draw": persona.tarot_draw,
        "formative_experiences": persona.formative_experiences,
        "persona": persona.persona,
        "perspective": persona.perspective,
    }


def response_to_dict(response: GeneratedExpertResponse) -> dict[str, Any]:
    """Convert GeneratedExpertResponse to a dictionary for YAML serialization."""
    return {
        "expert_id": response.expert_id,
        "question_id": response.question_id,
        "response": response.response,
    }


def dict_to_persona(data: dict[str, Any]) -> ExpertPersona:
    """Create ExpertPersona from a dictionary."""
    return ExpertPersona(
        expert_id=data["expert_id"],
        name=data["name"],
        title=data["title"],
        institution=data["institution"],
        years_experience=data["years_experience"],
        field=data["field"],
        tarot_draw=data["tarot_draw"],
        formative_experiences=data["formative_experiences"],
        persona=data["persona"],
        perspective=data["perspective"],
    )

