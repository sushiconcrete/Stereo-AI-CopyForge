"""Stereo AI annotation pipeline package."""

from .Synthesizer import Synthesizer, SynthesisConfig, synthesize, PROMPT_VARIANTS
from .agent_pipeline import (
    AgentPipeline,
    AgentPipelineSettings,
    LANGUAGE_PROMPTS,
    build_instruction_dataset,
    parse_synthetic_data,
    format_instruction_first_openai,
)

__all__ = [
    "Synthesizer",
    "SynthesisConfig",
    "synthesize",
    "PROMPT_VARIANTS",
    "AgentPipeline",
    "AgentPipelineSettings",
    "LANGUAGE_PROMPTS",
    "build_instruction_dataset",
    "parse_synthetic_data",
    "format_instruction_first_openai",
]
