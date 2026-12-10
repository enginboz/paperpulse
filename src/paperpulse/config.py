"""
Configuration, loaded from a TOML file (default: ./paperpulse.toml).

Secrets and personal values come from environment variables, or a .env file
in the working directory, so the TOML file can be shared or committed:

    PUBMED_EMAIL       contact email sent with NCBI requests (they ask for one)
    NCBI_API_KEY       optional, raises the NCBI rate limit from 3 to 10 req/s
    OLLAMA_BASE_URL    Ollama server (default http://localhost:11434)
    ANTHROPIC_API_KEY  for llm.provider = "anthropic"
    GROQ_API_KEY       for llm.provider = "groq"
"""

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# Publication types that are never research papers worth a slot in the digest.
DEFAULT_EXCLUDED_TYPES = [
    "Comment",
    "Editorial",
    "Erratum",
    "Letter",
    "News",
    "Published Erratum",
    "Retraction Notice",
    "Retraction of Publication",
    "Expression of Concern",
    "Biography",
    "Portrait",
]


DEFAULT_EXCLUDED_TITLE_PREFIXES = [
    "Correction:",
    "Corrigendum",
    "Erratum",
    "Retraction:",
    "Retracted:",
    "Expression of Concern",
]


class Profile(BaseModel):
    topics: list[str] = Field(min_length=1)
    preferences: str = Field(
        default="",
        description="Free-text guidance for the LLM, e.g. which kinds of papers to favour",
    )


class FilteredJournals(BaseModel):
    """High-volume journals where only papers matching a keyword are ingested."""

    journals: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


class PubMedConfig(BaseModel):
    journals: list[str] = Field(default_factory=list)
    filtered: FilteredJournals = Field(default_factory=FilteredJournals)
    email: str = Field(default_factory=lambda: os.getenv("PUBMED_EMAIL", ""))
    api_key: str = Field(default_factory=lambda: os.getenv("NCBI_API_KEY", ""))


class Sources(BaseModel):
    pubmed: PubMedConfig = Field(default_factory=PubMedConfig)


class Selection(BaseModel):
    top: int = 3
    window_days: int = 7
    no_repeat_days: int = 7
    exclude_publication_types: list[str] = Field(
        default_factory=lambda: list(DEFAULT_EXCLUDED_TYPES)
    )
    exclude_title_prefixes: list[str] = Field(
        default_factory=lambda: list(DEFAULT_EXCLUDED_TITLE_PREFIXES)
    )
    require_abstract: bool = True


class Retrieval(BaseModel):
    hybrid: bool = Field(default=True, description="Fuse BM25 keyword ranks with dense ranks")
    rrf_k: int = Field(default=60, ge=1, description="Reciprocal rank fusion constant")


class Embedding(BaseModel):
    model: str = "pritamdeka/S-PubMedBert-MS-MARCO"


DEFAULT_MODELS = {
    "ollama": "mistral",
    "anthropic": "claude-opus-5-5",
    "groq": "openai/gpt-oss-120b",
}
PROVIDERS = tuple(DEFAULT_MODELS)


class LLM(BaseModel):
    enabled: bool = True
    provider: Literal["ollama", "anthropic", "groq"] = "ollama"
    model: str | None = Field(default=None, description="Defaults per provider")
    base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        description="Ollama only",
    )
    effort: Literal["low", "medium", "high"] = Field(
        default="low", description="Anthropic: thinking effort; Groq: reasoning effort"
    )
    wake_command: str | None = Field(
        default=None,
        description="Ollama only: command that wakes a sleeping LLM server, "
        "e.g. a Wake-on-LAN call; run when the server does not answer",
    )
    wake_timeout: int = Field(default=120, ge=0, description="Seconds to wait after waking")
    think: bool | None = Field(
        default=None,
        description="Ollama only: switch a hybrid model's thinking mode on or off "
        "(e.g. qwen3:8b); unset keeps the model's default",
    )
    candidates: int = Field(default=12, description="How many dense-ranked papers the LLM assesses")
    min_relevance: int = Field(
        default=3, ge=1, le=5, description="Drop papers the LLM rates below this"
    )

    @property
    def resolved_model(self) -> str:
        return self.model or DEFAULT_MODELS[self.provider]


class Config(BaseModel):
    profile: Profile
    sources: Sources = Field(default_factory=Sources)
    selection: Selection = Field(default_factory=Selection)
    retrieval: Retrieval = Field(default_factory=Retrieval)
    embedding: Embedding = Field(default_factory=Embedding)
    llm: LLM = Field(default_factory=LLM)


def load_config(path: Path) -> Config:
    with path.open("rb") as f:
        return Config.model_validate(tomllib.load(f))
