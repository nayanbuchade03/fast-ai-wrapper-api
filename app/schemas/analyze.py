from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field, field_validator


class ModelProvider(str, Enum):
    AUTO = "auto"
    LLM = "llm"
    LOCAL = "local"


class TextRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Input text to analyze for sentiment and key terms.",
        examples=["The new enterprise deployment strategy drastically reduced latency."],
    )
    include_keywords: bool = Field(
        default=False,
        description="Whether to extract top TF-IDF / semantic keywords.",
    )
    top_k_keywords: int = Field(
        default=5,
        ge=1,
        le=15,
        description="Maximum number of keywords to return when include_keywords is true.",
    )
    provider: ModelProvider = Field(
        default=ModelProvider.AUTO,
        description="Inference routing mode: 'auto' (LLM with local fallback), 'llm', or 'local'.",
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Text cannot be empty or whitespace only.")
        return cleaned


class AnalysisResponse(BaseModel):
    sentiment: Literal["Positive", "Neutral", "Negative"]
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    keywords: list[str] | None = None
    provider_used: Literal["llm", "local"]
    fallback_triggered: bool = False
    latency_ms: float = Field(..., ge=0.0)