"""Pydantic request, response, and status schemas for the ScaleAI API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import get_settings


class PredictRequest(BaseModel):
    """Input payload schema for sentiment classification."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        ...,
        description="Non-empty text string to classify for sentiment.",
        examples=["I love this product!"],
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        """Reject empty, whitespace-only, or excessively long input strings."""
        max_len = get_settings().max_input_length
        if len(value) > max_len:
            raise ValueError(
                f"Input text exceeds maximum allowed length of {max_len} characters "
                f"(received {len(value)} characters)."
            )
        stripped = value.strip()
        if not stripped:
            raise ValueError("Input text must not be empty or whitespace-only.")
        return stripped


class PredictResponse(BaseModel):
    """Output payload schema containing predicted sentiment and latency."""

    sentiment: str = Field(
        ...,
        min_length=1,
        description="Predicted sentiment label (e.g., POSITIVE or NEGATIVE).",
        examples=["POSITIVE"],
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model softmax confidence score between 0.0 and 1.0.",
        examples=[0.998],
    )
    inference_time_ms: float = Field(
        ...,
        ge=0.0,
        description="Measured model inference latency in milliseconds.",
        examples=[42.5],
    )


class RootResponse(BaseModel):
    """Response schema for the root service metadata endpoint."""

    name: str
    version: str
    status: Literal["running"]


class HealthResponse(BaseModel):
    """Response schema for Kubernetes-style liveness checks."""

    status: Literal["alive"]


class ReadyResponse(BaseModel):
    """Response schema for Kubernetes-style readiness checks."""

    status: Literal["ready", "not_ready"]
    model: str
    model_loaded: bool
