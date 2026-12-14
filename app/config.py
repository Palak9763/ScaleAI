"""Application configuration management using environment variables."""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


VALID_LOG_LEVELS = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}


class Settings(BaseModel):
    """Immutable application settings loaded from environment variables."""

    model_config = ConfigDict(frozen=True)

    app_name: str = Field(
        default="ScaleAI Sentiment Inference API",
        min_length=1,
        description="Human-readable application name.",
    )
    app_version: str = Field(
        default="0.1.0",
        min_length=1,
        description="Semantic version of the inference service.",
    )
    app_env: str = Field(
        default="development",
        min_length=1,
        description="Deployment environment name (e.g., development, production).",
    )
    model_name: str = Field(
        default="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        min_length=1,
        description="Hugging Face pretrained model identifier.",
    )
    max_input_length: int = Field(
        default=1000,
        ge=1,
        le=10000,
        description="Maximum allowed input text length in characters.",
    )
    model_max_tokens: int = Field(
        default=512,
        ge=8,
        le=512,
        description="Maximum token sequence length passed to the tokenizer.",
    )
    device: str = Field(
        default="cpu",
        description="Execution device for PyTorch inference.",
    )
    log_level: str = Field(
        default="INFO",
        description="Application logging level.",
    )
    host: str = Field(
        default="0.0.0.0",
        min_length=1,
        description="Server bind host.",
    )
    port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="Server bind port.",
    )
    model_cache_dir: Optional[str] = Field(
        default=None,
        description="Optional explicit directory for cached Hugging Face model artifacts.",
    )

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Normalize and validate the configured log level."""
        normalized = value.strip().upper()
        if normalized not in VALID_LOG_LEVELS:
            raise ValueError(
                f"Invalid LOG_LEVEL '{value}'. Must be one of {sorted(VALID_LOG_LEVELS)}."
            )
        return normalized

    @field_validator("device")
    @classmethod
    def validate_device(cls, value: str) -> str:
        """Ensure Day 1 inference stays strictly on CPU unless explicitly changed later."""
        normalized = value.strip().lower()
        if normalized != "cpu":
            raise ValueError("Only 'cpu' device is supported in this Day 1 configuration.")
        return normalized

    @classmethod
    def from_env(cls) -> "Settings":
        """Construct Settings from process environment variables."""
        # Do not pass HF_HOME as cache_dir; Hugging Face natively resolves $HF_HOME/hub.
        cache_dir = os.getenv("MODEL_CACHE_DIR") or None
        return cls(
            app_name=os.getenv("APP_NAME", "ScaleAI Sentiment Inference API"),
            app_version=os.getenv("APP_VERSION", "0.1.0"),
            app_env=os.getenv("APP_ENV", "development"),
            model_name=os.getenv(
                "MODEL_NAME",
                "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
            ),
            max_input_length=int(os.getenv("MAX_INPUT_LENGTH", "1000")),
            model_max_tokens=int(os.getenv("MODEL_MAX_TOKENS", "512")),
            device=os.getenv("DEVICE", "cpu"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            host=os.getenv("HOST", "0.0.0.0"),
            port=int(os.getenv("PORT", "8000")),
            model_cache_dir=cache_dir,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance constructed from environment variables."""
    return Settings.from_env()


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON without leaking raw input text."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        event_data = getattr(record, "event_data", None)
        if isinstance(event_data, dict):
            payload.update(event_data)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(log_level: str) -> None:
    """Configure structured JSON logging once for the application."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter(datefmt="%Y-%m-%dT%H:%M:%S%z"))
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(numeric_level)
