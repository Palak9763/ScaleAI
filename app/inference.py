"""Stateless Hugging Face sentiment analysis inference service."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested before the model is initialized."""


class ModelLoadError(RuntimeError):
    """Raised when loading the tokenizer or model weights fails."""


class InferenceError(RuntimeError):
    """Raised when tokenization or forward-pass execution fails."""


@dataclass(frozen=True)
class PredictionResult:
    """Immutable container for a single sentiment prediction."""

    sentiment: str
    confidence: float
    inference_time_ms: float


class SentimentService:
    """Stateless CPU-based sentiment classifier backed by Hugging Face Transformers."""

    def __init__(
        self,
        model_name: str,
        max_tokens: int = 512,
        device: str = "cpu",
        cache_dir: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.device_name = device
        self.cache_dir = cache_dir
        self._device = torch.device(device)
        self._tokenizer: Optional[Any] = None
        self._model: Optional[Any] = None
        self.startup_load_time_ms: Optional[float] = None

    @property
    def is_ready(self) -> bool:
        """Return True when both tokenizer and model are loaded in memory."""
        return self._tokenizer is not None and self._model is not None

    def load_model(self) -> float:
        """Load tokenizer and model once per process and switch to evaluation mode."""
        if self.is_ready and self.startup_load_time_ms is not None:
            logger.info(
                "Model already loaded; reusing cached instance.",
                extra={"event_data": {"event": "model_reuse", "model": self.model_name}},
            )
            return self.startup_load_time_ms

        start = time.perf_counter()
        logger.info(
            "Initializing sentiment model and tokenizer.",
            extra={
                "event_data": {
                    "event": "model_load_start",
                    "model": self.model_name,
                    "device": self.device_name,
                    "cache_dir": self.cache_dir or "default",
                }
            },
        )
        try:
            load_kwargs: dict[str, Any] = {}
            if self.cache_dir:
                load_kwargs["cache_dir"] = self.cache_dir

            tokenizer = AutoTokenizer.from_pretrained(self.model_name, **load_kwargs)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, **load_kwargs
            )
            model.to(self._device)
            model.eval()
        except Exception as exc:
            self._tokenizer = None
            self._model = None
            logger.exception(
                "Failed to load sentiment model.",
                extra={"event_data": {"event": "model_load_failed", "model": self.model_name}},
            )
            raise ModelLoadError(f"Unable to initialize model '{self.model_name}'.") from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        self._tokenizer = tokenizer
        self._model = model
        self.startup_load_time_ms = elapsed_ms

        logger.info(
            "Sentiment model initialized successfully.",
            extra={
                "event_data": {
                    "event": "model_load_complete",
                    "model": self.model_name,
                    "device": self.device_name,
                    "load_time_ms": elapsed_ms,
                }
            },
        )
        return elapsed_ms

    def predict(self, text: str) -> PredictionResult:
        """Run stateless CPU inference on a single validated text string."""
        if not self.is_ready or self._tokenizer is None or self._model is None:
            raise ModelNotReadyError("Inference model is not initialized.")

        start = time.perf_counter()
        try:
            encoded = self._tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_tokens,
            )
            inputs = {key: tensor.to(self._device) for key, tensor in encoded.items()}
            token_count = int(inputs["input_ids"].shape[-1]) if "input_ids" in inputs else 0

            with torch.inference_mode():
                outputs = self._model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=-1)
                confidence_tensor, predicted_idx_tensor = torch.max(probabilities, dim=-1)

            predicted_idx = int(predicted_idx_tensor.item())
            raw_label = self._model.config.id2label.get(predicted_idx, str(predicted_idx))
            sentiment = str(raw_label).upper()
            confidence = round(min(max(float(confidence_tensor.item()), 0.0), 1.0), 6)
            elapsed_ms = round(max((time.perf_counter() - start) * 1000.0, 0.0), 3)
        except ModelNotReadyError:
            raise
        except Exception as exc:
            logger.exception(
                "Sentiment inference failed.",
                extra={
                    "event_data": {
                        "event": "inference_failed",
                        "text_length": len(text),
                    }
                },
            )
            raise InferenceError("Model inference failed.") from exc

        logger.info(
            "Inference completed.",
            extra={
                "event_data": {
                    "event": "inference_completed",
                    "text_length": len(text),
                    "token_count": token_count,
                    "sentiment": sentiment,
                    "confidence": confidence,
                    "inference_time_ms": elapsed_ms,
                }
            },
        )
        return PredictionResult(
            sentiment=sentiment,
            confidence=confidence,
            inference_time_ms=elapsed_ms,
        )

    def unload(self) -> None:
        """Release model and tokenizer references during application shutdown."""
        self._model = None
        self._tokenizer = None
        logger.info(
            "Inference model resources released.",
            extra={"event_data": {"event": "model_unloaded", "model": self.model_name}},
        )
