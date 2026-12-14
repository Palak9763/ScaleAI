"""Automated unit and smoke tests for the ScaleAI sentiment inference API."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.inference import (
    InferenceError,
    ModelLoadError,
    PredictionResult,
    SentimentService,
)
from app.main import create_app
from app.schemas import PredictResponse


class FakeSentimentService:
    """Lightweight test double mimicking SentimentService without downloading weights."""

    def __init__(
        self,
        *,
        ready: bool = True,
        fail_on_load: bool = False,
        fail_on_predict: bool = False,
    ) -> None:
        self._ready = ready
        self._fail_on_load = fail_on_load
        self._fail_on_predict = fail_on_predict
        self.load_calls = 0
        self.predict_calls = 0

    @property
    def is_ready(self) -> bool:
        return self._ready

    def load_model(self) -> float:
        self.load_calls += 1
        if self._fail_on_load:
            raise ModelLoadError("Simulated model load failure")
        self._ready = True
        return 1.25

    def predict(self, text: str) -> PredictionResult:
        self.predict_calls += 1
        if self._fail_on_predict:
            raise InferenceError("Simulated internal runtime failure")
        lowered = text.lower()
        negative_cues = ("worst", "disappointing", "bad", "terrible", "hate")
        if any(cue in lowered for cue in negative_cues):
            return PredictionResult(
                sentiment="NEGATIVE",
                confidence=0.987654,
                inference_time_ms=12.34,
            )
        return PredictionResult(
            sentiment="POSITIVE",
            confidence=0.998123,
            inference_time_ms=10.5,
        )

    def unload(self) -> None:
        self._ready = False


@pytest.fixture()
def test_settings() -> Settings:
    """Provide deterministic test settings with a controlled input limit."""
    return Settings(
        app_name="ScaleAI Sentiment Inference API",
        app_version="0.1.0",
        app_env="test",
        model_name="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        max_input_length=100,
        model_max_tokens=128,
        device="cpu",
        log_level="INFO",
    )


@pytest.fixture()
def ready_client(test_settings: Settings, monkeypatch: pytest.MonkeyPatch):
    """TestClient backed by an already-ready FakeSentimentService."""
    monkeypatch.setenv("MAX_INPUT_LENGTH", str(test_settings.max_input_length))
    get_settings.cache_clear()
    service = FakeSentimentService(ready=True)
    app = create_app(settings=test_settings, inference_service=service)
    with TestClient(app) as client:
        yield client
    get_settings.cache_clear()


def test_root_endpoint_returns_200(ready_client: TestClient) -> None:
    response = ready_client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "ScaleAI Sentiment Inference API"
    assert body["version"] == "0.1.0"
    assert body["status"] == "running"


def test_health_endpoint_returns_200(ready_client: TestClient) -> None:
    response = ready_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_endpoint_returns_200_when_ready(ready_client: TestClient) -> None:
    response = ready_client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["model_loaded"] is True
    assert body["model"] == "distilbert/distilbert-base-uncased-finetuned-sst-2-english"


def test_readiness_endpoint_returns_503_when_model_unavailable(
    test_settings: Settings,
) -> None:
    unavailable_service = FakeSentimentService(ready=False, fail_on_load=True)
    app = create_app(settings=test_settings, inference_service=unavailable_service)
    with TestClient(app) as client:
        ready_response = client.get("/ready")
        assert ready_response.status_code == 503
        body = ready_response.json()
        assert body["status"] == "not_ready"
        assert body["model_loaded"] is False

        predict_response = client.post("/predict", json={"text": "I love this!"})
        assert predict_response.status_code == 503


def test_predict_valid_text_returns_prediction(ready_client: TestClient) -> None:
    response = ready_client.post("/predict", json={"text": "I love this product!"})
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"sentiment", "confidence", "inference_time_ms"}
    assert body["sentiment"] in {"POSITIVE", "NEGATIVE"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["inference_time_ms"] >= 0.0


def test_predict_positive_sentiment(ready_client: TestClient) -> None:
    response = ready_client.post(
        "/predict", json={"text": "I am extremely happy with the results."}
    )
    assert response.status_code == 200
    assert response.json()["sentiment"] == "POSITIVE"


def test_predict_negative_sentiment(ready_client: TestClient) -> None:
    response = ready_client.post(
        "/predict", json={"text": "This is the worst experience ever."}
    )
    assert response.status_code == 200
    assert response.json()["sentiment"] == "NEGATIVE"


def test_predict_rejects_empty_input(ready_client: TestClient) -> None:
    response = ready_client.post("/predict", json={"text": ""})
    assert response.status_code == 422


def test_predict_rejects_whitespace_only_input(ready_client: TestClient) -> None:
    response = ready_client.post("/predict", json={"text": "   \t\n  "})
    assert response.status_code == 422


def test_predict_rejects_missing_text_field(ready_client: TestClient) -> None:
    response = ready_client.post("/predict", json={})
    assert response.status_code == 422


@pytest.mark.parametrize(
    "invalid_text",
    [12345, True, ["hello"], {"nested": "value"}, None],
)
def test_predict_rejects_invalid_input_types(
    ready_client: TestClient, invalid_text: object
) -> None:
    response = ready_client.post("/predict", json={"text": invalid_text})
    assert response.status_code == 422


def test_predict_rejects_excessively_long_input(
    ready_client: TestClient, test_settings: Settings
) -> None:
    oversized = "a" * (test_settings.max_input_length + 1)
    response = ready_client.post("/predict", json={"text": oversized})
    assert response.status_code == 422


def test_confidence_score_validation() -> None:
    valid = PredictResponse(sentiment="POSITIVE", confidence=0.95, inference_time_ms=10.0)
    assert 0.0 <= valid.confidence <= 1.0

    with pytest.raises(ValidationError):
        PredictResponse(sentiment="POSITIVE", confidence=1.01, inference_time_ms=10.0)

    with pytest.raises(ValidationError):
        PredictResponse(sentiment="POSITIVE", confidence=-0.01, inference_time_ms=10.0)


def test_inference_latency_validation() -> None:
    valid = PredictResponse(sentiment="NEGATIVE", confidence=0.88, inference_time_ms=0.0)
    assert valid.inference_time_ms >= 0.0

    with pytest.raises(ValidationError):
        PredictResponse(sentiment="NEGATIVE", confidence=0.88, inference_time_ms=-1.5)


def test_predict_handles_model_inference_error(test_settings: Settings) -> None:
    failing_service = FakeSentimentService(ready=True, fail_on_predict=True)
    app = create_app(settings=test_settings, inference_service=failing_service)
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "I love this product!"})

    assert response.status_code == 500
    body = response.json()
    assert body["detail"] == "An internal error occurred during sentiment inference."
    assert "Traceback" not in response.text
    assert "Simulated internal runtime failure" not in response.text


def test_real_model_smoke_inference() -> None:
    """Real-model smoke test verifying end-to-end Hugging Face CPU inference."""
    get_settings.cache_clear()
    settings = Settings.from_env()
    service = SentimentService(
        model_name=settings.model_name,
        max_tokens=settings.model_max_tokens,
        device=settings.device,
        cache_dir=settings.model_cache_dir,
    )
    app = create_app(settings=settings, inference_service=service)
    with TestClient(app) as client:
        ready_res = client.get("/ready")
        assert ready_res.status_code == 200
        assert ready_res.json()["model_loaded"] is True

        pos_res = client.post("/predict", json={"text": "I love this product!"})
        assert pos_res.status_code == 200
        pos_body = pos_res.json()
        assert pos_body["sentiment"] == "POSITIVE"
        assert 0.5 < pos_body["confidence"] <= 1.0
        assert pos_body["inference_time_ms"] >= 0.0

        neg_res = client.post(
            "/predict", json={"text": "This is the worst experience ever."}
        )
        assert neg_res.status_code == 200
        neg_body = neg_res.json()
        assert neg_body["sentiment"] == "NEGATIVE"
        assert 0.5 < neg_body["confidence"] <= 1.0
        assert neg_body["inference_time_ms"] >= 0.0
