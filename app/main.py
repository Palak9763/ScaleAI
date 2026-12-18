
"""FastAPI entrypoint and lifecycle management for ScaleAI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from prometheus_client import CollectorRegistry, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from app.config import Settings, configure_logging, get_settings
from app.inference import (
    InferenceError,
    ModelLoadError,
    ModelNotReadyError,
    SentimentService,
)
from app.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
    RootResponse,
)

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    inference_service: SentimentService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with lifespan management."""

    app_settings = settings or get_settings()
    configure_logging(app_settings.log_level)

    # Prometheus registry for this application instance.
    registry = CollectorRegistry()

    # Custom metric for AI model inference latency.
    inference_latency = Histogram(
        "scaleai_inference_duration_seconds",
        "Duration of successful AI model inference in seconds",
        buckets=(
            0.01, 0.025, 0.05, 0.1, 0.25,
            0.5, 1.0, 2.5, 5.0, 10.0,
        ),
        registry=registry,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        service = inference_service or SentimentService(
            model_name=app_settings.model_name,
            max_tokens=app_settings.model_max_tokens,
            device=app_settings.device,
            cache_dir=app_settings.model_cache_dir,
        )

        fastapi_app.state.settings = app_settings
        fastapi_app.state.inference_service = service

        if not service.is_ready:
            try:
                await run_in_threadpool(service.load_model)
            except ModelLoadError:
                logger.error(
                    "Application started without an initialized model; "
                    "readiness will report 503.",
                    extra={
                        "event_data": {
                            "event": "startup_degraded",
                            "model": app_settings.model_name,
                        }
                    },
                )

        yield

        service.unload()

    application = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="Stateless CPU sentiment analysis inference API for ScaleAI.",
        lifespan=lifespan,
    )

    application.state.settings = app_settings
    application.state.inference_service = inference_service

    @application.get(
        "/",
        response_model=RootResponse,
        tags=["Service"],
    )
    def read_root(request: Request) -> RootResponse:
        """Return basic service metadata and running status."""

        cfg: Settings = request.app.state.settings

        return RootResponse(
            name=cfg.app_name,
            version=cfg.app_version,
            status="running",
        )

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["Probes"],
    )
    def health_check() -> HealthResponse:
        """Lightweight liveness probe confirming the API process is responsive."""

        return HealthResponse(status="alive")

    @application.get(
        "/ready",
        response_model=ReadyResponse,
        responses={
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ReadyResponse
            }
        },
        tags=["Probes"],
    )
    def readiness_check(request: Request) -> ReadyResponse | JSONResponse:
        """Readiness probe verifying that the AI model is loaded in memory."""

        cfg: Settings = request.app.state.settings

        service: SentimentService | None = getattr(
            request.app.state,
            "inference_service",
            None,
        )

        ready = bool(service and service.is_ready)

        payload = ReadyResponse(
            status="ready" if ready else "not_ready",
            model=cfg.model_name,
            model_loaded=ready,
        )

        if not ready:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )

        return payload

    @application.post(
        "/predict",
        response_model=PredictResponse,
        tags=["Inference"],
    )
    def predict_sentiment(
        payload: PredictRequest,
        request: Request,
    ) -> PredictResponse:
        """Classify text sentiment using the preloaded inference model.

        Defined as a synchronous route so FastAPI runs CPU-bound inference in
        AnyIO's worker threadpool without blocking the asyncio event loop.
        """

        service: SentimentService | None = getattr(
            request.app.state,
            "inference_service",
            None,
        )

        if service is None or not service.is_ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not ready to serve predictions.",
            )

        try:
            result = service.predict(payload.text)

        except ModelNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not ready to serve predictions.",
            ) from exc

        except InferenceError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An internal error occurred during sentiment inference.",
            ) from exc

        # Record successful model inference latency.
        # Convert milliseconds into seconds for Prometheus.
        inference_latency.observe(
            result.inference_time_ms / 1000.0
        )

        return PredictResponse(
            sentiment=result.sentiment,
            confidence=result.confidence,
            inference_time_ms=result.inference_time_ms,
        )

    # Automatic HTTP request monitoring.
    Instrumentator(
        registry=registry,
        excluded_handlers=[
            "/metrics",
            "/health",
            "/ready",
        ],
        should_ignore_untemplated=True,
    ).instrument(application).expose(
        application,
        endpoint="/metrics",
        include_in_schema=False,
    )

    return application


app = create_app()
