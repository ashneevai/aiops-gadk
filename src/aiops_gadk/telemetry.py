"""OpenTelemetry and Google Cloud logging setup."""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from .config import Settings

LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def configure_telemetry(settings: Settings) -> None:
    """Configure Cloud Trace, Cloud Logging, and GenAI SDK instrumentation.

    The function is intentionally best-effort. Local development and tests should
    still run when optional Google Cloud observability packages or credentials
    are unavailable.
    """

    if settings.capture_message_content:
        os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] = "true"

    _instrument_google_genai()

    if settings.enable_cloud_logging:
        _configure_cloud_logging(settings)

    if settings.enable_cloud_trace:
        _configure_cloud_trace(settings)


def _instrument_google_genai() -> None:
    try:
        from opentelemetry.instrumentation.google_genai import (  # type: ignore
            GoogleGenAiSdkInstrumentor,
        )
    except Exception as exc:  # pragma: no cover - optional dependency path
        LOGGER.debug("Google GenAI OpenTelemetry instrumentation unavailable: %s", exc)
        return

    try:
        GoogleGenAiSdkInstrumentor().instrument()
    except Exception as exc:  # pragma: no cover - duplicate instrumentation path
        LOGGER.debug("Google GenAI instrumentation was not applied: %s", exc)


def _configure_cloud_logging(settings: Settings) -> None:
    try:
        import google.cloud.logging  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency path
        LOGGER.warning("Cloud Logging package unavailable: %s", exc)
        return

    try:
        client = google.cloud.logging.Client(project=settings.project_id or None)
        client.setup_logging()
    except Exception as exc:  # pragma: no cover - credential/environment path
        LOGGER.warning("Cloud Logging setup failed: %s", exc)


def _configure_cloud_trace(settings: Settings) -> None:
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter  # type: ignore
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except Exception as exc:  # pragma: no cover - optional dependency path
        LOGGER.warning("Cloud Trace packages unavailable: %s", exc)
        return

    try:
        provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": settings.app_name,
                    "cloud.provider": "gcp",
                    "cloud.region": settings.location,
                    "gcp.project_id": settings.project_id,
                }
            )
        )
        exporter = CloudTraceSpanExporter(project_id=settings.project_id or None)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
    except Exception as exc:  # pragma: no cover - duplicate/credential path
        LOGGER.warning("Cloud Trace setup failed: %s", exc)
