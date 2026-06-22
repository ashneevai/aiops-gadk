"""Environment-driven settings for the ADK agent."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from os import environ

TRUE_VALUES = {"1", "true", "t", "yes", "y", "on"}


def _bool_from_env(value: str | None, *, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in TRUE_VALUES


def _float_from_env(value: str | None, *, default: float) -> float:
    if value is None or not value.strip():
        return default
    return float(value)


def _int_from_env(value: str | None, *, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value)


@dataclass(frozen=True)
class Settings:
    """Runtime settings shared by ADK, LangGraph, and Google Cloud clients."""

    project_id: str
    location: str = "us-central1"
    model: str = "gemini-2.5-flash"
    app_name: str = "aiops-gadk"
    model_armor_template_id: str | None = None
    model_armor_fail_open: bool = False
    enable_cloud_trace: bool = False
    enable_cloud_logging: bool = False
    capture_message_content: bool = False
    temperature: float = 0.2
    max_output_tokens: int = 2048

    @property
    def model_armor_template_name(self) -> str | None:
        """Return a full Model Armor template resource name if configured."""

        template = self.model_armor_template_id
        if not template:
            return None
        if template.startswith("projects/"):
            return template
        if not self.project_id:
            return None
        return (
            f"projects/{self.project_id}/locations/{self.location}/templates/{template}"
        )


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build settings from environment variables."""

    source = environ if env is None else env
    project_id = (
        source.get("GOOGLE_CLOUD_PROJECT")
        or source.get("GOOGLE_PROJECT_ID")
        or source.get("GCP_PROJECT")
        or ""
    )

    return Settings(
        project_id=project_id,
        location=source.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
        model=source.get("VERTEX_AI_MODEL", "gemini-2.5-flash"),
        app_name=source.get("ADK_APP_NAME", "aiops-gadk"),
        model_armor_template_id=source.get("MODEL_ARMOR_TEMPLATE_ID") or None,
        model_armor_fail_open=_bool_from_env(
            source.get("MODEL_ARMOR_FAIL_OPEN"),
            default=False,
        ),
        enable_cloud_trace=_bool_from_env(source.get("ENABLE_CLOUD_TRACE")),
        enable_cloud_logging=_bool_from_env(source.get("ENABLE_CLOUD_LOGGING")),
        capture_message_content=_bool_from_env(
            source.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"),
            default=False,
        ),
        temperature=_float_from_env(
            source.get("VERTEX_AI_TEMPERATURE"),
            default=0.2,
        ),
        max_output_tokens=_int_from_env(
            source.get("VERTEX_AI_MAX_OUTPUT_TOKENS"),
            default=2048,
        ),
    )
