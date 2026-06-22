"""Model Armor guardrails for prompts and model responses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .config import Settings

SafetyStage = Literal["prompt", "response"]


class ModelArmorBlockedError(RuntimeError):
    """Raised when Model Armor blocks a prompt or model response."""

    def __init__(self, stage: SafetyStage, reason: str) -> None:
        super().__init__(f"Model Armor blocked {stage}: {reason}")
        self.stage = stage
        self.reason = reason


@dataclass(frozen=True)
class GuardResult:
    """Result returned by a safety guard."""

    text: str
    stage: SafetyStage
    checked: bool
    blocked: bool = False
    reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class PassthroughGuard:
    """No-op guard used when Model Armor is not configured."""

    def sanitize_prompt(self, text: str) -> GuardResult:
        return GuardResult(text=text, stage="prompt", checked=False)

    def sanitize_response(self, text: str) -> GuardResult:
        return GuardResult(text=text, stage="response", checked=False)


class ModelArmorGuard:
    """Guard prompts and responses with Google Cloud Model Armor."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any | None = None
        self._modelarmor: Any | None = None

    @property
    def enabled(self) -> bool:
        return bool(self._settings.model_armor_template_name)

    def sanitize_prompt(self, text: str) -> GuardResult:
        return self._sanitize(stage="prompt", text=text)

    def sanitize_response(self, text: str) -> GuardResult:
        return self._sanitize(stage="response", text=text)

    def _sanitize(self, *, stage: SafetyStage, text: str) -> GuardResult:
        template_name = self._settings.model_armor_template_name
        if not template_name:
            return GuardResult(text=text, stage=stage, checked=False)

        try:
            modelarmor = self._modelarmor_module()
            client = self._client_instance()
            data_item = modelarmor.DataItem(text=text)
            if stage == "prompt":
                request = modelarmor.SanitizeUserPromptRequest(
                    name=template_name,
                    user_prompt_data=data_item,
                )
                response = client.sanitize_user_prompt(request=request)
            else:
                request = modelarmor.SanitizeModelResponseRequest(
                    name=template_name,
                    model_response_data=data_item,
                )
                response = client.sanitize_model_response(request=request)
        except Exception as exc:
            if self._settings.model_armor_fail_open:
                return GuardResult(
                    text=text,
                    stage=stage,
                    checked=False,
                    reason=f"model_armor_unavailable: {exc}",
                    metadata={"fail_open": True},
                )
            raise

        blocked, reason = _blocked_by_model_armor(response)
        sanitized_text = _extract_sanitized_text(response) or text
        result = GuardResult(
            text=sanitized_text,
            stage=stage,
            checked=True,
            blocked=blocked,
            reason=reason,
            metadata={"template": template_name},
        )
        if result.blocked:
            raise ModelArmorBlockedError(stage=stage, reason=reason or "policy_violation")
        return result

    def _client_instance(self) -> Any:
        if self._client is not None:
            return self._client

        from google.api_core.client_options import ClientOptions

        modelarmor = self._modelarmor_module()
        self._client = modelarmor.ModelArmorClient(
            transport="rest",
            client_options=ClientOptions(
                api_endpoint=f"modelarmor.{self._settings.location}.rep.googleapis.com"
            ),
        )
        return self._client

    def _modelarmor_module(self) -> Any:
        if self._modelarmor is None:
            from google.cloud import modelarmor_v1

            self._modelarmor = modelarmor_v1
        return self._modelarmor


def build_guard(settings: Settings) -> ModelArmorGuard | PassthroughGuard:
    """Return the configured guard implementation."""

    guard = ModelArmorGuard(settings)
    if guard.enabled:
        return guard
    return PassthroughGuard()


def _blocked_by_model_armor(response: Any) -> tuple[bool, str | None]:
    result = getattr(response, "sanitization_result", None)
    if result is None:
        return False, None

    state = getattr(result, "filter_match_state", None)
    state_name = getattr(state, "name", str(state)).upper()
    if "MATCH_FOUND" not in state_name:
        return False, None

    return True, _summarize_filter_results(result)


def _summarize_filter_results(result: Any) -> str:
    filter_results = getattr(result, "filter_results", None)
    if not filter_results:
        return "policy_violation"

    matched_filters: list[str] = []
    items = filter_results.items() if hasattr(filter_results, "items") else []
    for key, value in items:
        match_state = getattr(value, "filter_match_state", None)
        match_state_name = getattr(match_state, "name", str(match_state)).upper()
        if "MATCH_FOUND" in match_state_name:
            matched_filters.append(str(key))

    return ",".join(matched_filters) if matched_filters else "policy_violation"


def _extract_sanitized_text(response: Any) -> str | None:
    """Best-effort extraction of text returned by Model Armor de-identification."""

    result = getattr(response, "sanitization_result", None)
    if result is None:
        return None

    filter_results = getattr(result, "filter_results", None)
    if not filter_results or not hasattr(filter_results, "values"):
        return None

    for filter_result in filter_results.values():
        text = _find_nested_text(filter_result)
        if text:
            return text
    return None


def _find_nested_text(value: Any, *, depth: int = 0) -> str | None:
    if depth > 6 or value is None:
        return None

    text = getattr(value, "text", None)
    if isinstance(text, str) and text:
        return text

    for attr in (
        "deidentify_result",
        "data",
        "sdp_filter_result",
        "pi_and_jailbreak_filter_result",
    ):
        nested = getattr(value, attr, None)
        found = _find_nested_text(nested, depth=depth + 1)
        if found:
            return found

    return None
