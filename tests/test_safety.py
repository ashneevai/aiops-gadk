from aiops_gadk.config import Settings
from aiops_gadk.safety import (
    PassthroughGuard,
    _blocked_by_model_armor,
    _extract_sanitized_text,
    build_guard,
)


class _EnumValue:
    name = "MATCH_FOUND"


class _FilterValue:
    filter_match_state = _EnumValue()


class _SanitizationResult:
    filter_match_state = _EnumValue()
    filter_results = {"rai": _FilterValue()}


class _Response:
    sanitization_result = _SanitizationResult()


class _Data:
    def __init__(self, text: str) -> None:
        self.text = text


class _DeidentifyResult:
    data = _Data("redacted text")


class _SdpResult:
    deidentify_result = _DeidentifyResult()


class _SanitizedFilterValue:
    sdp_filter_result = _SdpResult()


class _SanitizedResult:
    filter_results = {"sdp": _SanitizedFilterValue()}


class _SanitizedResponse:
    sanitization_result = _SanitizedResult()


def test_build_guard_without_template_uses_passthrough() -> None:
    guard = build_guard(Settings(project_id="project"))

    assert isinstance(guard, PassthroughGuard)
    assert guard.sanitize_prompt("hello").text == "hello"


def test_blocked_by_model_armor_summarizes_matching_filters() -> None:
    blocked, reason = _blocked_by_model_armor(_Response())

    assert blocked is True
    assert reason == "rai"


def test_extract_sanitized_text_from_nested_deidentify_result() -> None:
    assert _extract_sanitized_text(_SanitizedResponse()) == "redacted text"
