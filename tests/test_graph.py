import pytest

pytest.importorskip("langgraph")
pytest.importorskip("opentelemetry")

from aiops_gadk.config import Settings
from aiops_gadk.graph import AgentRuntime, run_agent_workflow
from aiops_gadk.safety import GuardResult, ModelArmorBlockedError


class FakeGuard:
    def sanitize_prompt(self, text: str) -> GuardResult:
        return GuardResult(text=f"safe:{text}", stage="prompt", checked=True)

    def sanitize_response(self, text: str) -> GuardResult:
        return GuardResult(text=f"checked:{text}", stage="response", checked=True)


class BlockingGuard(FakeGuard):
    def sanitize_prompt(self, text: str) -> GuardResult:
        raise ModelArmorBlockedError(stage="prompt", reason="jailbreak")


class FakeGenerator:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "root cause summary"


def test_workflow_sanitizes_prompt_generates_and_sanitizes_response() -> None:
    generator = FakeGenerator()
    runtime = AgentRuntime(
        settings=Settings(project_id="project"),
        safety_guard=FakeGuard(),
        text_generator=generator,
    )

    result = run_agent_workflow("high latency", runtime=runtime)

    assert result["answer"] == "checked:root cause summary"
    assert "safe:high latency" in generator.prompts[0]
    assert [check["stage"] for check in result["safety_checks"]] == ["prompt", "response"]


def test_workflow_stops_when_prompt_is_blocked() -> None:
    generator = FakeGenerator()
    runtime = AgentRuntime(
        settings=Settings(project_id="project"),
        safety_guard=BlockingGuard(),
        text_generator=generator,
    )

    result = run_agent_workflow("blocked", runtime=runtime)

    assert result["answer"] == "Request blocked by safety policy."
    assert result["errors"] == ["jailbreak"]
    assert generator.prompts == []
