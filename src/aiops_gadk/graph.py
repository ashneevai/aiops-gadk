"""LangGraph workflow for the AIOps agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NotRequired, Protocol, TypedDict

from opentelemetry import trace

from .config import Settings, load_settings
from .safety import GuardResult, ModelArmorBlockedError, build_guard
from .telemetry import configure_telemetry
from .vertex import TextGenerator, VertexGeminiClient

TRACER = trace.get_tracer(__name__)


class AgentState(TypedDict):
    """State passed through the LangGraph workflow."""

    user_input: str
    safe_input: NotRequired[str]
    llm_output: NotRequired[str]
    final_output: NotRequired[str]
    safety_checks: NotRequired[list[dict[str, Any]]]
    errors: NotRequired[list[str]]


class SafetyGuard(Protocol):
    """Safety guard interface used by graph nodes."""

    def sanitize_prompt(self, text: str) -> GuardResult:
        raise NotImplementedError

    def sanitize_response(self, text: str) -> GuardResult:
        raise NotImplementedError


@dataclass(frozen=True)
class AgentRuntime:
    """Runtime dependencies injected into graph nodes."""

    settings: Settings
    safety_guard: SafetyGuard
    text_generator: TextGenerator


def build_runtime(settings: Settings | None = None) -> AgentRuntime:
    """Build production runtime dependencies."""

    resolved_settings = settings or load_settings()
    configure_telemetry(resolved_settings)
    return AgentRuntime(
        settings=resolved_settings,
        safety_guard=build_guard(resolved_settings),
        text_generator=VertexGeminiClient(resolved_settings),
    )


def build_graph(runtime: AgentRuntime):
    """Compile the LangGraph workflow."""

    from langgraph.graph import END, START, StateGraph

    def guard_prompt(state: AgentState) -> dict[str, Any]:
        with TRACER.start_as_current_span("aiops.guard_prompt") as span:
            try:
                result = runtime.safety_guard.sanitize_prompt(state["user_input"])
            except ModelArmorBlockedError as exc:
                span.set_attribute("aiops.model_armor.blocked", True)
                span.set_attribute("aiops.model_armor.stage", exc.stage)
                return {
                    "final_output": "Request blocked by safety policy.",
                    "errors": [exc.reason],
                    "safety_checks": [
                        {
                            "stage": exc.stage,
                            "checked": True,
                            "blocked": True,
                            "reason": exc.reason,
                        }
                    ],
                }

            span.set_attribute("aiops.model_armor.checked", result.checked)
            return {
                "safe_input": result.text,
                "safety_checks": [_guard_to_metadata(result)],
            }

    def generate(state: AgentState) -> dict[str, Any]:
        with TRACER.start_as_current_span("aiops.generate_vertex_response") as span:
            prompt = _build_aiops_prompt(state["safe_input"])
            span.set_attribute("gen_ai.request.model", runtime.settings.model)
            response = runtime.text_generator.generate(prompt)
            return {"llm_output": response}

    def guard_response(state: AgentState) -> dict[str, Any]:
        with TRACER.start_as_current_span("aiops.guard_response") as span:
            try:
                result = runtime.safety_guard.sanitize_response(state["llm_output"])
            except ModelArmorBlockedError as exc:
                span.set_attribute("aiops.model_armor.blocked", True)
                span.set_attribute("aiops.model_armor.stage", exc.stage)
                return {
                    "final_output": "Response blocked by safety policy.",
                    "errors": [exc.reason],
                    "safety_checks": [
                        *state.get("safety_checks", []),
                        {
                            "stage": exc.stage,
                            "checked": True,
                            "blocked": True,
                            "reason": exc.reason,
                        },
                    ],
                }

            span.set_attribute("aiops.model_armor.checked", result.checked)
            return {
                "final_output": result.text,
                "safety_checks": [
                    *state.get("safety_checks", []),
                    _guard_to_metadata(result),
                ],
            }

    def route_after_prompt_guard(state: AgentState) -> str:
        return "blocked" if state.get("errors") else "generate"

    builder = StateGraph(AgentState)
    builder.add_node("guard_prompt", guard_prompt)
    builder.add_node("generate", generate)
    builder.add_node("guard_response", guard_response)
    builder.add_edge(START, "guard_prompt")
    builder.add_conditional_edges(
        "guard_prompt",
        route_after_prompt_guard,
        {"blocked": END, "generate": "generate"},
    )
    builder.add_edge("generate", "guard_response")
    builder.add_edge("guard_response", END)
    return builder.compile()


def run_agent_workflow(
    prompt: str,
    *,
    runtime: AgentRuntime | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run the guarded LangGraph workflow and return a serializable result."""

    if not prompt or not prompt.strip():
        raise ValueError("prompt must not be empty")

    resolved_runtime = runtime or build_runtime(settings)
    graph = build_graph(resolved_runtime)
    result = graph.invoke({"user_input": prompt.strip()})
    return {
        "answer": result.get("final_output", ""),
        "safety_checks": result.get("safety_checks", []),
        "errors": result.get("errors", []),
        "model": resolved_runtime.settings.model,
        "location": resolved_runtime.settings.location,
    }


def _build_aiops_prompt(user_input: str) -> str:
    return (
        "You are an AIOps assistant running on Google Vertex AI. "
        "Analyze the user's operational request, identify likely causes, "
        "recommend concrete next diagnostic steps, and call out any assumptions.\n\n"
        f"User request:\n{user_input}"
    )


def _guard_to_metadata(result: GuardResult) -> dict[str, Any]:
    return {
        "stage": result.stage,
        "checked": result.checked,
        "blocked": result.blocked,
        "reason": result.reason,
        **result.metadata,
    }
