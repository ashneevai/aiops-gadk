"""Google Agent Development Kit entrypoint.

ADK discovers this module via `root_agent`. The root agent delegates operational
work to the LangGraph workflow tool so graph state, guardrails, and telemetry
remain deterministic and testable.
"""

from __future__ import annotations

from typing import Any

from .config import load_settings
from .graph import run_agent_workflow

SETTINGS = load_settings()


def run_vertex_langgraph_workflow(prompt: str) -> dict[str, Any]:
    """Run the guarded Vertex AI LangGraph workflow for an AIOps request."""

    return run_agent_workflow(prompt, settings=SETTINGS)


try:
    from google.adk.agents import Agent
except Exception as exc:  # pragma: no cover - import-time environment guard
    Agent = None  # type: ignore[assignment]
    _ADK_IMPORT_ERROR = exc
else:
    _ADK_IMPORT_ERROR = None


if Agent is not None:
    root_agent = Agent(
        name="aiops_gadk",
        model=SETTINGS.model,
        description=(
            "A Google ADK AIOps assistant backed by LangGraph, Vertex AI Gemini, "
            "Model Armor, and OpenTelemetry."
        ),
        instruction=(
            "You are an AIOps assistant. For every user request, call "
            "`run_vertex_langgraph_workflow` with the user's request. Return the "
            "tool's answer and preserve any safety or trace metadata that helps "
            "operators audit the response."
        ),
        tools=[run_vertex_langgraph_workflow],
    )
else:
    root_agent = None
