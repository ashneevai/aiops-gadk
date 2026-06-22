# aiops-gadk

Google Agent Development Kit (ADK) starter for an AIOps assistant with
LangGraph orchestration, Vertex AI Gemini, Model Armor guardrails, and
OpenTelemetry hooks for Google Cloud observability.

> This repository previously contained only a placeholder README. The current
> implementation provides a production-oriented scaffold that can host the
> existing business logic once it is added to the repo.

## Architecture

```text
Google ADK root_agent
        |
        v
ADK tool: run_vertex_langgraph_workflow(prompt)
        |
        v
LangGraph StateGraph
  1. sanitize prompt with Model Armor
  2. generate with Gemini on Vertex AI
  3. sanitize model response with Model Armor
  4. emit trace/log metadata
```

### Google Cloud services used

- **Google Agent Development Kit**: exposes `root_agent` for `adk run` /
  `adk web` and programmatic runner usage.
- **LangGraph**: owns deterministic workflow state and branching.
- **Vertex AI Gemini API**: model inference through the Google Gen AI SDK with
  `vertexai=True`.
- **Model Armor**: prompt and response sanitization with a configured template.
- **Cloud Trace / OpenTelemetry**: spans around graph nodes and Google Gen AI
  SDK calls.
- **Cloud Logging**: optional structured application logging.

## Repository layout

```text
src/aiops_gadk/
  agent.py       # ADK root_agent and ADK tool
  graph.py       # LangGraph workflow
  safety.py      # Model Armor prompt/response guard
  vertex.py      # Vertex AI Gemini client
  telemetry.py   # Cloud Trace, Cloud Logging, GenAI instrumentation
  config.py      # Environment-driven settings
  cli.py         # Local command-line runner
tests/
  test_config.py
  test_safety.py
  test_graph.py
deployment/
  cloud-run-service.yaml
```

## Prerequisites

1. A Google Cloud project with these APIs enabled:
   - Vertex AI API
   - Model Armor API
   - Cloud Trace API
   - Cloud Logging API
2. Application Default Credentials for local development, or a Cloud Run /
   Vertex AI service account in production.
3. A Model Armor template in the same region as the agent.

## Configuration

Copy `.env.example` and set the values for your project:

```bash
cp .env.example .env
```

Important variables:

- `GOOGLE_CLOUD_PROJECT`: Google Cloud project ID.
- `GOOGLE_CLOUD_LOCATION`: Vertex AI and Model Armor region.
- `VERTEX_AI_MODEL`: Gemini model name, defaults to `gemini-2.5-flash`.
- `MODEL_ARMOR_TEMPLATE_ID`: Model Armor template ID or full template resource.
- `ENABLE_CLOUD_TRACE`: set to `true` to export traces to Cloud Trace.
- `ENABLE_CLOUD_LOGGING`: set to `true` to route logs to Cloud Logging.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Run the LangGraph workflow directly:

```bash
python -m aiops_gadk.cli "Investigate elevated error rates in checkout"
```

Run through Google ADK:

```bash
adk run src/aiops_gadk
```

## Testing

```bash
pytest
```

The tests use fakes for Google Cloud clients. Tests that require optional
runtime dependencies are skipped automatically if those dependencies are not
installed.

## Deployment notes

`deployment/cloud-run-service.yaml` shows the environment variables and service
account shape for Cloud Run. In production, grant the service account the least
privileges required for:

- Vertex AI model invocation
- Model Armor template usage
- Cloud Trace writes
- Cloud Logging writes

Use Cloud Trace to inspect graph node spans, ADK request spans, and GenAI SDK
spans. Keep `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=false` unless
your data governance policy allows prompt/response payload capture.
