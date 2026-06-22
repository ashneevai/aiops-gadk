# Google ADK, LangGraph, and Vertex AI LLMOps architecture

## Runtime flow

1. **ADK receives a user turn**
   - `src/aiops_gadk/agent.py` exports `root_agent`.
   - The ADK agent is intentionally thin and calls
     `run_vertex_langgraph_workflow`.

2. **LangGraph owns deterministic orchestration**
   - `guard_prompt` calls Model Armor before any model invocation.
   - `generate` calls Gemini through Vertex AI.
   - `guard_response` calls Model Armor on generated output.
   - Conditional edges stop execution if a prompt is blocked.

3. **Vertex AI provides model serving**
   - The Google Gen AI SDK client is created with `vertexai=True`.
   - Project, location, model, temperature, and token limits come from
     environment variables.

4. **Model Armor enforces safety**
   - `MODEL_ARMOR_TEMPLATE_ID` can be a template ID or full template resource.
   - Prompt and response sanitization use the regional Model Armor endpoint.
   - `MODEL_ARMOR_FAIL_OPEN=false` is the recommended production setting.

5. **Observability and traceability**
   - `ENABLE_CLOUD_TRACE=true` exports OpenTelemetry spans to Cloud Trace.
   - `opentelemetry-instrumentation-google-genai` emits spans for GenAI SDK
     model calls.
   - `ENABLE_CLOUD_LOGGING=true` routes Python logs to Cloud Logging.
   - Safety metadata is returned with every workflow result for audit trails.

## Production hardening checklist

- Create separate Model Armor templates for development and production.
- Keep prompt/response payload capture disabled unless approved by security and
  data governance.
- Grant the runtime service account least-privilege IAM roles for Vertex AI,
  Model Armor, Cloud Trace, and Cloud Logging.
- Store non-secret configuration in Cloud Run environment variables and secrets
  in Secret Manager.
- Add domain-specific tools as additional LangGraph nodes rather than embedding
  side effects inside prompts.
