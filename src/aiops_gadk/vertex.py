"""Vertex AI Gemini client."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .config import Settings


class TextGenerator(Protocol):
    """Protocol implemented by model clients used by the graph."""

    def generate(self, prompt: str) -> str:
        """Generate a text response for a prompt."""


@dataclass
class VertexGeminiClient:
    """Generate content with Gemini through Vertex AI."""

    settings: Settings

    def __post_init__(self) -> None:
        self._client = None
        self._types = None

    def generate(self, prompt: str) -> str:
        if not self.settings.project_id:
            raise ValueError("GOOGLE_CLOUD_PROJECT is required for Vertex AI generation.")

        client = self._client_instance()
        types = self._types_module()
        response = client.models.generate_content(
            model=self.settings.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=self.settings.temperature,
                max_output_tokens=self.settings.max_output_tokens,
            ),
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Vertex AI returned an empty response.")
        return text

    def _client_instance(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(
                vertexai=True,
                project=self.settings.project_id,
                location=self.settings.location,
            )
        return self._client

    def _types_module(self):
        if self._types is None:
            from google.genai import types

            self._types = types
        return self._types
