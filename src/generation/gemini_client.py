from __future__ import annotations

import logging
from typing import ClassVar, Generator

from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class GeminiAPIError(Exception):
    pass


class GeminiClient:
    MODEL: ClassVar[str] = "gemini-2.5-flash"
    MAX_TOKENS: ClassVar[int] = 2048

    def __init__(self, api_key: str, max_tokens: int = 2048, model: str | None = None) -> None:
        self._client = genai.Client(api_key=api_key)
        self._max_tokens = max_tokens
        if model:
            self.MODEL = model

    @retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=4, max=60))
    def generate(
        self,
        messages: list[dict],
        system: str,
        temperature: float = 0.2,
        stream: bool = False,
    ) -> str | Generator[str, None, None]:
        if stream:
            return self.generate_stream(messages, system, temperature)
        try:
            contents = self._build_contents(messages)
            response = self._client.models.generate_content(
                model=self.MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temperature,
                    max_output_tokens=self._max_tokens,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                ),
            )
            text = response.text
            logger.debug("Gemini response: %d chars", len(text))
            return text
        except Exception as exc:
            raise GeminiAPIError(f"Gemini API error: {exc}") from exc

    def generate_stream(
        self,
        messages: list[dict],
        system: str,
        temperature: float = 0.2,
    ) -> Generator[str, None, None]:
        try:
            contents = self._build_contents(messages)
            for chunk in self._client.models.generate_content_stream(
                model=self.MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temperature,
                    max_output_tokens=self._max_tokens,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                ),
            ):
                if chunk.text:
                    yield chunk.text
        except Exception as exc:
            raise GeminiAPIError(f"Gemini streaming error: {exc}") from exc

    def count_tokens(self, messages: list[dict], system: str) -> int:
        try:
            contents = self._build_contents(messages)
            response = self._client.models.count_tokens(
                model=self.MODEL,
                contents=contents,
            )
            return response.total_tokens
        except Exception as exc:
            raise GeminiAPIError(f"Token count error: {exc}") from exc

    def _build_contents(self, messages: list[dict]) -> list[types.Content]:
        contents = []
        for msg in messages:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part(text=msg["content"])],
                )
            )
        return contents
