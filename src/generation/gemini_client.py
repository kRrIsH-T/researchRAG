from __future__ import annotations

import logging
import re
import time
from collections.abc import Generator
from typing import ClassVar

from google import genai
from google.genai import types
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.generation.errors import (
    LLMAuthenticationError,
    LLMProviderError,
    LLMQuotaError,
    LLMTimeoutError,
    LLMTransientError,
)
from src.generation.usage import LLMUsage

logger = logging.getLogger(__name__)


class GeminiAPIError(LLMProviderError):
    pass


class GeminiClient:
    MODEL: ClassVar[str] = "gemini-2.5-flash"
    MAX_TOKENS: ClassVar[int] = 2048

    def __init__(
        self,
        api_key: str,
        max_tokens: int = 2048,
        model: str | None = None,
        input_cost_per_million: float = 0.0,
        output_cost_per_million: float = 0.0,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._max_tokens = max_tokens
        if model:
            self.MODEL = model
        self._input_cost = input_cost_per_million
        self._output_cost = output_cost_per_million
        self.last_usage: LLMUsage | None = None

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self.MODEL

    def _classify_error(self, exc: Exception) -> LLMProviderError:
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        message = str(exc)
        if status is None:
            match = re.search(r"\b(401|403|408|429|500|502|503|504)\b", message)
            status = int(match.group(1)) if match else None
        retry_match = re.search(r"(?:retry(?:Delay| in)?['\": ]+)(\d+)", message, re.IGNORECASE)
        retry_after = int(retry_match.group(1)) if retry_match else None
        kwargs = {"provider": self.provider_name, "status_code": status, "retry_after": retry_after}
        if status in (401, 403):
            return LLMAuthenticationError(message, **kwargs)
        if status == 429:
            return LLMQuotaError(message, **kwargs)
        if status in (408, 504) or isinstance(exc, TimeoutError):
            return LLMTimeoutError(message, **kwargs)
        if status in (500, 502, 503):
            return LLMTransientError(message, **kwargs)
        return GeminiAPIError(message, **kwargs)

    def _record_usage(self, response, latency: float) -> None:
        metadata = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(metadata, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(metadata, "candidates_token_count", 0) or 0)
        cost = (
            input_tokens * self._input_cost + output_tokens * self._output_cost
        ) / 1_000_000
        self.last_usage = LLMUsage(
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            latency_seconds=latency,
            cost_available=bool(self._input_cost or self._output_cost),
        )

    @retry(
        retry=retry_if_exception_type((LLMTransientError, LLMTimeoutError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def generate(
        self,
        messages: list[dict],
        system: str,
        temperature: float = 0.2,
        stream: bool = False,
    ) -> str | Generator[str, None, None]:
        if stream:
            return self.generate_stream(messages, system, temperature)
        started = time.perf_counter()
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
            self._record_usage(response, time.perf_counter() - started)
            logger.debug("Gemini response: %d chars", len(text))
            return text
        except Exception as exc:
            if isinstance(exc, LLMProviderError):
                raise
            raise self._classify_error(exc) from exc

    def generate_stream(
        self,
        messages: list[dict],
        system: str,
        temperature: float = 0.2,
    ) -> Generator[str, None, None]:
        started = time.perf_counter()
        last_chunk = None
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
                last_chunk = chunk
                if chunk.text:
                    yield chunk.text
            if last_chunk is not None:
                self._record_usage(last_chunk, time.perf_counter() - started)
        except Exception as exc:
            if isinstance(exc, LLMProviderError):
                raise
            raise self._classify_error(exc) from exc

    def count_tokens(self, messages: list[dict], system: str) -> int:
        try:
            contents = self._build_contents(messages)
            response = self._client.models.count_tokens(
                model=self.MODEL,
                contents=contents,
            )
            return response.total_tokens
        except Exception as exc:
            if isinstance(exc, LLMProviderError):
                raise
            raise self._classify_error(exc) from exc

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
