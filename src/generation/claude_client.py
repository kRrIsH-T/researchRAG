from __future__ import annotations

import logging
import re
import time
from collections.abc import Generator
from typing import ClassVar

import anthropic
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


class ClaudeAPIError(LLMProviderError):
    pass


class ClaudeClient:
    MODEL: ClassVar[str] = "claude-sonnet-4-20250514"
    MAX_TOKENS: ClassVar[int] = 2048

    def __init__(
        self,
        api_key: str,
        max_tokens: int = 2048,
        input_cost_per_million: float = 3.0,
        output_cost_per_million: float = 15.0,
    ) -> None:
        self._client = anthropic.Anthropic(api_key=api_key)
        self._max_tokens = max_tokens
        self._input_cost = input_cost_per_million
        self._output_cost = output_cost_per_million
        self.last_usage: LLMUsage | None = None

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def model_name(self) -> str:
        return self.MODEL

    def _classify_error(self, exc: Exception) -> LLMProviderError:
        status = getattr(exc, "status_code", None)
        message = str(exc)
        retry_match = re.search(r"retry-after[^0-9]*(\d+)", message, re.IGNORECASE)
        retry_after = int(retry_match.group(1)) if retry_match else None
        kwargs = {"provider": self.provider_name, "status_code": status, "retry_after": retry_after}
        if isinstance(exc, anthropic.AuthenticationError) or status in (401, 403):
            return LLMAuthenticationError(message, **kwargs)
        if isinstance(exc, anthropic.RateLimitError) or status == 429:
            return LLMQuotaError(message, **kwargs)
        if isinstance(exc, anthropic.APITimeoutError) or status in (408, 504):
            return LLMTimeoutError(message, **kwargs)
        if isinstance(exc, anthropic.APIConnectionError | anthropic.InternalServerError) or status in (500, 502, 503):
            return LLMTransientError(message, **kwargs)
        return ClaudeAPIError(message, **kwargs)

    def _record_usage(self, response, latency: float) -> None:
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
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
        wait=wait_exponential(min=1, max=8),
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
            response = self._client.messages.create(
                model=self.MODEL,
                max_tokens=self._max_tokens,
                system=system,
                messages=messages,
                temperature=temperature,
            )
            text = response.content[0].text
            self._record_usage(response, time.perf_counter() - started)
            logger.debug("Claude response: %d chars", len(text))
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
        try:
            with self._client.messages.stream(
                model=self.MODEL,
                max_tokens=self._max_tokens,
                system=system,
                messages=messages,
                temperature=temperature,
            ) as stream:
                yield from stream.text_stream
                final_message = stream.get_final_message()
                self._record_usage(final_message, time.perf_counter() - started)
        except Exception as exc:
            if isinstance(exc, LLMProviderError):
                raise
            raise self._classify_error(exc) from exc

    def count_tokens(self, messages: list[dict], system: str) -> int:
        try:
            response = self._client.messages.count_tokens(
                model=self.MODEL,
                system=system,
                messages=messages,
            )
            return response.input_tokens
        except Exception as exc:
            if isinstance(exc, LLMProviderError):
                raise
            raise self._classify_error(exc) from exc
