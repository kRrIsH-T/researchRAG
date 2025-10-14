from __future__ import annotations

import logging
from typing import ClassVar, Generator

import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class ClaudeAPIError(Exception):
    pass


class ClaudeClient:
    MODEL: ClassVar[str] = "claude-sonnet-4-20250514"
    MAX_TOKENS: ClassVar[int] = 2048

    def __init__(self, api_key: str, max_tokens: int = 2048) -> None:
        self._client = anthropic.Anthropic(api_key=api_key)
        self._max_tokens = max_tokens

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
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
            response = self._client.messages.create(
                model=self.MODEL,
                max_tokens=self._max_tokens,
                system=system,
                messages=messages,
                temperature=temperature,
            )
            text = response.content[0].text
            logger.debug("Claude response: %d chars", len(text))
            return text
        except anthropic.APIError as exc:
            raise ClaudeAPIError(f"Claude API error: {exc}") from exc

    def generate_stream(
        self,
        messages: list[dict],
        system: str,
        temperature: float = 0.2,
    ) -> Generator[str, None, None]:
        try:
            with self._client.messages.stream(
                model=self.MODEL,
                max_tokens=self._max_tokens,
                system=system,
                messages=messages,
                temperature=temperature,
            ) as stream:
                for text_delta in stream.text_stream:
                    yield text_delta
        except anthropic.APIError as exc:
            raise ClaudeAPIError(f"Claude streaming error: {exc}") from exc

    def count_tokens(self, messages: list[dict], system: str) -> int:
        try:
            response = self._client.messages.count_tokens(
                model=self.MODEL,
                system=system,
                messages=messages,
            )
            return response.input_tokens
        except anthropic.APIError as exc:
            raise ClaudeAPIError(f"Token count error: {exc}") from exc
