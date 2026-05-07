from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Generator
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from src.generation.errors import (
    LLMAuthenticationError,
    LLMProviderError,
    LLMQuotaError,
    LLMUnavailableError,
)
from src.generation.usage import LLMUsage, usage_tracker


class LLMClient(Protocol):
    provider_name: str
    model_name: str
    last_usage: LLMUsage | None

    def generate(self, messages: list[dict], system: str, temperature: float = 0.2, stream: bool = False): ...
    def generate_stream(self, messages: list[dict], system: str, temperature: float = 0.2) -> Generator[str, None, None]: ...
    def count_tokens(self, messages: list[dict], system: str) -> int: ...


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    recovery_seconds: int = 60
    failures: int = 0
    opened_at: float | None = None
    open_seconds: int | None = None

    def allow_request(self) -> bool:
        if self.opened_at is None:
            return True
        recovery = self.open_seconds or self.recovery_seconds
        if time.monotonic() - self.opened_at >= recovery:
            self.failures = max(self.failure_threshold - 1, 0)
            self.opened_at = None
            self.open_seconds = None
            return True
        return False

    def success(self) -> None:
        self.failures = 0
        self.opened_at = None
        self.open_seconds = None

    def failure(self, *, force_open: bool = False, retry_after: int | None = None) -> None:
        self.failures += 1
        if force_open or self.failures >= self.failure_threshold:
            self.opened_at = time.monotonic()
            self.open_seconds = max(retry_after or self.recovery_seconds, 1)

    def snapshot(self) -> dict:
        return {
            "state": "open" if self.opened_at is not None else "closed",
            "failures": self.failures,
            "retry_after": (
                max(
                    0,
                    int((self.open_seconds or self.recovery_seconds) - (time.monotonic() - self.opened_at)),
                )
                if self.opened_at is not None
                else None
            ),
        }


class QuotaCounter:
    def __init__(self, per_minute: int = 0, per_day: int = 0) -> None:
        self.per_minute = max(per_minute, 0)
        self.per_day = max(per_day, 0)
        self._minute: deque[float] = deque()
        self._day = date.today()
        self._daily_count = 0
        self._lock = threading.Lock()

    def consume(self, provider: str) -> None:
        now = time.monotonic()
        today = date.today()
        with self._lock:
            if today != self._day:
                self._day = today
                self._daily_count = 0
            while self._minute and now - self._minute[0] >= 60:
                self._minute.popleft()
            if self.per_minute and len(self._minute) >= self.per_minute:
                retry_after = max(1, int(60 - (now - self._minute[0])))
                raise LLMQuotaError(
                    "Local per-minute provider quota reached",
                    provider=provider,
                    status_code=429,
                    retry_after=retry_after,
                )
            if self.per_day and self._daily_count >= self.per_day:
                raise LLMQuotaError(
                    "Local daily provider quota reached",
                    provider=provider,
                    status_code=429,
                    retry_after=86400,
                )
            self._minute.append(now)
            self._daily_count += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "per_minute_limit": self.per_minute,
                "per_day_limit": self.per_day,
                "minute_count": len(self._minute),
                "daily_count": self._daily_count,
            }


class ResilientLLMClient:
    """Provider router with fallback, circuit breaking, quotas, and usage tracking."""

    def __init__(
        self,
        clients: list[LLMClient],
        *,
        failure_threshold: int = 3,
        recovery_seconds: int = 60,
        per_minute_limit: int = 0,
        per_day_limit: int = 0,
    ) -> None:
        self._clients = clients
        self._breakers = {
            c.provider_name: CircuitBreaker(failure_threshold, recovery_seconds) for c in clients
        }
        self._quotas = {
            c.provider_name: QuotaCounter(per_minute_limit, per_day_limit) for c in clients
        }
        self._last_errors: dict[str, LLMProviderError] = {}
        self.last_usage: LLMUsage | None = None
        self.last_provider: str = clients[0].provider_name if clients else "none"

    @property
    def provider_name(self) -> str:
        return self.last_provider

    @property
    def model_name(self) -> str:
        for client in self._clients:
            if client.provider_name == self.last_provider:
                return client.model_name
        return self._clients[0].model_name if self._clients else "unconfigured"

    @property
    def MODEL(self) -> str:
        return self.model_name

    def generate(
        self,
        messages: list[dict],
        system: str,
        temperature: float = 0.2,
        stream: bool = False,
    ):
        if stream:
            return self.generate_stream(messages, system, temperature)
        errors: list[LLMProviderError] = []
        for client in self._clients:
            breaker = self._breakers[client.provider_name]
            if not breaker.allow_request():
                previous = self._last_errors.get(client.provider_name)
                if previous:
                    errors.append(previous)
                continue
            try:
                self._quotas[client.provider_name].consume(client.provider_name)
                result = client.generate(messages, system, temperature)
                breaker.success()
                self._last_errors.pop(client.provider_name, None)
                self.last_provider = client.provider_name
                self.last_usage = client.last_usage
                if self.last_usage:
                    usage_tracker.record(self.last_usage)
                return result
            except LLMProviderError as exc:
                errors.append(exc)
                self._last_errors[client.provider_name] = exc
                breaker.failure(
                    force_open=isinstance(exc, LLMQuotaError | LLMAuthenticationError),
                    retry_after=exc.retry_after,
                )
        retry_values = [e.retry_after for e in errors if e.retry_after]
        retry_after = min(retry_values) if retry_values else None
        if errors and all(isinstance(e, LLMQuotaError) for e in errors):
            raise LLMQuotaError(
                "All configured LLM providers are quota-limited",
                provider="all",
                status_code=429,
                retry_after=retry_after,
            )
        raise LLMUnavailableError(
            "No configured LLM provider is currently available",
            errors=errors,
            retry_after=retry_after,
        )

    def generate_stream(
        self,
        messages: list[dict],
        system: str,
        temperature: float = 0.2,
    ) -> Generator[str, None, None]:
        # Select a provider before response headers are sent. Mid-stream failures are
        # emitted by the API as SSE errors because replaying partial text is unsafe.
        errors: list[LLMProviderError] = []
        for client in self._clients:
            breaker = self._breakers[client.provider_name]
            if not breaker.allow_request():
                previous = self._last_errors.get(client.provider_name)
                if previous:
                    errors.append(previous)
                continue
            try:
                self._quotas[client.provider_name].consume(client.provider_name)
                self.last_provider = client.provider_name
                yield from client.generate_stream(messages, system, temperature)
                breaker.success()
                self._last_errors.pop(client.provider_name, None)
                self.last_usage = client.last_usage
                if self.last_usage:
                    usage_tracker.record(self.last_usage)
                return
            except LLMProviderError as exc:
                errors.append(exc)
                self._last_errors[client.provider_name] = exc
                breaker.failure(
                    force_open=isinstance(exc, LLMQuotaError | LLMAuthenticationError),
                    retry_after=exc.retry_after,
                )
        retry_values = [error.retry_after for error in errors if error.retry_after]
        retry_after = min(retry_values) if retry_values else None
        if errors and all(isinstance(error, LLMQuotaError) for error in errors):
            raise LLMQuotaError(
                "All configured LLM providers are quota-limited",
                provider="all",
                status_code=429,
                retry_after=retry_after,
            )
        raise LLMUnavailableError(
            "No configured LLM provider is available for streaming",
            errors=errors,
            retry_after=retry_after,
        )

    def count_tokens(self, messages: list[dict], system: str) -> int:
        for client in self._clients:
            if self._breakers[client.provider_name].allow_request():
                return client.count_tokens(messages, system)
        raise LLMUnavailableError("No provider is available for token counting")

    def health(self) -> dict:
        return {
            client.provider_name: {
                "model": client.model_name,
                "circuit": self._breakers[client.provider_name].snapshot(),
                "quota": self._quotas[client.provider_name].snapshot(),
            }
            for client in self._clients
        }
