from __future__ import annotations

import threading
from dataclasses import asdict, dataclass


@dataclass(slots=True)
class LLMUsage:
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_seconds: float = 0.0
    cost_available: bool = False

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict:
        return {**asdict(self), "total_tokens": self.total_tokens}


class UsageTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._cost_usd = 0.0
        self._latency_seconds = 0.0
        self._cost_available_requests = 0
        self._by_provider: dict[str, dict[str, float]] = {}

    def record(self, usage: LLMUsage) -> None:
        with self._lock:
            self._requests += 1
            self._input_tokens += usage.input_tokens
            self._output_tokens += usage.output_tokens
            self._cost_usd += usage.cost_usd
            self._latency_seconds += usage.latency_seconds
            self._cost_available_requests += int(usage.cost_available)
            provider = self._by_provider.setdefault(
                usage.provider,
                {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
            )
            provider["requests"] += 1
            provider["input_tokens"] += usage.input_tokens
            provider["output_tokens"] += usage.output_tokens
            provider["cost_usd"] += usage.cost_usd

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "requests": self._requests,
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "total_tokens": self._input_tokens + self._output_tokens,
                "estimated_cost_usd": round(self._cost_usd, 8),
                "cost_available_requests": self._cost_available_requests,
                "total_latency_seconds": round(self._latency_seconds, 6),
                "by_provider": {key: dict(value) for key, value in self._by_provider.items()},
            }


usage_tracker = UsageTracker()
