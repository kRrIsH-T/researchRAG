"""Construct the resilient provider router from configured credentials."""
from __future__ import annotations


def get_llm_client(max_tokens: int = 2048):
    from configs.settings import settings
    from src.generation.resilience import ResilientLLMClient

    clients = []
    for provider in settings.provider_order:
        if provider == "gemini" and settings.gemini_api_key:
            from src.generation.gemini_client import GeminiClient

            clients.append(
                GeminiClient(
                    api_key=settings.gemini_api_key,
                    max_tokens=max_tokens,
                    model=settings.gemini_model,
                    input_cost_per_million=settings.gemini_input_cost_per_million,
                    output_cost_per_million=settings.gemini_output_cost_per_million,
                )
            )
        elif provider == "anthropic" and settings.anthropic_api_key:
            from src.generation.claude_client import ClaudeClient

            clients.append(
                ClaudeClient(
                    api_key=settings.anthropic_api_key,
                    max_tokens=max_tokens,
                    input_cost_per_million=settings.anthropic_input_cost_per_million,
                    output_cost_per_million=settings.anthropic_output_cost_per_million,
                )
            )

    return ResilientLLMClient(
        clients,
        failure_threshold=settings.llm_circuit_failure_threshold,
        recovery_seconds=settings.llm_circuit_recovery_seconds,
        per_minute_limit=settings.llm_minute_request_limit,
        per_day_limit=settings.llm_daily_request_limit,
    )
