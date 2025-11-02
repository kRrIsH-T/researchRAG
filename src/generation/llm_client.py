"""Return whichever LLM client is configured via environment variables.

Gemini takes priority if GEMINI_API_KEY is set; falls back to Claude.
Both clients expose the same interface: generate(), generate_stream(), count_tokens().
"""
from __future__ import annotations


def get_llm_client(max_tokens: int = 2048):
    from configs.settings import settings

    if settings.gemini_api_key:
        from src.generation.gemini_client import GeminiClient
        return GeminiClient(api_key=settings.gemini_api_key, max_tokens=max_tokens)

    from src.generation.claude_client import ClaudeClient
    return ClaudeClient(api_key=settings.anthropic_api_key, max_tokens=max_tokens)
