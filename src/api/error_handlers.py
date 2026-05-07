from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.generation.errors import (
    LLMAuthenticationError,
    LLMProviderError,
    LLMQuotaError,
    LLMTimeoutError,
    LLMUnavailableError,
)


def _status_for(exc: LLMProviderError) -> tuple[int, str]:
    if isinstance(exc, LLMQuotaError):
        return 429, "provider_quota_exceeded"
    if isinstance(exc, LLMAuthenticationError):
        return 503, "provider_authentication_failed"
    if isinstance(exc, LLMTimeoutError):
        return 504, "provider_timeout"
    if isinstance(exc, LLMUnavailableError):
        return 503, "provider_unavailable"
    return 502, "provider_error"


async def llm_error_handler(_: Request, exc: LLMProviderError) -> JSONResponse:
    status, code = _status_for(exc)
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
    return JSONResponse(
        status_code=status,
        headers=headers,
        content={
            "error": {
                "code": code,
                "message": str(exc),
                "provider": exc.provider,
                "retry_after": exc.retry_after,
            }
        },
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(LLMProviderError, llm_error_handler)
