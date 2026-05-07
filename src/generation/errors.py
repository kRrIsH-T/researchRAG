from __future__ import annotations


class LLMProviderError(RuntimeError):
    """Base error with enough metadata for API and fallback decisions."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retry_after = retry_after


class LLMAuthenticationError(LLMProviderError):
    pass


class LLMQuotaError(LLMProviderError):
    pass


class LLMTimeoutError(LLMProviderError):
    pass


class LLMTransientError(LLMProviderError):
    pass


class LLMUnavailableError(LLMProviderError):
    def __init__(
        self,
        message: str,
        *,
        errors: list[LLMProviderError] | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(
            message,
            provider="all",
            status_code=503,
            retry_after=retry_after,
        )
        self.errors = errors or []
