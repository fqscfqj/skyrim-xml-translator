"""Error-type-aware retry strategies for LLM API calls."""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional
import time
import random
import sys
from email.utils import parsedate_to_datetime


_openai_module = None


def _get_openai():
    """Import ``openai`` lazily.

    ``retry`` is pulled in by the GUI startup path via ``rag``; importing the
    openai SDK here cost ~364ms before the first request (F-18).  The module is
    imported once, on the first *failed* API call that needs classification.
    """
    global _openai_module
    if _openai_module is None:
        import openai as _openai

        _openai_module = _openai
    return _openai_module


def is_response_truncated_error(exc: Exception) -> bool:
    """True for ``src.llm.client.ResponseTruncatedError`` without importing it.

    ``client`` imports ``retry``, so a module-level import here would be a
    cycle.  The class name / MRO check is enough and also recognises
    subclasses; the local import is only a fallback for renamed aliases.
    """
    for cls in type(exc).__mro__:
        if cls.__name__ == "ResponseTruncatedError":
            return True
    try:  # pragma: no cover - fallback for exotic proxies
        from src.llm.client import ResponseTruncatedError

        return isinstance(exc, ResponseTruncatedError)
    except Exception:
        return False


class ErrorType(Enum):
    RATE_LIMIT = "rate_limit"
    SERVER_ERROR = "server_error"
    CONNECTION_ERROR = "connection_error"
    TIMEOUT = "timeout"
    AUTH_ERROR = "auth_error"
    CONTENT_BLOCK = "content_block"
    INVALID_REQUEST = "invalid_request"
    UNKNOWN = "unknown"
    # Additive members; existing imports keep working.
    MODEL_NOT_FOUND = "model_not_found"
    CONTEXT_LENGTH = "context_length"


class RetryTimeBudgetExceeded(TimeoutError):
    """Raised when retries would exceed the configured total elapsed-time budget."""


@dataclass
class RetryStrategy:
    max_retries: int = 3
    backoff_base: float = 0.5
    backoff_max: float = 30.0
    jitter_factor: float = 0.1


# Default strategies per error type
_DEFAULT_STRATEGIES: dict[ErrorType, RetryStrategy] = {
    ErrorType.RATE_LIMIT: RetryStrategy(max_retries=5, backoff_base=2.0, backoff_max=60.0),
    ErrorType.SERVER_ERROR: RetryStrategy(max_retries=3, backoff_base=1.0, backoff_max=30.0),
    ErrorType.CONNECTION_ERROR: RetryStrategy(max_retries=5, backoff_base=0.5, backoff_max=30.0),
    ErrorType.TIMEOUT: RetryStrategy(max_retries=2, backoff_base=1.0, backoff_max=15.0),
    ErrorType.AUTH_ERROR: RetryStrategy(max_retries=0),
    ErrorType.CONTENT_BLOCK: RetryStrategy(max_retries=0),
    ErrorType.INVALID_REQUEST: RetryStrategy(max_retries=0),
    ErrorType.MODEL_NOT_FOUND: RetryStrategy(max_retries=0),
    ErrorType.CONTEXT_LENGTH: RetryStrategy(max_retries=0),
    ErrorType.UNKNOWN: RetryStrategy(max_retries=0, backoff_base=1.0),
}


# Whitelist of transient network phrases: UNKNOWN errors carrying these are
# treated as connection errors instead of failing immediately.
_TRANSIENT_NETWORK_MARKERS = (
    "connection",
    "network",
    "timeout",
    "timed out",
    "temporary",
    "temporarily",
    "try again",
    "econnreset",
    "econnrefused",
    "econnaborted",
    "broken pipe",
    "socket",
    "dns",
    "unreachable",
    "reset by peer",
    "service unavailable",
    "overloaded",
)


_CONTENT_BLOCK_MARKERS = (
    "data_inspection_failed",
    "data inspection failed",
    "output data may contain inappropriate content",
    "input data may contain inappropriate content",
    "moderation block",
    "content_filter",
    "high risk",
)


# Providers phrase "prompt too long" differently; these markers distinguish a
# recoverable length/context problem from a generic malformed request.
_CONTEXT_LENGTH_MARKERS = (
    "context length",
    "context_length",
    "context window",
    "maximum context",
    "max context",
    "too many tokens",
    "maximum number of tokens",
    "reduce the length",
    "input is too long",
    "prompt is too long",
    "request is too large",
    "token limit",
    "max_tokens_per_request",
)


def _has_any_marker(text: str, markers: tuple[str, ...]) -> bool:
    lowered = (text or "").lower()
    return any(marker in lowered for marker in markers)


def extract_provider_error_details(exc: Exception) -> dict[str, Any]:
    """Extract structured provider error fields from OpenAI-compatible errors."""
    response = getattr(exc, "response", None)
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        status_code = getattr(response, "status_code", None)
    try:
        status_code = int(status_code) if status_code is not None else None
    except Exception:
        status_code = None

    body = getattr(exc, "body", None)
    payloads: list[dict[str, Any]] = []
    if isinstance(body, dict):
        payloads.append(body)
        nested_error = body.get("error")
        if isinstance(nested_error, dict):
            payloads.insert(0, nested_error)

    def first_value(*keys: str) -> Any:
        for payload in payloads:
            for key in keys:
                value = payload.get(key)
                if value not in (None, ""):
                    return value
        return None

    headers = getattr(response, "headers", None)
    header_request_id = None
    if headers:
        try:
            header_request_id = headers.get("x-request-id") or headers.get("request-id")
        except Exception:
            header_request_id = None

    request_id = (
        getattr(exc, "request_id", None)
        or first_value("request_id")
        or header_request_id
    )
    code = getattr(exc, "code", None) or first_value("code")
    error_type = first_value("type")
    param = first_value("param")
    message = first_value("message")
    if message is None:
        message = str(exc or "")

    return {
        "status_code": status_code,
        "request_id": str(request_id) if request_id is not None else None,
        "code": str(code) if code is not None else None,
        "type": str(error_type) if error_type is not None else None,
        "param": str(param) if param is not None else None,
        "message": " ".join(str(message).split())[:1000],
    }


def format_provider_error(exc: Exception) -> str:
    """Format provider error details for logs and user-visible diagnostics."""
    details = extract_provider_error_details(exc)
    labels = (
        ("status", details.get("status_code")),
        ("code", details.get("code")),
        ("type", details.get("type")),
        ("request_id", details.get("request_id")),
        ("message", details.get("message")),
    )
    formatted = ", ".join(f"{key}={value}" for key, value in labels if value not in (None, ""))
    return formatted or str(exc)


def _is_content_block_error(exc: Exception) -> bool:
    """Detect provider-side safety / content-inspection blocks."""
    message = str(exc or "")
    details = extract_provider_error_details(exc)
    fields = " ".join(
        str(details.get(key) or "")
        for key in ("code", "type", "param", "message")
    )
    combined = f"{message}\n{fields}"
    # 421/403 alone are not enough; content markers must also hit.
    if _has_any_marker(message, _CONTENT_BLOCK_MARKERS):
        return True
    if _has_any_marker(fields, _CONTENT_BLOCK_MARKERS):
        return True
    status_code = details.get("status_code")
    try:
        status_code = int(status_code) if status_code is not None else None
    except Exception:
        status_code = None
    if status_code in (421, 403) and _has_any_marker(
        combined, ("content", "moderation", "inspection", "safety")
    ):
        return True
    return False


def _error_search_text(exc: Exception) -> str:
    """Collect exception text plus structured provider fields for marker checks."""
    details = extract_provider_error_details(exc)
    fields = " ".join(
        str(details.get(key) or "")
        for key in ("code", "type", "param", "message")
    )
    return f"{exc or ''}\n{fields}"


def _is_context_length_error(exc: Exception) -> bool:
    return _has_any_marker(_error_search_text(exc), _CONTEXT_LENGTH_MARKERS)


def _is_httpx_error(exc: Exception, name: str) -> bool:
    # OpenAI checks sys.modules for the legacy httpx shim during requests.
    # Importing it here could expose a partially initialized module to peers.
    for module_name in ("httpx2", "httpx"):
        error_class = getattr(sys.modules.get(module_name), name, None)
        if isinstance(error_class, type) and isinstance(exc, error_class):
            return True
    return False


def classify_error(exc: Exception) -> ErrorType:
    """Classify an OpenAI/API exception into an ErrorType."""
    if isinstance(exc, RetryTimeBudgetExceeded):
        return ErrorType.UNKNOWN
    # A truncated (HTTP 200, finish_reason=length / incomplete) response will
    # not get better by repeating the identical request: never retry it.
    if is_response_truncated_error(exc):
        return ErrorType.INVALID_REQUEST
    openai = _get_openai()
    # Timeout must be checked BEFORE its parent APIConnectionError, otherwise
    # timeouts are retried with the much more aggressive connection policy.
    if isinstance(exc, openai.APITimeoutError):
        return ErrorType.TIMEOUT
    if _is_httpx_error(exc, "TimeoutException"):
        return ErrorType.TIMEOUT
    if isinstance(exc, TimeoutError):
        return ErrorType.TIMEOUT
    if isinstance(exc, openai.AuthenticationError):
        return ErrorType.AUTH_ERROR
    if isinstance(exc, openai.PermissionDeniedError):
        return ErrorType.AUTH_ERROR
    if isinstance(exc, openai.NotFoundError):
        return ErrorType.MODEL_NOT_FOUND
    if isinstance(exc, openai.RateLimitError):
        return ErrorType.RATE_LIMIT
    if _is_content_block_error(exc):
        return ErrorType.CONTENT_BLOCK

    try:
        details_status = extract_provider_error_details(exc).get("status_code")
        status_code = int(details_status) if details_status is not None else None
    except Exception:
        status_code = None
    if status_code is not None:
        if status_code in (401, 403):
            return ErrorType.AUTH_ERROR
        if status_code == 404:
            return ErrorType.MODEL_NOT_FOUND
        if status_code == 408:
            return ErrorType.TIMEOUT
        if status_code in (409, 429):
            # 409 (conflict / concurrent edit) behaves as a transient throttle.
            return ErrorType.RATE_LIMIT
        if status_code == 400 or status_code == 422:
            if _is_context_length_error(exc):
                return ErrorType.CONTEXT_LENGTH
            return ErrorType.INVALID_REQUEST
        if 400 <= status_code < 500:
            return ErrorType.INVALID_REQUEST
        if status_code >= 500:
            return ErrorType.SERVER_ERROR

    if isinstance(exc, openai.InternalServerError):
        return ErrorType.SERVER_ERROR
    if isinstance(exc, openai.BadRequestError):
        if _is_context_length_error(exc):
            return ErrorType.CONTEXT_LENGTH
        return ErrorType.INVALID_REQUEST
    if isinstance(exc, openai.APIConnectionError):
        return ErrorType.CONNECTION_ERROR
    if _is_httpx_error(exc, "TransportError"):
        return ErrorType.CONNECTION_ERROR
    if isinstance(exc, openai.APIError):
        return ErrorType.SERVER_ERROR
    if _has_any_marker(str(exc or ""), _TRANSIENT_NETWORK_MARKERS):
        return ErrorType.CONNECTION_ERROR
    return ErrorType.UNKNOWN


def get_strategy(error_type: ErrorType, config_overrides: Optional[dict] = None) -> RetryStrategy:
    """Return the retry strategy for a given error type.

    If config_overrides is provided, max_retries and backoff_base are taken from it.
    """
    base = _DEFAULT_STRATEGIES.get(error_type, _DEFAULT_STRATEGIES[ErrorType.UNKNOWN])
    # Never override explicitly non-retryable categories.
    if error_type in (
        ErrorType.AUTH_ERROR,
        ErrorType.CONTENT_BLOCK,
        ErrorType.INVALID_REQUEST,
        ErrorType.MODEL_NOT_FOUND,
        ErrorType.CONTEXT_LENGTH,
    ):
        return base
    if not config_overrides:
        return base
    override_retries = config_overrides.get("max_retries")
    override_backoff = config_overrides.get("backoff_base")
    try:
        max_retries = base.max_retries if override_retries is None else int(override_retries)
    except Exception:
        max_retries = base.max_retries
    try:
        backoff_base = base.backoff_base if override_backoff is None else float(override_backoff)
    except Exception:
        backoff_base = base.backoff_base
    max_retries = max(0, max_retries)
    backoff_base = max(0.0, backoff_base)

    return RetryStrategy(
        max_retries=max_retries,
        backoff_base=backoff_base,
        backoff_max=base.backoff_max,
        jitter_factor=base.jitter_factor,
    )


def compute_delay(strategy: RetryStrategy, attempt: int, min_delay: float = 0.0) -> float:
    """Compute delay with exponential backoff + full jitter.

    Full jitter (``uniform(0.5, 1.5) * delay``) avoids the one-sided positive
    bias of ``random()`` which keeps concurrent workers phase-aligned.
    ``min_delay`` is a lower bound (used for provider ``Retry-After``) and is
    not jittered below.
    """
    delay = strategy.backoff_base * (2 ** (max(1, attempt) - 1))
    delay = min(delay, strategy.backoff_max)
    jittered = delay * random.uniform(0.5, 1.5)
    return max(jittered, min_delay, 0.0)


def _extract_retry_after_seconds(exc: Exception) -> float:
    """Best-effort parse Retry-After from provider responses."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return 0.0

    def _lower_map(raw_headers: Any) -> dict[str, str]:
        lowered: dict[str, str] = {}
        try:
            items = raw_headers.items()  # type: ignore[union-attr]
        except Exception:
            return lowered
        try:
            for key, value in items:
                try:
                    lowered[str(key).strip().lower()] = str(value).strip()
                except Exception:
                    continue
        except Exception:
            pass
        return lowered

    lowered_headers = _lower_map(headers)
    if not lowered_headers:
        try:
            lowered_headers = {
                "retry-after": str(headers.get("retry-after") or headers.get("Retry-After") or "").strip()
            }
        except Exception:
            return 0.0

    raw = ""
    is_ms = False
    for key in ("retry-after", "x-retry-after", "retry-after-ms", "x-retry-after-ms"):
        if lowered_headers.get(key):
            raw = lowered_headers[key]
            is_ms = key.endswith("-ms")
            break
    if not raw:
        return 0.0

    value = str(raw).strip()
    if not value:
        return 0.0

    # Delta-seconds (or milliseconds) form.
    try:
        parsed = float(value)
        if is_ms:
            parsed = parsed / 1000.0
        return max(parsed, 0.0)
    except Exception:
        pass

    # HTTP-date form.
    try:
        dt = parsedate_to_datetime(value)
        if dt is None:
            return 0.0
        # Use wall clock here because Retry-After is wall-clock based.
        return max(dt.timestamp() - time.time(), 0.0)
    except Exception:
        return 0.0


def execute_with_retry(
    fn: Callable[[], Any],
    max_retries: int = 3,
    backoff_base: float = 0.5,
    log_callback: Optional[Callable] = None,
    log_prefix: str = "LLM",
    config_manager: Any = None,
    max_total_seconds: float = 0.0,
) -> Any:
    """Execute fn() with error-type-aware retry logic.

    This replaces the duplicated while-True retry loops in the old LLMClient.
    On transient errors (rate limit, server error, connection error, timeout),
    it retries with the appropriate strategy. On non-retryable errors, it raises
    immediately.
    """
    from src.logging_helper import emit as log_emit

    try:
        max_total_attempts = max(0, int(max_retries))
    except Exception:
        max_total_attempts = 3
    per_type_attempts: dict[ErrorType, int] = {}
    total_attempts = 0
    started_at = time.monotonic()
    while True:
        try:
            return fn()
        except Exception as exc:
            if isinstance(exc, RetryTimeBudgetExceeded):
                raise
            error_type = classify_error(exc)
            strategy = get_strategy(error_type, {
                "max_retries": max_retries,
                "backoff_base": backoff_base,
            })

            # Non-retryable errors
            if strategy.max_retries == 0:
                is_content_block = error_type == ErrorType.CONTENT_BLOCK
                log_level = "WARNING" if is_content_block else "ERROR"
                message = (
                    f"{log_prefix} non-retryable content block: {format_provider_error(exc)}"
                    if is_content_block
                    else (
                        f"{log_prefix} non-retryable error ({error_type.value}): "
                        f"{format_provider_error(exc)}"
                    )
                )
                log_emit(log_callback, config_manager, log_level,
                         message,
                         exc=exc,
                         module="llm.retry", func="execute_with_retry")
                raise

            per_type_attempts[error_type] = per_type_attempts.get(error_type, 0) + 1
            attempt = per_type_attempts[error_type]
            total_attempts += 1
            if attempt > strategy.max_retries:
                log_emit(log_callback, config_manager, "ERROR",
                         f"{log_prefix} retries exhausted ({attempt - 1}/{strategy.max_retries}): "
                         f"{format_provider_error(exc)}",
                         exc=exc, module="llm.retry", func="execute_with_retry")
                raise
            if total_attempts > max_total_attempts:
                log_emit(log_callback, config_manager, "ERROR",
                         f"{log_prefix} retries exhausted (total {total_attempts - 1}/{max_total_attempts}): "
                         f"{format_provider_error(exc)}",
                         exc=exc, module="llm.retry", func="execute_with_retry")
                raise

            # Honor Retry-After for throttling AND transient server errors,
            # clamped so a hostile/broken header cannot sleep for hours.
            retry_after = 0.0
            if error_type in (ErrorType.RATE_LIMIT, ErrorType.SERVER_ERROR):
                retry_after = min(_extract_retry_after_seconds(exc), strategy.backoff_max)
            delay = compute_delay(strategy, attempt, min_delay=retry_after)
            elapsed = time.monotonic() - started_at
            if max_total_seconds > 0 and elapsed + delay >= max_total_seconds:
                log_emit(
                    log_callback,
                    config_manager,
                    "ERROR",
                    (
                        f"{log_prefix} retry time budget exhausted "
                        f"(elapsed={elapsed:.2f}s, next_wait={delay:.2f}s, "
                        f"limit={max_total_seconds:.2f}s)"
                    ),
                    exc=exc,
                    module="llm.retry",
                    func="execute_with_retry",
                )
                raise RetryTimeBudgetExceeded(
                    f"{log_prefix} retry time budget exceeded ({max_total_seconds:.2f}s)"
                ) from exc
            log_emit(log_callback, config_manager, "WARNING",
                     f"{log_prefix} transient error ({error_type.value}, attempt {attempt}/{strategy.max_retries}, wait={delay:.2f}s): "
                     f"{format_provider_error(exc)}",
                     module="llm.retry", func="execute_with_retry")
            time.sleep(delay)
