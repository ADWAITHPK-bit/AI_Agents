"""Log allowlisted diagnostics without provider payloads or exception messages."""
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from time import monotonic

from utils.logger import get_logger

logger = get_logger(__name__)
REQUEST_ERROR_CODES = frozenset({
    "context_length_exceeded", "invalid_json", "invalid_request_error",
    "invalid_tool_call", "tool_use_failed", "unsupported_value",
})


@dataclass(frozen=True)
class Failure:
    kind: str
    status: int | None
    retry_after: float | None
    daily: bool
    provider_code: str | None = None


def classify(error):
    status = retry = None
    provider_code = None
    daily = transient = token_limited = request_limited = False
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        response = getattr(error, "response", None)
        for value in (getattr(error, "status_code", None),
                      getattr(error, "code", None),
                      getattr(response, "status_code", None)):
            if status is None and type(value) is int and 100 <= value <= 599:
                status = value
        if status == 400 and provider_code is None:
            body = getattr(error, "body", None)
            if isinstance(body, dict):
                detail = body.get("error", body)
                if isinstance(detail, dict):
                    code = detail.get("code")
                    if isinstance(code, str) and code in REQUEST_ERROR_CODES:
                        provider_code = code
        headers = getattr(response, "headers", None) or {}
        hint = headers.get("retry-after")
        if hint:
            try:
                retry = max(0, float(hint))
            except (ValueError, TypeError):
                try:
                    retry = max(0, (parsedate_to_datetime(hint) -
                                    datetime.now(timezone.utc)).total_seconds())
                except (ValueError, TypeError, OverflowError):
                    pass
        # Only the derived quota category is logged.
        if status == 429 or "RateLimit" in type(error).__name__:
            status = 429
            details = str(getattr(error, "details", "")) + str(getattr(error, "body", ""))
            daily |= bool(re.search(r"per.?day|daily|\bRPD\b|requests per day",
                                    details, re.IGNORECASE))
            token_limited |= bool(re.search(r"tokens?\W*per\W*minute|\b[io]?tpm\b", details, re.I))
            request_limited |= bool(re.search(r"requests?\W*per\W*minute|\brpm\b", details, re.I))
            if retry is None:
                match = re.search(r"""retryDelay['"]?\s*:\s*['"]([\d.]+)s""", details)
                if match:
                    retry = float(match[1])
        transient |= isinstance(error, (ConnectionError, TimeoutError)) or any(
            marker in type(error).__name__ for marker in ("Timeout", "ConnectionError")
        )
        error = error.__cause__
    if status == 429:
        if daily:
            kind = "daily_quota"
        elif token_limited and not request_limited:
            kind = "token_rate_limit"
        elif request_limited and not token_limited:
            kind = "request_rate_limit"
        else:
            kind = "rate_limit"
    elif status in (401, 403):
        kind = "authentication_or_permission"
    elif status == 404:
        kind = "authorization_or_not_found"
    elif status in (408, 425) or (status is not None and status >= 500):
        kind = "transient"
    elif status is not None and status >= 400:
        kind = "invalid_request"
    elif transient:
        kind = "transient"
    else:
        kind = "unknown"
    return Failure(kind, status, retry, daily, provider_code)


def log_failure(error, *, stage, task_id="", provider="-", model="-", attempt=1, started=None):
    failure = classify(error)
    safe_task = "-"
    if isinstance(task_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", task_id):
        safe_task = task_id
    safe_model = "-"
    if isinstance(model, str) and re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", model):
        safe_model = model
    elapsed = 0
    if started is not None:
        elapsed = monotonic() - started
    logger.warning(
        "task=%s stage=%s provider=%s model=%s attempt=%s elapsed=%.2fs error=%s status=%s category=%s retry_after=%s provider_code=%s",
        safe_task, stage, provider, safe_model, attempt,
        elapsed, type(error).__name__,
        failure.status, getattr(error, "diagnostic_category", failure.kind), failure.retry_after,
        failure.provider_code,
    )
    return failure
