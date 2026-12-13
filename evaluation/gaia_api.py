import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from urllib.parse import urlsplit

import requests
from requests.exceptions import ChunkedEncodingError, ContentDecodingError
from dotenv import load_dotenv

from utils.diagnostics import classify, log_failure
from utils.file_handler import DOWNLOAD_DIR, MAX_FILE_SIZE, SUPPORTED_EXTENSIONS


load_dotenv()

BASE_URL = os.getenv(
    "GAIA_API_URL",
    "https://agents-course-unit4-scoring.hf.space",
).rstrip("/")
BASE_URL_HASH = hashlib.sha256(BASE_URL.encode()).hexdigest()


@dataclass
class RequestTrace:
    attempts: int = 0
    redirects: list[int] = field(default_factory=list)
    status: int | None = None
    content_type: str | None = None
    content_length: int | None = None
    request_seconds: float = 0
    stage: str = "attachment_validation"
    cached: bool = False
    received: bool = False

    def observe(self, response):
        self.status = response.status_code
        mime = _media_type(response.headers.get("Content-Type"))
        self.content_type = None
        if re.fullmatch(r"[a-z0-9.+_-]+/[a-z0-9.+_-]+", mime):
            self.content_type = mime
        self.content_length = _content_length(response.headers.get("Content-Length"))
        self.redirects.extend(item.status_code for item in getattr(response, "history", ()))


def _media_type(value):
    if isinstance(value, str):
        return value.split(";", 1)[0].strip().lower()
    return ""


def _content_length(value):
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,18}", value):
        return int(value)
    return None


def _seconds(name, default):
    value = float(os.getenv(name, default))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number of seconds.")
    return value


def _url(resource):
    parsed = urlsplit(BASE_URL)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment):
        raise AttachmentDownloadError("api_configuration", "Invalid GAIA API base URL.")
    return f"{BASE_URL}/{resource}"


def _get_questions(resource, trace=None):
    url = _url(resource)
    started = monotonic()
    if trace is not None:
        trace.attempts += 1
    try:
        with requests.get(url, timeout=30) as response:
            if trace is not None:
                trace.observe(response)
            response.raise_for_status()
            return response.json()
    finally:
        if trace is not None:
            trace.request_seconds += monotonic() - started


def get_questions(*, trace=None):
    return _get_questions("questions", trace)


def get_random_question():
    return _get_questions("random-question")


class AttachmentDownloadError(ValueError):
    def __init__(self, category, message):
        super().__init__(message)
        self.diagnostic_category = category


def attachment_error(error, stage):
    """Classify attachment failures and expose only safe, actionable details."""
    failure = classify(error)
    status = failure.status
    if status is not None and status >= 400:
        descriptions = {
            400: "Server rejected the request or task identifier.",
            401: "Server requires authentication.",
            403: "Server denied access.",
            404: "Server could not find the attachment or route.",
            410: "Server reports the attachment is gone.",
            429: "Server rate limit reached.",
            500: "Remote server returned an internal error.",
            502: "Upstream gateway failed.",
            503: "Remote service is unavailable.",
            504: "Upstream gateway timed out.",
        }
        detail = getattr(error, "gaia_http_reason", None) or descriptions.get(status, f"Server returned HTTP {status}.")
        if failure.retry_after is not None:
            detail += f" Retry-After: {failure.retry_after:g}s."
        return "attachment_endpoint", f"http_{status}", detail, status not in {400, 404, 410}
    if isinstance(error, AttachmentDownloadError):
        retryable = error.diagnostic_category in {"attachment_partial", "attachment_html", "attachment_json"}
        return stage, error.diagnostic_category, str(error), retryable
    if isinstance(error, (requests.Timeout, requests.ConnectionError, requests.TooManyRedirects)):
        return "api_connection", type(error).__name__, "Request could not reach or complete with the server.", True
    if isinstance(error, (ChunkedEncodingError, ContentDecodingError, TimeoutError)):
        return "attachment_download", type(error).__name__, "Transfer stopped before a complete file was received.", True
    if isinstance(error, OSError) and not isinstance(error, requests.RequestException):
        return "local_filesystem", type(error).__name__, "Local file operation failed.", True
    return stage, failure.kind, "See the exception class and stage.", True


def _validate_attachment(path):
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_FILE_SIZE:
        raise AttachmentDownloadError("attachment_size", "Attachment is empty or exceeds the maximum permitted size.")
    with path.open("rb") as file:
        prefix = file.read(1024)
    if prefix.lstrip().lower().startswith((b"<!doctype html", b"<html", b"<head")):
        raise AttachmentDownloadError("attachment_html", "Attachment contains an HTML response.")
    if path.suffix.lower() == ".json" or prefix.lstrip().startswith(b"{"):
        try:
            payload = json.loads(path.read_bytes())
        except (ValueError, RecursionError) as error:
            if path.suffix.lower() == ".json":
                raise AttachmentDownloadError("attachment_type", "Invalid JSON attachment.") from error
        else:
            if (path.suffix.lower() != ".json" and isinstance(payload, dict)
                    and payload.keys() & {"error", "errors", "detail"}):
                raise AttachmentDownloadError("attachment_json", "Attachment contains a JSON error response.")
    signatures = {
        ".pdf": (b"%PDF-",), ".xlsx": (b"PK",), ".xls": (bytes.fromhex("D0CF11E0A1B11AE1"),),
        ".png": (b"\x89PNG\r\n\x1a\n",), ".jpg": (b"\xff\xd8",), ".jpeg": (b"\xff\xd8",),
    }
    expected = signatures.get(path.suffix.lower())
    if expected and not prefix.startswith(expected):
        raise AttachmentDownloadError("attachment_type", "Attachment signature does not match its file type.")


def _missing_file_reason(response):
    if (response.status_code != 404 or _media_type(response.headers.get("Content-Type")) != "application/json"
            or (_content_length(response.headers.get("Content-Length")) or 0) > 4096):
        return None
    payload = bytearray()
    try:
        for chunk in response.iter_content(chunk_size=4096):
            payload.extend(chunk)
            if len(payload) > 4096:
                return None
        detail = json.loads(payload).get("detail")
    except (ValueError, AttributeError, requests.RequestException, RecursionError):
        return None
    if isinstance(detail, str) and re.fullmatch(
        r"No file path associated with task_id [A-Za-z0-9_-]{1,128}\.", detail
    ):
        return "The GAIA server has no file path mapped to this task ID."
    return None


def _check_response(response, suffix):
    reason = _missing_file_reason(response)
    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        error.gaia_http_reason = reason
        raise
    if response.status_code != 200:
        raise AttachmentDownloadError("attachment_partial", "Expected a complete HTTP 200 response.")
    content_type = _media_type(response.headers.get("Content-Type"))
    if content_type in {"text/html", "application/xhtml+xml"}:
        raise AttachmentDownloadError("attachment_html", "Attachment endpoint returned HTML.")
    if content_type == "application/problem+json" or (
        content_type == "application/json" and suffix != ".json"
    ):
        raise AttachmentDownloadError("attachment_json", "Attachment endpoint returned a JSON response.")
    length = _content_length(response.headers.get("Content-Length"))
    if length is not None and length > MAX_FILE_SIZE and not response.headers.get("Content-Encoding"):
        raise AttachmentDownloadError("attachment_size", "Attachment exceeds the maximum permitted size.")
    return length


def download_file(task_id, file_name, *, trace=None, refresh=False):
    if not file_name:
        return None
    if trace is None:
        trace = RequestTrace()

    if (not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", task_id)
            or PureWindowsPath(task_id).is_reserved()):
        raise AttachmentDownloadError("attachment_path", "Invalid attachment task ID.")
    if (
        not isinstance(file_name, str) or file_name in {".", ".."} or file_name.endswith((" ", "."))
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', file_name)
        or PureWindowsPath(file_name).is_reserved()
    ):
        raise AttachmentDownloadError("attachment_path", "Invalid attachment filename.")
    suffix = Path(file_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise AttachmentDownloadError("attachment_type", "Unsupported attachment format.")

    url = _url(f"files/{task_id}")
    task_directory = (DOWNLOAD_DIR / task_id).resolve()
    file_path = task_directory / file_name
    stamp = task_directory / (file_name + ".verified")
    if (task_directory != DOWNLOAD_DIR / task_id or file_path.resolve() != file_path
            or stamp.resolve() != stamp):
        raise AttachmentDownloadError("attachment_path", "Attachment path must stay within its download directory.")
    trace.stage = "local_filesystem"
    task_directory.mkdir(parents=True, exist_ok=True)
    if not refresh and stamp.is_file() and stamp.stat().st_size < 200 and file_path.is_file():
        try:
            _validate_attachment(file_path)
            if stamp.read_text() == f"{BASE_URL_HASH}:{_digest(file_path)}":
                trace.cached = True
                return str(file_path)
        except (OSError, ValueError):
            pass

    timeout = (_seconds("GAIA_ATTACHMENT_CONNECT_TIMEOUT", 5), _seconds("GAIA_ATTACHMENT_READ_TIMEOUT", 25))
    deadline = monotonic() + _seconds("GAIA_ATTACHMENT_DEADLINE", 60)
    for attempt in range(1, 4):
        trace.stage = "attachment_download"
        trace.status = trace.content_type = trace.content_length = None
        trace.attempts += 1
        started = monotonic()
        temporary_path = None
        try:
            remaining = max(0.01, deadline - started)
            with requests.get(url, timeout=tuple(min(limit, remaining) for limit in timeout),
                              stream=True) as response:
                trace.observe(response)
                trace.stage = "attachment_endpoint"
                length = _check_response(response, suffix)
                trace.stage = "attachment_download"
                with NamedTemporaryFile(dir=task_directory, suffix=suffix, delete=False) as file:
                    temporary_path = Path(file.name)
                    size = 0
                    for chunk in response.iter_content(chunk_size=8192):
                        size += len(chunk)
                        if size > MAX_FILE_SIZE:
                            raise AttachmentDownloadError("attachment_size", "Attachment exceeds the maximum permitted size.")
                        if monotonic() >= deadline:
                            raise TimeoutError("Attachment download deadline exceeded.")
                        file.write(chunk)
                if length is not None and not response.headers.get("Content-Encoding") and length != size:
                    raise AttachmentDownloadError("attachment_partial", "Attachment download was incomplete.")
                trace.received = True
            trace.stage = "attachment_validation"
            _validate_attachment(temporary_path)
            content_hash = _digest(temporary_path)
            trace.stage = "local_filesystem"
            temporary_path.replace(file_path)
            with NamedTemporaryFile(dir=task_directory, delete=False, mode="w") as file:
                temporary_path = Path(file.name)
                file.write(f"{BASE_URL_HASH}:{content_hash}")
            temporary_path.replace(stamp)
            return str(file_path)
        except Exception as error:
            error.gaia_stage = trace.stage
            failure = log_failure(error, stage=trace.stage, task_id=task_id, provider="gaia",
                                  attempt=attempt, started=started)
            delay = failure.retry_after
            if delay is None:
                delay = 0.5 * 2 ** (attempt - 1)
            interrupted = isinstance(error, (ChunkedEncodingError, ContentDecodingError))
            if (attempt == 3 or (failure.kind not in {"transient", "rate_limit"} and not interrupted)
                    or delay > 10 or monotonic() + delay >= deadline):
                raise
        finally:
            trace.request_seconds += monotonic() - started
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        sleep(delay)


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
