from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

# Define the permitted attachment directory
DOWNLOAD_DIR = Path("downloads").resolve()
_allowed_attachments: ContextVar[tuple[Path, ...] | None] = ContextVar(
    "allowed_attachments", default=None
)

# Maximum permitted file size: 20 MB
MAX_FILE_SIZE = 20 * 1024 * 1024

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm", ".mp4", ".mpeg", ".mpga"}

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".csv",
    ".xlsx",
    ".xls",
    ".txt",
    ".md",
    ".py",
    ".json",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
} | AUDIO_EXTENSIONS

class AttachmentValidationError(ValueError):
    """An attachment does not meet the application's access rules."""


class AttachmentProcessingError(RuntimeError):
    gaia_stage = "attachment_processing"
    diagnostic_category = "attachment_processing"


def validate_file(file_path):
    if not file_path:
        raise AttachmentValidationError("No file path provided.")

    path = Path(file_path).resolve()

    if not path.is_relative_to(DOWNLOAD_DIR):
        raise AttachmentValidationError("Access outside downloads directory is prohibited.")

    allowed = _allowed_attachments.get()
    if allowed is not None and path not in allowed:
        raise AttachmentValidationError("Only the attachment for this question may be read.")

    if not path.is_file():
        raise FileNotFoundError("File not found.")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AttachmentValidationError("Unsupported file format.")

    if path.stat().st_size > MAX_FILE_SIZE:
        raise AttachmentValidationError("File exceeds the maximum permitted size.")

    return str(path)

@contextmanager
def attachment_scope(file_path):
    if file_path is None:
        attachments = ()
    else:
        attachments = (Path(validate_file(file_path)),)
    token = _allowed_attachments.set(attachments)
    try:
        if attachments:
            yield str(attachments[0])
        else:
            yield None
    finally:
        _allowed_attachments.reset(token)


def get_file_info(file_path):
    path = Path(validate_file(file_path))

    information = {
        "file_name": path.name,
        "extension": path.suffix.lower(),
        "file_size": path.stat().st_size,
        "file_path": str(path)
    }
    return information
