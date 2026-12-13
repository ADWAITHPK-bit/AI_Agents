import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from evaluation.gaia_api import BASE_URL


RESULTS_DIR = Path("results")
RUN_VERSION = 1
VERSIONED_SETTINGS = (
    "MODEL_PROVIDER", "MODEL_NAME", "BACKUP_MODEL_NAME", "VISION_MODEL_NAME",
    "AUDIO_MODEL_NAME", "MAX_AGENT_STEPS", "MAX_RETRIES",
    *(f"{scope}_MAX_{kind}" for scope in ("QUESTION", "RUN")
      for kind in ("REQUESTS", "TOKENS", "SECONDS")),
)


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def settings_id():
    return fingerprint([RUN_VERSION, *(os.getenv(name) for name in VERSIONED_SETTINGS)])


def checkpoint_path(username, kind="evaluation"):
    account = fingerprint([BASE_URL, username.casefold()])
    target = RESULTS_DIR / f"{account}.{kind}.json"
    if RESULTS_DIR.is_symlink() or target.is_symlink():
        raise ValueError("Checkpoint storage cannot be a symbolic link.")
    return target


@contextmanager
def evaluation_lock(path):
    """Prevent concurrent CLI and UI writes to the same account checkpoint."""
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    if lock_path.is_symlink():
        raise ValueError("Checkpoint lock cannot be a symbolic link.")
    with lock_path.open("a+b") as file:
        if os.name == "nt":
            import msvcrt

            def acquire():
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file.seek(0)
        try:
            acquire()
        except OSError as error:
            raise RuntimeError("This checkpoint is already in use.") from error
        yield


def load_checkpoint(path):
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return None


def save_checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
            temporary = Path(file.name)
            json.dump(value, file, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
