"""Inference-free checks for supported GAIA image and audio containers."""
import mimetypes
import wave
import warnings
from pathlib import Path

from PIL import Image

from utils.file_handler import AUDIO_EXTENSIONS, validate_file


IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}


def inspect_image(file_path):
    path = Path(validate_file(file_path))
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            dimensions = image.size
            if image.format != IMAGE_FORMATS.get(path.suffix.lower()):
                raise ValueError("Unexpected image format.")
            image.verify()
        with Image.open(path) as image:
            image.load()
    return {"mime": mimetypes.guess_type(path)[0], "size_bytes": path.stat().st_size,
            "width": dimensions[0], "height": dimensions[1]}


def _mp3_frame_at_start(file):
    file.seek(0)
    header = file.read(10)
    if header.startswith(b"ID3"):
        if len(header) < 10 or any(byte & 128 for byte in header[6:]):
            return False
        size = sum(byte << (7 * index) for index, byte in enumerate(reversed(header[6:])))
        frame_offset = 10 + size
        if header[3] == 4 and header[5] & 16:
            frame_offset += 10
        file.seek(frame_offset)
    else:
        file.seek(0)
    data = file.read(4)
    return _mpeg_header(data)


def _mpeg_header(data):
    return (len(data) == 4 and data[0] == 255 and data[1] & 0xE0 == 0xE0
            and data[1] & 0x18 != 0x08 and data[1] & 6 != 0
            and data[2] >> 4 not in {0, 15} and data[2] & 12 != 12)


def inspect_audio(file_path):
    path = Path(validate_file(file_path))
    suffix = path.suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise ValueError("Unsupported audio upload format.")
    with path.open("rb") as file:
        header = file.read(64)
        if suffix == ".wav":
            with wave.open(str(path), "rb") as audio:
                size = audio.getnframes() * audio.getnchannels() * audio.getsampwidth()
                if size <= 0 or len(audio.readframes(audio.getnframes())) != size:
                    raise ValueError("Incomplete WAV audio data.")
            valid = True
        elif suffix in {".mp3", ".mpeg", ".mpga"}:
            valid = _mp3_frame_at_start(file) or (suffix == ".mpeg" and header.startswith(b"\x00\x00\x01\xba"))
        elif suffix == ".flac":
            valid = len(header) >= 42 and header.startswith(b"fLaC\x00\x00\x00\x22")
            valid |= len(header) >= 42 and header.startswith(b"fLaC\x80\x00\x00\x22")
        elif suffix == ".ogg":
            valid = header.startswith(b"OggS") and any(marker in header for marker in (b"OpusHead", b"vorbis", b"FLAC"))
        elif suffix == ".webm":
            valid = header.startswith(b"\x1a\x45\xdf\xa3") and b"webm" in header
        else:
            valid = len(header) >= 16 and header[4:8] == b"ftyp"
    if not valid:
        raise ValueError("Audio container signature does not match the filename.")
    check = "container header"
    if suffix == ".wav":
        check = "PCM data"
    return {"mime": mimetypes.guess_type(path)[0], "size_bytes": path.stat().st_size,
            "check": check,
            "provider_format": "Accepted Groq upload extension"}
