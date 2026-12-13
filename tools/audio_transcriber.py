import os
from groq import Groq
from dotenv import load_dotenv
from langchain_core.tools import tool

from time import monotonic
from utils.budget import record_event, reserve, task_context
from utils.diagnostics import log_failure
from utils.file_handler import AUDIO_EXTENSIONS, AttachmentValidationError, validate_file

load_dotenv()

@tool
def audio_transcriber(file_path: str) -> str:
    """Transcribe an audio recording into text.
    Use this tool to extract spoken information from audio files."""
    from agent.model import postpone_provider, provider_available

    model_name = os.getenv("AUDIO_MODEL_NAME") or "whisper-large-v3"
    started = monotonic()
    try:
        file_path = validate_file(file_path)

        extension = os.path.splitext(file_path)[1].lower()
        if extension not in AUDIO_EXTENSIONS:
            return "Unsupported audio format."

        if not provider_available("groq", model_name):
            return "Audio transcription temporarily unavailable due to provider cooldown."

        client = Groq(
            api_key=os.getenv("GROQ_API_KEY"),
            timeout=30,
            max_retries=0,
        )

        reserve(2000)
        with open(file_path, "rb") as audio_file:
            record_event("model", provider="groq", model=model_name)
            response = client.audio.transcriptions.create(
                file=audio_file,
                model=model_name,
                response_format="json"
            )
        text = response.text
        return text

    except FileNotFoundError:
        return "Audio file not found."
    except AttachmentValidationError as error:
        return f"Audio transcription failed: {error}"
    except Exception as error:
        failure = log_failure(error, stage="tool", task_id=task_context.get(),
                              provider="groq", model=model_name, started=started)
        record_event("provider_failure", provider="groq", model=model_name,
                     error_class=type(error).__name__, status=failure.status)
        postpone_provider("groq", model_name, failure)
        return f"Audio transcription failed: {type(error).__name__}"
