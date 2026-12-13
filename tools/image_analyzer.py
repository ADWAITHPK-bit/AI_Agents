import os
import base64
import mimetypes
"""
standardized labels that identify the nature and
format of data sent over the internet,
enabling software to process content correctly
"""
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from time import monotonic
from utils.budget import record_event, reserve, task_context
from utils.diagnostics import log_failure
from utils.file_handler import AttachmentValidationError, validate_file

load_dotenv()

@tool
def image_analyzer(file_path: str, question: str) -> str:
    """Analyze an image and answer questions about its visual content,
    including text, objects, diagrams, charts and screenshots."""
    from agent.model import postpone_provider, provider_available

    model_name = os.getenv("VISION_MODEL_NAME") or os.getenv("MODEL_NAME") or "gemini-3.8-flash"
    started = monotonic()
    try:
        file_path = validate_file(file_path)
        
        mime_type = mimetypes.guess_type(file_path)[0]

        if mime_type not in ["image/jpeg", "image/png", "image/webp"]:
            return "Unsupported image format."

        if not provider_available("google", model_name):
            return "Image analysis temporarily unavailable due to provider cooldown."

        with open(file_path, "rb") as image_file:

            image_data = base64.b64encode(
                image_file.read()
            ).decode("utf-8")

        model = ChatGoogleGenerativeAI(
            model=model_name,
            api_key=os.getenv("GOOGLE_API_KEY"),
            timeout=30,
            max_output_tokens=2048,
            max_retries=0
        )

        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": question
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{image_data}"
                    }
                }
            ]
        )

        reserve(4000)
        record_event("model", provider="google", model=model_name)
        response = model.invoke([message])

        # Extract the textual response
        if isinstance(response.content, str):
            return response.content

        output = []

        for block in response.content:
            if isinstance(block, dict) and block.get("type") == "text":
                output.append(block.get("text", ""))
        return "\n".join(output)

    except FileNotFoundError:
        return "Image file not found."
    except AttachmentValidationError as error:
        return f"Image analysis failed: {error}"
    except Exception as error:
        failure = log_failure(error, stage="tool", task_id=task_context.get(),
                              provider="google", model=model_name, started=started)
        record_event("provider_failure", provider="google", model=model_name,
                     error_class=type(error).__name__, status=failure.status)
        postpone_provider("google", model_name, failure)
        return f"Image analysis failed: {type(error).__name__}"
