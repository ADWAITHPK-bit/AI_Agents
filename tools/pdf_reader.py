import pymupdf
from langchain_core.tools import tool

from utils.file_handler import AttachmentValidationError, validate_file


@tool
def pdf_reader(file_path: str, start_page: int = 1) -> str:
    """Extract selectable text from a local PDF, starting at the requested 1-based page."""
    try:
        file_path = validate_file(file_path)
        if not file_path.lower().endswith(".pdf"):
            return "Invalid file format. Expected a PDF."

        with pymupdf.open(file_path) as document:
            return render_pdf(document, start_page)

    except FileNotFoundError:
        return "PDF file not found."
    except AttachmentValidationError as error:
        return f"PDF reading failed: {error}"
    except Exception as error:
        return f"PDF reading failed: {type(error).__name__}"


def render_pdf(document, start_page):
    if not 1 <= start_page <= document.page_count:
        return "PDF reading failed: page is out of range."

    output = [f"Pages: {document.page_count}"]
    used = len(output[0])
    for number in range(start_page, min(start_page + 12, document.page_count + 1)):
        text = document[number - 1].get_text().strip()
        block = f"Page {number}:\n" + (text or "[No selectable text. OCR may be required.]")
        if used + len(block) > 7300:
            if number == start_page:
                output.append(block[:7300 - used] + "\n[Page text clipped]")
                number += 1
            if number <= document.page_count:
                output.append(f"Next start_page: {number}")
            break
        output.append(block)
        used += len(block) + 1
    else:
        if number < document.page_count:
            output.append(f"Next start_page: {number + 1}")
    return "\n".join(output)
