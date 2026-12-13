from pathlib import Path

from langchain_core.tools import tool

from utils.file_handler import AttachmentValidationError, validate_file


@tool
def source_reader(file_path: str, start_line: int = 1) -> str:
    """Read a page of the current .py, .txt, .json or .md attachment as text without executing it."""
    try:
        path = Path(validate_file(file_path))
        if path.suffix.lower() not in {".py", ".txt", ".json", ".md"}:
            return "Unsupported source file format."
        if start_line < 1:
            return "Start line must be positive."
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        lines = text.splitlines()
        page = "\n".join(f"{n}: {line[:1000]}" for n, line in
                         enumerate(lines[start_line - 1:start_line + 39], start_line))
        next_start_line = start_line + 40
        if len(lines) >= next_start_line:
            page += f"\nNext start_line: {next_start_line}"
        return page
    except (AttachmentValidationError, FileNotFoundError) as error:
        return str(error)
