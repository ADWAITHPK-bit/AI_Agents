from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from utils.file_handler import AttachmentValidationError, validate_file


PAGE_ROWS = 40
OUTPUT_CHARS = 7400


@tool
def spreadsheet_reader(file_path: str, sheet_name: str | None = None, start_row: int = 1) -> str:
    """Read one page of a CSV or Excel sheet. Data rows are numbered from 1.
    Excel output lists sheet names. Pass sheet_name or the reported next start_row to continue.
    """
    try:
        path = Path(validate_file(file_path))
        if start_row < 1:
            return "Spreadsheet reading failed: start_row must be positive."
        options = {"skiprows": range(1, start_row), "nrows": PAGE_ROWS + 1}
        if path.suffix.lower() == ".csv":
            if sheet_name is not None:
                return "Spreadsheet reading failed: CSV files do not have worksheets."
            header = ""
            frame = pd.read_csv(path, **options)
        elif path.suffix.lower() in {".xlsx", ".xls"}:
            with pd.ExcelFile(path) as workbook:
                if sheet_name is None:
                    sheet = workbook.sheet_names[0]
                else:
                    sheet = sheet_name
                if sheet not in workbook.sheet_names:
                    return "Spreadsheet reading failed: worksheet was not found."
                header = f"Sheet Name: {sheet}\nSheet names: {workbook.sheet_names}\n"
                frame = pd.read_excel(workbook, sheet_name=sheet, **options)
        else:
            return "Unsupported spreadsheet format."

        rows = min(PAGE_ROWS, len(frame))
        metadata = f"Columns: {len(frame.columns)}\nColumn names: {list(frame.columns)}\nData (CSV):\n"
        prefix = (header + metadata)[:1800]
        while rows:
            table = frame.iloc[:rows].to_csv(index=False)
            if len(prefix) + len(table) <= OUTPUT_CHARS:
                break
            rows //= 2
        else:
            table = ""
            if len(frame):
                first_row = frame.iloc[:1].to_csv(index=False)
                remaining_chars = OUTPUT_CHARS - len(prefix)
                table = first_row[:remaining_chars] + "\n[Row clipped]\n"
            rows = int(bool(len(frame)))

        next_page = ""
        if len(frame) > rows:
            next_page = f"Next start_row: {start_row + rows}\n"
        return f"{prefix}\nRows: {rows}\nFirst data row: {start_row}\n{table}{next_page}"

    except FileNotFoundError:
        return "Spreadsheet file not found."
    except AttachmentValidationError as error:
        return f"Spreadsheet reading failed: {error}"
    except Exception as error:
        return f"Spreadsheet reading failed: {type(error).__name__}"
