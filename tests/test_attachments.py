import json
import wave
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pymupdf
import pytest
import requests
from PIL import Image

from evaluation import checkpoints, evaluator, gaia_api
from scripts import debug_attachments
from tests.test_reliability import binary_response
from tools.pdf_reader import pdf_reader
from tools.source_reader import source_reader
from tools.spreadsheet_reader import spreadsheet_reader
from utils import file_handler
from utils.media_checks import inspect_audio, inspect_image


@pytest.fixture
def downloads(monkeypatch, tmp_path):
    monkeypatch.setattr(gaia_api, "DOWNLOAD_DIR", tmp_path)
    monkeypatch.setattr(file_handler, "DOWNLOAD_DIR", tmp_path)
    return tmp_path


def test_http_429_retry_after_then_exponential_retry(monkeypatch, downloads):
    get = Mock(side_effect=[
        binary_response(b"", 429, {"Retry-After": "4"}),
        binary_response(b"", 503),
        binary_response(b"source"),
    ])
    delay = Mock()
    monkeypatch.setattr(gaia_api.requests, "get", get)
    monkeypatch.setattr(gaia_api, "sleep", delay)
    monkeypatch.setenv("GAIA_ATTACHMENT_CONNECT_TIMEOUT", "2")
    monkeypatch.setenv("GAIA_ATTACHMENT_READ_TIMEOUT", "8")
    trace = gaia_api.RequestTrace()
    saved = gaia_api.download_file("task-a", "my source.py", trace=trace)
    assert Path(saved).name == "my source.py"
    assert get.call_args.kwargs["timeout"] == (2, 8)
    assert trace.status == 200 and trace.attempts == 3
    assert [call.args[0] for call in delay.call_args_list] == [4, 1]


def test_excessive_retry_hint_defers(monkeypatch, downloads):
    get = Mock(return_value=binary_response(b"", 429, {"Retry-After": "300"}))
    monkeypatch.setattr(gaia_api.requests, "get", get)
    with pytest.raises(requests.HTTPError):
        gaia_api.download_file("task-a", "source.py")
    get.assert_called_once()


def test_network_timeout_attempts_are_bounded(monkeypatch, downloads):
    get = Mock(side_effect=requests.ConnectTimeout("private URL"))
    delay = Mock()
    monkeypatch.setattr(gaia_api.requests, "get", get)
    monkeypatch.setattr(gaia_api, "sleep", delay)
    with pytest.raises(requests.ConnectTimeout):
        gaia_api.download_file("task-a", "source.py")
    assert get.call_count == 3
    assert [call.args[0] for call in delay.call_args_list] == [0.5, 1]


@pytest.mark.parametrize(("task", "name"), [
    ("../other", "source.py"), ("CON", "source.py"), ("task-a", "source?.py"),
    ("task-a", "C:\\source.py"), ("task-a", "payload.exe"),
])
def test_bad_attachment_metadata_rejected(monkeypatch, downloads, task, name):
    get = Mock()
    monkeypatch.setattr(gaia_api.requests, "get", get)
    with pytest.raises(gaia_api.AttachmentDownloadError):
        gaia_api.download_file(task, name)
    get.assert_not_called()


def test_invalid_length_and_corrupt_cache(monkeypatch, downloads):
    get = Mock(side_effect=[
        binary_response(b"first", headers={"Content-Length": "unknown"}),
        binary_response(b"second"),
    ])
    monkeypatch.setattr(gaia_api.requests, "get", get)
    first = gaia_api.RequestTrace()
    path = Path(gaia_api.download_file("task-a", "source.py", trace=first))
    assert first.content_length is None
    path.write_bytes(b"corrupted")
    assert Path(gaia_api.download_file("task-a", "source.py")).read_bytes() == b"second"
    trace = gaia_api.RequestTrace()
    gaia_api.download_file("task-a", "source.py", trace=trace)
    assert trace.cached and trace.attempts == 0 and get.call_count == 2


def test_interrupted_transfer_cleans_temporary_files(monkeypatch, downloads):
    response = binary_response(b"")

    def interrupted(chunk_size):
        yield b"part"
        raise requests.exceptions.ChunkedEncodingError("private payload")

    response.iter_content = interrupted
    get = Mock(return_value=response)
    monkeypatch.setattr(gaia_api.requests, "get", get)
    monkeypatch.setattr(gaia_api, "sleep", lambda seconds: None)
    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        gaia_api.download_file("task-a", "source.py")
    assert get.call_count == 3
    assert not list((downloads / "task-a").iterdir())


def test_json_error_response_is_not_saved(monkeypatch, downloads):
    get = Mock(return_value=binary_response(b'{"detail":"error"}'))
    monkeypatch.setattr(gaia_api.requests, "get", get)
    with pytest.raises(gaia_api.AttachmentDownloadError, match="JSON error"):
        gaia_api.download_file("task-a", "source.py")
    assert not list((downloads / "task-a").iterdir())


@pytest.mark.parametrize("extension", [".py", ".txt", ".json", ".md"])
def test_source_is_read_only(downloads, extension):
    path = downloads / ("source" + extension)
    path.write_text('{"data":"sample"}' if extension == ".json" else "print(1 + 2)")
    output = source_reader.invoke({"file_path": str(path)})
    assert output.startswith("1:")
    assert "sample" in output or "print(1 + 2)" in output


def test_spreadsheet_multiple_sheets_missing_values_and_next_page(downloads):
    book = downloads / "example.xlsx"
    with pd.ExcelWriter(book) as writer:
        pd.DataFrame({"Amount": [100, None, 300], "Code": ["A", "B", "C"]}).to_excel(
            writer, sheet_name="Details", index=False)
        pd.DataFrame({"Count": range(1, 103)}).to_excel(writer, sheet_name="Totals", index=False)
    first = spreadsheet_reader.invoke({"file_path": str(book)})
    assert "Details" in first and "Totals" in first and "Amount" in first
    assert "100" in first and ",B" in first
    page = spreadsheet_reader.invoke({"file_path": str(book), "sheet_name": "Totals", "start_row": 41})
    assert "First data row: 41" in page and "Next start_row: 81" in page

    csv = downloads / "wide.csv"
    pd.DataFrame({"Label": ["a" * 9000, "next"], "Value": [1, 2]}).to_csv(csv, index=False)
    clipped = spreadsheet_reader.invoke({"file_path": str(csv)})
    assert "[Row clipped]" in clipped and "Next start_row: 2" in clipped
    assert len(clipped) < 8000


def test_legacy_xls_routes_through_configured_reader(monkeypatch, downloads):
    path = downloads / "legacy.xls"
    path.touch()
    workbook = Mock()
    workbook.__enter__ = Mock(return_value=workbook)
    workbook.__exit__ = Mock(return_value=None)
    workbook.sheet_names = ["Legacy"]
    parse = Mock(return_value=pd.DataFrame({"Amount": [80]}))
    excel = Mock(return_value=workbook)
    monkeypatch.setattr(pd, "ExcelFile", excel)
    monkeypatch.setattr(pd, "read_excel", parse)
    assert "80" in spreadsheet_reader.invoke({"file_path": str(path)})
    excel.assert_called_once_with(path)
    assert parse.call_args.kwargs["sheet_name"] == "Legacy"


def test_pdf_reports_ocr_need_and_page_count(downloads):
    path = downloads / "sample.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((40, 40), "selectable")
        doc.new_page()
        doc.save(path)
    result = pdf_reader.invoke({"file_path": str(path)})
    assert "Pages: 2" in result and "selectable" in result and "OCR may be required" in result


def test_local_media_checks(downloads):
    image = downloads / "tiny.png"
    Image.new("RGB", (4, 3)).save(image)
    assert inspect_image(image)["width"] == 4
    audio = downloads / "sample.wav"
    with wave.open(str(audio), "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        file.writeframes(bytes(160))
    assert inspect_audio(audio)["check"] == "PCM data"
    mp3 = downloads / "fake.mp3"
    mp3.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="signature"):
        inspect_audio(mp3)


def test_diagnostic_404_recognizes_safe_detail_and_never_retries(monkeypatch, downloads):
    headers = {"Content-Type": "application/json"}
    body = b'{"detail":"No file path associated with task_id task-a."}'
    get = Mock(return_value=binary_response(body, 404, headers))
    monkeypatch.setattr(gaia_api.requests, "get", get)
    report, saved = debug_attachments.diagnose({"task_id": "task-a", "file_name": "source.py"}, refresh=True)
    assert report["http_status"] == 404 and report["failure_stage"] == "attachment_endpoint"
    assert "no file path mapped" in report["detail"]
    assert saved is None and not report["retryable"]
    get.assert_called_once()


def test_diagnostics_reuse_diagnostic_get_for_processing(monkeypatch, downloads, capsys):
    def questions(*, trace):
        trace.attempts += 1
        return [{"task_id": "task-a", "file_name": "code.py"}]

    get = Mock(return_value=binary_response(b"print(42)\n"))
    monkeypatch.setattr(debug_attachments, "get_questions", questions)
    monkeypatch.setattr(gaia_api.requests, "get", get)
    assert debug_attachments.main([]) == 0
    output = capsys.readouterr().out
    assert '"processing": "success"' in output
    assert '"http_attempts": 2' in output
    assert '"inference_invocations_in_diagnostics": 0' in output
    assert "print(42)" not in output
    get.assert_called_once()


def test_permanent_attachment_failure_keeps_previous_answers(monkeypatch, downloads):
    monkeypatch.setattr(checkpoints, "RESULTS_DIR", downloads / "checkpoints")
    monkeypatch.setattr(evaluator, "get_questions", lambda: [
        {"task_id": "plain", "question": "one"},
        {"task_id": "media", "question": "two", "file_name": "sample.xlsx"},
    ])
    get = Mock(return_value=binary_response(json.dumps({"detail": "token should stay private"}).encode(), 404,
                                            {"Content-Type": "application/json"}))
    monkeypatch.setattr(gaia_api.requests, "get", get)
    agent = Mock(return_value=("saved answer", True))
    _, results = evaluator.evaluate_agent(agent, username="owner")
    assert results["Status"].tolist() == ["Completed", "Failed"]
    assert results["Exception"].tolist() == ["", "HTTPError"]
    assert "private" not in results["Details"].iloc[1]
    answers, _ = evaluator.evaluate_agent(agent, username="owner", mode="retry_failed")
    assert answers[0]["submitted_answer"] == "saved answer"
    assert answers[1]["submitted_answer"] == ""
    get.assert_called_once()
    agent.assert_called_once()
