"""Check GAIA attachments using one download path and local file tools."""
import argparse
import json
from pathlib import Path
from time import monotonic

from evaluation.gaia_api import RequestTrace, attachment_error, download_file, get_questions
from utils.file_handler import AUDIO_EXTENSIONS, attachment_scope
from utils.media_checks import IMAGE_FORMATS, inspect_audio, inspect_image


def _display_name(value):
    if not isinstance(value, str) or any(char in value for char in "/\\?\r\n"):
        return "[invalid filename]"
    return value[:240]


def _process(path):
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_FORMATS:
        return "image", inspect_image(path)
    if suffix in AUDIO_EXTENSIONS:
        return "audio", inspect_audio(path)
    if suffix in {".csv", ".xlsx", ".xls"}:
        from tools.spreadsheet_reader import spreadsheet_reader

        output = spreadsheet_reader.invoke({"file_path": path})
        if "Data (CSV):" not in output:
            raise ValueError("Spreadsheet processing failed.")
        return "spreadsheet", {"first_page": True, "more_rows": "Next start_row:" in output}
    if suffix in {".py", ".txt", ".json", ".md"}:
        from tools.source_reader import source_reader

        output = source_reader.invoke({"file_path": path})
        if not output.startswith("1:"):
            raise ValueError("Source processing failed.")
        return "read-only source", {"first_page": True, "more_lines": "Next start_line:" in output}
    from tools.pdf_reader import pdf_reader

    output = pdf_reader.invoke({"file_path": path})
    if not output.startswith("Pages:"):
        raise ValueError("PDF processing failed.")
    return "PDF", {"pages": int(output.splitlines()[0].split()[-1]),
                   "ocr_may_be_required": "[No selectable text." in output}


def diagnose(item, *, refresh):
    started = monotonic()
    trace = RequestTrace()
    filename = _display_name(item.get("file_name"))
    task_id = item.get("task_id")
    safe_task = task_id if isinstance(task_id, str) and all(
        char.isascii() and (char.isalnum() or char in "_-") for char in task_id
    ) else "[invalid task ID]"
    entry = {
        "task_id": safe_task, "filename": filename, "extension": Path(filename).suffix.lower(),
        "download": "failed", "validation": "not reached", "processing": "not reached",
    }
    path = None
    stage = "attachment_validation"
    try:
        path = download_file(task_id, item["file_name"], trace=trace, refresh=refresh)
        if trace.cached:
            download_status = "cache"
        else:
            download_status = "success"
        entry.update(download=download_status, validation="failed")
        with attachment_scope(path) as scoped_path:
            entry.update(validation="success", processing="failed")
            stage = "attachment_processing"
            label, details = _process(scoped_path)
            entry.update(processing="success", reader=label, local=details)
    except Exception as error:
        if path is None:
            stage = trace.stage
        if path is None and trace.received:
            if stage == "attachment_validation":
                validation_status = "failed"
            else:
                validation_status = "success"
            entry.update(download="received", validation=validation_status)
        failure_stage, category, detail, retryable = attachment_error(error, stage)
        entry.update(failure_stage=failure_stage, error_class=type(error).__name__,
                     error_category=category, detail=detail, retryable=retryable)
    entry.update(http_status=trace.status, content_type=trace.content_type,
                 content_length=trace.content_length, redirect_statuses=trace.redirects,
                 request_attempts=trace.attempts, request_seconds=round(trace.request_seconds, 3),
                 elapsed_seconds=round(monotonic() - started, 3))
    return entry, path


def _print(value):
    print(json.dumps(value, ensure_ascii=True, indent=2))


def _integrate(item, path):
    # This mode is deliberately opt-in and runs exactly one question, with no scoring call.
    from agent.graph import run_agent_details
    from utils.budget import diagnostic_events, scoped

    started = monotonic()
    events = []
    with scoped(diagnostic_events, events):
        try:
            answer, verified = run_agent_details(item["question"], item["task_id"], path)
        except Exception as error:
            result = {"error_class": type(error).__name__, "stage": getattr(error, "gaia_stage", "agent")}
        else:
            result = {"answer": answer, "verified": verified}
    result.update(model_invocations=sum(e["event"] == "model" for e in events),
                  tools=[e["name"] for e in events if e["event"] == "tool"],
                  attachment_processing=[e["success"] for e in events if e["event"] == "attachment_processing"],
                  provider_failures=[e for e in events if e["event"] == "provider_failure"],
                  elapsed_seconds=round(monotonic() - started, 3))
    _print({"integration": result})
    if result.get("answer"):
        return 0
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", help="Check only one attachment.")
    parser.add_argument("--use-cache", action="store_true", help="Allow verified cached files in place of live GETs.")
    parser.add_argument("--run-spreadsheet-agent", action="store_true",
                        help="Opt in to one live agent run. Requires --task-id for a spreadsheet.")
    args = parser.parse_args(argv)
    if args.run_spreadsheet_agent and not args.task_id:
        parser.error("--run-spreadsheet-agent requires --task-id")

    questions_trace = RequestTrace()
    print("Attachment diagnostics")
    try:
        questions = get_questions(trace=questions_trace)
        entries = [item for item in questions if item.get("file_name")
                   and (args.task_id is None or item.get("task_id") == args.task_id)]
    except Exception as error:
        _, category, detail, _ = attachment_error(error, "question_fetch")
        _print({"stage": "question_fetch", "error_class": type(error).__name__, "error_category": category,
                "http_status": questions_trace.status, "detail": detail, "request_attempts": questions_trace.attempts})
        return 1

    if args.run_spreadsheet_agent and (
        len(entries) != 1 or Path(entries[0]["file_name"]).suffix.lower() not in {".csv", ".xlsx", ".xls"}
    ):
        parser.error("the selected task must have a spreadsheet attachment")

    reports = []
    last_path = None
    for item in entries:
        report, last_path = diagnose(item, refresh=not args.use_cache)
        reports.append(report)
        _print(report)

    ready = sum(item["processing"] == "success" for item in reports)
    _print({
        "attachments_discovered": len(reports),
        "downloads_successful": sum(item["download"] == "success" for item in reports),
        "cached": sum(item["download"] == "cache" for item in reports),
        "processing_successful": ready,
        "attachments_with_failures": len(reports) - ready,
        "http_attempts": questions_trace.attempts + sum(r["request_attempts"] for r in reports),
        "redirect_responses": len(questions_trace.redirects) + sum(len(r["redirect_statuses"]) for r in reports),
        "inference_invocations_in_diagnostics": 0,
    })
    if args.run_spreadsheet_agent and ready == 1:
        return _integrate(entries[0], last_path)
    if reports and ready == len(reports):
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
