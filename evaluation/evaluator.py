import re
from time import monotonic

import pandas as pd

from evaluation.checkpoints import (checkpoint_path, evaluation_lock, fingerprint, load_checkpoint,
                                    save_checkpoint, settings_id)
from evaluation.gaia_api import attachment_error, download_file, get_questions
from utils.answer_formatter import bare_count, expects_bare_count
from utils.budget import Budget, BudgetExceeded, diagnostic_events, run_budget, scoped
from utils.diagnostics import log_failure


SUBMISSION_TEXT_TRANSLATION = str.maketrans({"\u00ad": None, "\u00a0": " ", "\u202f": " "})


def question_metrics(events):
    provider_failures = []
    providers = dict()
    model_calls = 0
    fallbacks = 0
    rate_limit_errors = 0
    tools = 0
    repeated_tools = 0
    verification_attempts = 0
    usage = []
    failure_fields = ("provider", "stage", "status", "kind", "provider_code", "tools_bound", "message_count")

    for event in events:
        event_type = event["event"]
        if event_type == "provider_failure":
            failure = {}
            for field in failure_fields:
                if field in event:
                    failure[field] = event[field]
            provider_failures.append(failure)
            if event.get("status") == 429:
                rate_limit_errors += 1
        elif event_type == "model":
            model_calls += 1
            providers[event["provider"]] = None
        elif event_type == "usage":
            usage.append(event["tokens"])
        elif event_type == "fallback":
            fallbacks += 1
        elif event_type == "tool":
            tools += 1
        elif event_type == "tool_request" and event["repeated"]:
            repeated_tools += 1
        elif event_type == "verification":
            verification_attempts += 1

    reported_tokens = None
    if usage:
        reported_tokens = sum(usage)
    return {
        "model_calls": model_calls,
        "providers": list(providers),
        "fallbacks": fallbacks,
        "rate_limit_errors": rate_limit_errors,
        "provider_failures": provider_failures,
        "tools": tools,
        "repeated_tools": repeated_tools,
        "verification_attempts": verification_attempts,
        "reported_tokens": reported_tokens,
        "token_reports": len(usage),
    }


def result_views(checkpoint):
    answers = []
    rows = []
    for task_id, item in checkpoint["tasks"].items():
        answer = item["answer"].translate(SUBMISSION_TEXT_TRANSLATION)
        status = item["status"]
        if checkpoint.get("no_attachments") and item.get("file") and not item["answer"]:
            status = "Attachment blocked"

        answers.append({"task_id": task_id, "submitted_answer": answer})
        rows.append({
            "Task ID": task_id, "Question": item["question"], "Submitted Answer": answer,
            "Status": status,
            "Requires attachment": bool(item.get("file")), "Stage": item.get("stage", ""),
            "Error category": item.get("error", ""), "Exception": item.get("error_class", ""),
            "Details": item.get("detail", ""), "Retryable": item.get("retryable"),
            "Verified": item.get("verified"),
            "Seconds": item.get("seconds"), "Metrics": item.get("metrics"), "Recheck": item.get("recheck"),
        })
    return answers, pd.DataFrame(rows)


def _save(path, checkpoint, task_id=""):
    if path is None:
        return
    try:
        save_checkpoint(path, checkpoint)
    except Exception as error:
        log_failure(error, stage="checkpoint_write", task_id=task_id)
        raise


def evaluate_agent(agent, *, username=None, mode="resume", progress=None,
                   no_attachments=False, batch_size=None, manifest=None, recheck_task=None):
    path = None
    if username:
        path = checkpoint_path(username)
    with evaluation_lock(path):
        return _evaluate_agent(agent, path, mode, progress, no_attachments, batch_size, manifest, recheck_task)


def _evaluate_agent(agent, path, mode, progress, no_attachments, batch_size, manifest, recheck_task):
    if mode not in {"resume", "retry_failed", "fresh"}:
        raise ValueError("Unknown evaluation mode.")
    if batch_size is not None and batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if recheck_task is not None and mode != "resume":
        raise ValueError("A targeted recheck cannot be combined with another evaluation mode.")
    prior = None
    if path and mode != "fresh":
        prior = load_checkpoint(path)
    configuration = settings_id()
    # Execution settings can change between shells. Reuse records only when
    # the task fingerprint still matches, regardless of which provider ran it.
    previous = {}
    if prior:
        previous = prior["tasks"]
    tasks = {}
    try:
        if manifest is not None:
            questions = manifest
        else:
            questions = get_questions()
    except Exception as error:
        log_failure(error, stage="question_fetch", provider="gaia")
        raise
    for item in questions:
        task_id = item.get("task_id")
        question = item.get("question")
        if not task_id or not question:
            continue
        file_name = item.get("file_name") or ""
        identity = fingerprint([question, file_name])
        cached = previous.get(task_id, {})
        if cached.get("fingerprint") == identity:
            tasks[task_id] = cached
        else:
            tasks[task_id] = {
                "question": question, "file": file_name, "fingerprint": identity,
                "status": "Pending", "answer": "", "verified": None,
            }
    if recheck_task is not None:
        if recheck_task not in tasks:
            raise ValueError("The selected task is missing from the question manifest.")
        if no_attachments and tasks[recheck_task]["file"]:
            raise ValueError("The selected task requires an attachment.")
        tasks[recheck_task]["recheck"] = {"status": "pending"}
    checkpoint = {"configuration": configuration, "tasks": tasks, "no_attachments": no_attachments}
    _save(path, checkpoint)
    budget = Budget.from_env("RUN", (180, 800000, 1200))
    attempted = 0
    with scoped(run_budget, budget):
        for index, (task_id, item) in enumerate(tasks.items(), start=1):
            if recheck_task is not None:
                if task_id != recheck_task:
                    continue
                item = item.copy()
            else:
                if item["answer"] or (no_attachments and item["file"]):
                    continue
                if mode == "retry_failed" and (item["status"] != "Failed" or not item.get("retryable", True)):
                    continue
                if mode == "resume" and item["status"] == "Failed" and not item.get("resume_on_next_run"):
                    continue
            if batch_size is not None and attempted >= batch_size:
                break
            if budget.requests < 1 or budget.tokens < 1 or monotonic() >= budget.deadline:
                break
            if progress:
                progress((index - 1) / len(tasks), desc=f"Question {index}/{len(tasks)}")
            attempted += 1
            started = monotonic()
            events = []
            stage = "attachment_download"
            stop = False
            try:
                file_path = download_file(task_id, item["file"])
                stage = "model_invocation"
                with scoped(diagnostic_events, events):
                    result = agent(question=item["question"], task_id=task_id, file_path=file_path)
                if isinstance(result, tuple):
                    answer, verified = result
                else:
                    answer = result
                    verified = None

                if answer is None:
                    answer = ""
                else:
                    answer = str(answer).strip()

                item.update(answer=answer, error_class="", detail="", resume_on_next_run=False)
                if answer:
                    item.update(verified=verified, status="Completed", stage="", error="", retryable=False)
                else:
                    item.update(verified=None, status="Failed", stage="answer_formatting",
                                error="empty_answer", retryable=True)
            except Exception as error:
                if stage == "attachment_download":
                    stage, category, detail, retryable = attachment_error(
                        error, getattr(error, "gaia_stage", stage)
                    )
                    if category in {"attachment_path", "attachment_type"}:
                        stage = "attachment_validation"
                else:
                    stage = getattr(error, "gaia_stage", stage)
                    if stage in {"planner", "reasoning", "verification", "answer"}:
                        stage = "model_invocation"
                    elif stage == "formatter":
                        stage = "answer_formatting"
                    category = getattr(error, "diagnostic_category", "agent_failure")
                    if hasattr(error, "failures"):
                        category = "providers_unavailable"
                    detail = "See the exception class and stage."
                    retryable = True
                log_failure(error, stage=stage, task_id=task_id, started=started)
                stop = getattr(error, "deferred", False)
                if isinstance(error, BudgetExceeded):
                    stop = (budget.requests < 1 or budget.tokens < 4096
                            or monotonic() >= budget.deadline)
                item.update(status="Failed", answer="", verified=None, stage=stage, error=category,
                            error_class=type(error).__name__, detail=detail, retryable=retryable,
                            resume_on_next_run=stop and retryable)
            item["seconds"] = round(monotonic() - started, 2)
            item["metrics"] = question_metrics(events)
            if recheck_task is not None:
                confirmed = bool(item["answer"]) and item["verified"] is True
                if confirmed:
                    recheck_status = "verified"
                elif item["answer"]:
                    recheck_status = "unverified"
                else:
                    recheck_status = "failed"
                recheck = {
                    "status": recheck_status,
                    "seconds": item["seconds"], "stage": item["stage"], "error": item["error"],
                    "metrics": item["metrics"],
                }
                outcome = next((event["reason"] for event in reversed(events)
                                if event["event"] == "verification_outcome"), None)
                if outcome is not None:
                    recheck["verification_reason"] = outcome
                candidate = item["answer"]
                if not confirmed and len(candidate) <= 120 and re.fullmatch(r"(?:[^\W_]|[ ,.'’\-])+", candidate):
                    recheck["unverified_candidate"] = candidate
                if item["answer"] and not confirmed and expects_bare_count(item["question"]):
                    candidate = bare_count(item["answer"])
                    if candidate is not None:
                        recheck["unverified_count"] = candidate
                if confirmed:
                    tasks[task_id] = item
                tasks[task_id]["recheck"] = recheck
            _save(path, checkpoint, task_id)
            if stop:
                break
    if progress:
        progress(1, desc="Saved evaluation results")
    return result_views(checkpoint)
