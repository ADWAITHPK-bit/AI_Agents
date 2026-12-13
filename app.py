import os
from threading import Lock
from time import monotonic

import gradio as gr

from dotenv import load_dotenv

# Import our LangGraph agent
from agent.graph import run_agent_details

# Import evaluation functions
from evaluation.evaluator import evaluate_agent, result_views
from evaluation.checkpoints import checkpoint_path, evaluation_lock, fingerprint, load_checkpoint, save_checkpoint, settings_id
from evaluation.submission import format_score, submit_answers

# Import logging utility
from utils import get_logger
from utils.diagnostics import log_failure


# Load environment variables
load_dotenv()

# Initialize logger
logger = get_logger(__name__)
EVALUATION_COOLDOWN_SECONDS = 300
_evaluation_lock = Lock()
_next_evaluation_at = 0.0


def _authorized_username(profile):
    if profile is None:
        return None, "Please log in to Hugging Face."
    username = profile.username
    owner = os.getenv("SPACE_ID", "").partition("/")[0]
    allowed_users = {
        name.strip().casefold()
        for name in os.getenv("GAIA_EVALUATOR_USERS", owner).split(",")
        if name.strip()
    }
    if username.casefold() not in allowed_users:
        return None, "Your account is not authorized to use this evaluation."
    return username, None


def run_evaluation(mode, profile: gr.OAuthProfile | None, progress=gr.Progress()):
    global _next_evaluation_at

    username, error = _authorized_username(profile)
    if error:
        return error, None
    if not _evaluation_lock.acquire(blocking=False):
        return "An evaluation or submission is already active.", None
    try:
        now = monotonic()
        if now < _next_evaluation_at:
            return "An evaluation was started recently. Please wait before trying again.", None
        _next_evaluation_at = now + EVALUATION_COOLDOWN_SECONDS
        answers, results = evaluate_agent(run_agent_details, username=username, mode=mode, progress=progress)
        answered = sum(bool(item["submitted_answer"]) for item in answers)
        failed = 0
        if len(results):
            failed = int((results["Status"] == "Failed").sum())
        pending = len(answers) - answered - failed
        return f"{answered}/{len(answers)} answered, {failed} failed, {pending} pending. Results saved.", results
    except Exception as error:
        log_failure(error, stage="evaluation")
        return "Evaluation stopped. Check the application log and any saved results.", None
    finally:
        _evaluation_lock.release()


def submit_saved(allow_incomplete, profile: gr.OAuthProfile | None):
    username, error = _authorized_username(profile)
    if error:
        return error, None
    if not _evaluation_lock.acquire(blocking=False):
        return "An evaluation or submission is already active.", None
    try:
        path = checkpoint_path(username)
        with evaluation_lock(path):
            return _submit_checkpoint(username, allow_incomplete, path)
    except Exception as error:
        log_failure(error, stage="submission", provider="gaia")
        return "Submission could not be completed. Check the application log.", None
    finally:
        _evaluation_lock.release()


def _submit_checkpoint(username, allow_incomplete, path):
    if not os.getenv("SPACE_ID", "").strip():
        return "Set SPACE_ID to your Hugging Face owner/space before submitting.", None
    saved = load_checkpoint(path)
    if not saved or saved["configuration"] != settings_id():
        return "Run or resume the evaluation with the current settings first.", None
    entries, results = result_views(saved)
    if not any(item["submitted_answer"] for item in entries):
        return "There are no saved answers to submit.", results
    if any(not item["submitted_answer"] for item in entries) and not allow_incomplete:
        return "Confirm incomplete submission before submitting this run.", results

    key = fingerprint(sorted(entries, key=lambda item: item["task_id"]))
    journal_path = checkpoint_path(username, "submissions")
    journal = load_checkpoint(journal_path) or {}
    if key in journal:
        message = {
            "completed": "These answers were already submitted.",
            "pending": "A previous submission may have reached GAIA. Check GAIA before sending another submission.",
        }
        return message[journal[key]], results

    # Persist before POST so an interrupted or timed-out request is never silently repeated.
    journal[key] = "pending"
    save_checkpoint(journal_path, journal)
    started = monotonic()
    try:
        result = submit_answers(username=username, answers=entries)
    except Exception as error:
        failure = log_failure(error, stage="submission", provider="gaia", started=started)
        if failure.status is not None and 400 <= failure.status < 500 and failure.status != 408:
            del journal[key]
            save_checkpoint(journal_path, journal)
            return f"GAIA rejected the submission (HTTP {failure.status}).", results
        return "Submission outcome is uncertain. Check GAIA before submitting again.", results
    journal[key] = "completed"
    save_checkpoint(journal_path, journal)
    return format_score(result), results


with gr.Blocks() as demo:
    gr.Markdown("# GAIA Autonomous AI Agent")
    gr.Markdown("Sign in to run or resume the evaluation. Submit saved answers when the results are ready.")
    gr.LoginButton()

    mode = gr.Dropdown(
        choices=[("Resume pending questions", "resume"),
                 ("Retry failed questions only", "retry_failed"),
                 ("Start fresh and replace saved evaluation", "fresh")],
        value="resume",
        label="Evaluation mode",
    )
    run_button = gr.Button("Run / Resume Evaluation", variant="primary")
    allow_incomplete = gr.Checkbox(label="I confirm submitting incomplete results")
    submit_button = gr.Button("Submit Saved Answers")
    status_output = gr.Textbox(label="Run or submission status", lines=5, interactive=False)
    results_table = gr.Dataframe(label="Questions and agent answers", wrap=True, interactive=False)

    run_button.click(run_evaluation, inputs=[mode], outputs=[status_output, results_table],
                     concurrency_limit=1)
    submit_button.click(submit_saved, inputs=[allow_incomplete], outputs=[status_output, results_table],
                        concurrency_limit=1)


if __name__ == "__main__":

    logger.info("Starting GAIA LangGraph Agent")

    space_id = os.getenv("SPACE_ID")

    if space_id:

        logger.info(f"Hugging Face Space: {space_id}")

    else:

        logger.info("Running in local environment.")

    # Enable request queuing
    demo.queue()

    # Launch Gradio
    demo.launch(
        share=False
    )
