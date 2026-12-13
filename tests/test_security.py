from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agent.graph import run_agent
from evaluation import gaia_api
from tools.calculator import calculator
from tools.python_executor import python_executor
from utils import file_handler


def test_agent_file_scope_allows_only_the_current_attachment(monkeypatch, tmp_path):
    current = tmp_path / "current.csv"
    other = tmp_path / "other.csv"
    current.write_text("current")
    other.write_text("other")
    monkeypatch.setattr(file_handler, "DOWNLOAD_DIR", tmp_path.resolve())

    def invoke(state, config):
        assert config["recursion_limit"] > 0
        assert file_handler.validate_file(state["file_path"]) == str(current.resolve())
        with pytest.raises(file_handler.AttachmentValidationError, match="this question"):
            file_handler.validate_file(other)
        return {"final_answer": "done"}

    with patch("agent.graph.build_graph", return_value=SimpleNamespace(invoke=invoke)):
        assert run_agent("Read the attachment", file_path=str(current)) == "done"
    assert file_handler.validate_file(other) == str(other.resolve())


def test_agent_without_attachment_cannot_read_downloads(monkeypatch, tmp_path):
    attachment = tmp_path / "attachment.csv"
    attachment.write_text("example")
    monkeypatch.setattr(file_handler, "DOWNLOAD_DIR", tmp_path.resolve())

    with file_handler.attachment_scope(None):
        with pytest.raises(file_handler.AttachmentValidationError, match="this question"):
            file_handler.validate_file(attachment)


def test_graph_tools_enforce_attachment_scope(monkeypatch, tmp_path):
    current = tmp_path / "current.csv"
    other = tmp_path / "other.csv"
    current.write_text("item\nallowed\n")
    other.write_text("item\nprivate\n")
    monkeypatch.setattr(file_handler, "DOWNLOAD_DIR", tmp_path.resolve())

    tool_calls = [
        {"name": "spreadsheet_reader", "args": {"file_path": str(path)}, "id": call_id}
        for path, call_id in ((current, "current"), (other, "other"))
    ]
    with (
        patch("agent.nodes.model") as model,
        patch("agent.nodes.tool_model") as tool_model,
    ):
        model.invoke.side_effect = [
            AIMessage(content="Read the requested file"),
            AIMessage(content='{"verified": true, "feedback": "Correct"}'),
        ]
        tool_model.invoke.side_effect = [
            AIMessage(content="", tool_calls=tool_calls),
            AIMessage(content="allowed"),
        ]
        assert run_agent("Read my file", file_path=str(current)) == "allowed"

    results = {
        message.tool_call_id: message.content
        for message in tool_model.invoke.call_args.args[0]
        if isinstance(message, ToolMessage)
    }
    assert "allowed" in results["current"]
    assert "Only the attachment for this question may be read" in results["other"]


def test_oversized_download_preserves_existing_file(monkeypatch, tmp_path):
    task_directory = tmp_path / "task-001"
    task_directory.mkdir()
    attachment = task_directory / "example.csv"
    attachment.write_bytes(b"old")
    monkeypatch.setattr(gaia_api, "DOWNLOAD_DIR", tmp_path.resolve())
    monkeypatch.setattr(gaia_api, "MAX_FILE_SIZE", 4)

    with patch.object(gaia_api.requests, "get") as request:
        response = request.return_value.__enter__.return_value
        response.status_code = 200
        response.iter_content.return_value = [b"abc", b"de"]
        with pytest.raises(ValueError, match="maximum permitted size"):
            gaia_api.download_file("task-001", "example.csv")

    assert attachment.read_bytes() == b"old"
    assert list(task_directory.iterdir()) == [attachment]


def test_python_tool_rejects_statements():
    result = python_executor.invoke({"code": "x = 1"})
    assert "Unsupported Python operation" in result


def test_calculator_rejects_unbounded_exponents():
    assert "Exponent exceeds" in calculator.invoke({"expression": "2^1000"})


def test_evaluation_requires_authorized_account_and_limits_repeats(monkeypatch):
    with patch("gradio.routes.attach_oauth"):
        app = import_module("app")

    monkeypatch.setenv("SPACE_ID", "owner/example")
    monkeypatch.delenv("GAIA_EVALUATOR_USERS", raising=False)
    monkeypatch.setattr(app, "_next_evaluation_at", 0.0)
    monkeypatch.setattr(app, "monotonic", lambda: 100.0)

    with (
        patch.object(app, "evaluate_agent", return_value=([], [])) as evaluate,
        patch.object(app, "submit_answers") as submit,
    ):
        assert "log in" in app.run_evaluation("resume", None)[0]
        assert "not authorized" in app.run_evaluation("resume", SimpleNamespace(username="guest"))[0]
        assert "not authorized" in app.submit_saved(True, SimpleNamespace(username="guest"))[0]
        evaluate.assert_not_called()

        owner = SimpleNamespace(username="owner")
        assert "0/0 answered" in app.run_evaluation("resume", owner)[0]
        assert "started recently" in app.run_evaluation("resume", owner)[0]
        assert evaluate.call_args.kwargs["username"] == "owner"
        evaluate.assert_called_once()
        submit.assert_not_called()


def test_incomplete_submission_requires_confirmation_and_times_out_once(monkeypatch, tmp_path):
    from evaluation import checkpoints
    import requests

    with patch("gradio.routes.attach_oauth"):
        app = import_module("app")
    monkeypatch.setenv("SPACE_ID", "owner/example")
    monkeypatch.delenv("GAIA_EVALUATOR_USERS", raising=False)
    monkeypatch.setattr(checkpoints, "RESULTS_DIR", tmp_path)
    checkpoints.save_checkpoint(checkpoints.checkpoint_path("owner"), {
        "configuration": checkpoints.settings_id(),
        "tasks": {
            "one": {"answer": "example", "question": "one", "status": "Completed"},
            "two": {"answer": "", "question": "two", "status": "Pending"},
        },
    })
    owner = SimpleNamespace(username="owner")
    with patch.object(app, "submit_answers", side_effect=requests.Timeout) as submit:
        assert "Confirm" in app.submit_saved(False, owner)[0]
        submit.assert_not_called()
        assert "uncertain" in app.submit_saved(True, owner)[0]
        assert "may have reached" in app.submit_saved(True, owner)[0]
        submit.assert_called_once_with(username="owner", answers=[
            {"task_id": "one", "submitted_answer": "example"},
            {"task_id": "two", "submitted_answer": ""},
        ])
