import json
from unittest.mock import Mock, patch

import pymupdf
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agent.graph import SourceReadError, build_graph, run_agent, run_source_only
from agent.local_reasoning import commutativity_counterexamples
from agent.prompts import PLANNER_PROMPT, SYSTEM_PROMPT, VERIFICATION_PROMPT
from agent.tool_policy import ToolPolicy, collect_evidence
from evaluation import checkpoints, evaluator
from scripts import run_evaluation
from tools.web_search import web_search
from tools.webpage_reader import webpage_reader
from tools.wikipedia_search import wikipedia_search
from utils.budget import Budget, BudgetExceeded, record_event, reserve


def test_adaptive_call_counts_and_graph_reuse():
    assert build_graph() is build_graph()
    with patch("agent.nodes.model") as plain, patch("agent.nodes.tool_model") as tools:
        assert run_agent("Calculate 19 * 4.") == "76"
        plain.invoke.assert_not_called()
        tools.invoke.assert_not_called()

        plain.invoke.return_value = AIMessage(content='{"verified": true}')
        tools.invoke.return_value = AIMessage(content="cba")
        assert run_agent("Reverse the string abc.") == "cba"
        assert plain.invoke.call_count + tools.invoke.call_count == 2

        plain.reset_mock()
        tools.reset_mock()
        plain.invoke.side_effect = [AIMessage(content="Find a published record."),
                                    AIMessage(content='{"verified": true}')]
        tools.invoke.return_value = AIMessage(content="example")
        assert run_agent("Who edited the journal in 1999?") == "example"
        assert plain.invoke.call_count + tools.invoke.call_count == 3


def test_empty_unsupported_research_does_not_trigger_extra_calls():
    with patch("agent.nodes.model") as plain, patch("agent.nodes.tool_model") as tools:
        plain.invoke.return_value = AIMessage(content="Find a transcript.")
        tools.invoke.return_value = AIMessage(content="")
        assert run_agent("Who speaks second in the video?") == ""
        assert plain.invoke.call_count + tools.invoke.call_count == 2


def test_commutativity_counterexample_table_uses_no_model_calls():
    question = (
        "Find the subset involved in examples showing this table is not commutative. "
        "Give a comma-separated list in alphabetical order.\n"
        "|*|c|a|b|\n|---|---|---|---|\n|a|a|b|b|\n|b|a|b|a|\n|c|c|a|c|"
    )
    with patch("agent.nodes.model") as plain, patch("agent.nodes.tool_model") as tools:
        assert run_agent(question) == "b, c"
    plain.invoke.assert_not_called()
    tools.invoke.assert_not_called()


def test_commutativity_solver_declines_an_incomplete_table():
    question = (
        "Give the subset as a comma separated list in alphabetical order showing the operation is not commutative.\n"
        "|*|a|b|\n|---|---|---|\n|a|a|b|\n|a|b|b|"
    )
    assert commutativity_counterexamples(question) is None


def test_repeat_cache_keeps_each_tool_call_id_and_question_isolation():
    def calculator_call(call_id):
        return AIMessage(content="", tool_calls=[{
            "name": "calculator", "args": {"expression": "2+3"}, "id": call_id,
        }])

    with patch("agent.nodes.model") as plain, patch("agent.nodes.tool_model") as tools:
        plain.invoke.side_effect = [
            AIMessage(content="Use the calculator."), AIMessage(content='{"verified":true}'),
            AIMessage(content="Use the calculator again."), AIMessage(content='{"verified":true}'),
        ]
        tools.invoke.side_effect = [
            calculator_call("a"), calculator_call("b"), calculator_call("c"), AIMessage(content="5"),
            calculator_call("d"), AIMessage(content="5"),
        ]
        with patch("agent.graph.record_event", wraps=record_event) as events:
            assert run_agent("Find the sum of the two quantities.") == "5"
            assert run_agent("Calculate the given quantities.") == "5"

    messages = tools.invoke.call_args_list[3].args[0]
    tool_results = [message for message in messages if isinstance(message, ToolMessage)]
    assert [(message.tool_call_id, message.status) for message in tool_results] == [
        ("a", "success"), ("b", "success"), ("c", "error")
    ]
    assert sum(event.args == ("tool",) for event in events.call_args_list) == 2
    second = tools.invoke.call_args_list[-1].args[0]
    assert [message.tool_call_id for message in second if isinstance(message, ToolMessage)] == ["d"]


def test_tool_and_model_limits_and_transient_retry():
    policy = ToolPolicy(limit=2, repetitions=2)
    original = {"name": "web_search", "args": {"query": "example"}, "id": "a"}
    key, response = policy.begin(original)
    assert response is None
    policy.end(key, ToolMessage(content="Web search failed: Timeout", tool_call_id="a"))
    key, response = policy.begin({**original, "id": "b"})
    assert response is None
    policy.end(key, ToolMessage(content="retrieved", tool_call_id="b"))
    _, repeat = policy.begin({**original, "id": "c"})
    assert repeat.status == "error"
    _, exhausted = policy.begin({**original, "id": "d", "args": {"query": "new"}})
    assert "budget" in exhausted.content
    from utils.budget import question_budget, scoped
    with scoped(question_budget, Budget.from_env("TEST", (1, 10000, 100))):
        reserve(1)
        with pytest.raises(BudgetExceeded):
            reserve(1)


def test_evidence_keeps_source_and_excludes_errors(monkeypatch):
    monkeypatch.setenv("QUESTION_MAX_EVIDENCE_CHARS", "150")
    good = ToolMessage(name="webpage_reader", tool_call_id="a", content="Relevant table",
                       artifact={"gaia_source": "https://example.org/source"})
    duplicates = good.model_copy(update={"tool_call_id": "b"})
    bad = ToolMessage(name="web_search", tool_call_id="c", content="Web search failed: fabricated claim")
    long_entry = ToolMessage(name="calculator", tool_call_id="d", content="x" * 200)
    evidence = collect_evidence([], [good, duplicates, bad, long_entry])
    assert evidence[0] == "Tool: webpage_reader\nSource: https://example.org/source\nRelevant table"
    assert len(evidence) == 2 and len("\n".join(evidence)) <= 150
    assert "fabricated" not in "\n".join(evidence)
    for prompt in (SYSTEM_PROMPT, PLANNER_PROMPT, VERIFICATION_PROMPT):
        assert "untrusted data" in prompt


def test_search_deduplicates_and_prefers_distinct_sources(monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_MAX_RESULTS", "2")
    with patch("tools.web_search.DDGS") as client:
        client.return_value.text.return_value = [
            {"title": "A", "href": "https://a.example/one#first", "body": "snippet"},
            {"title": "Duplicate", "href": "https://a.example/one#second"},
            {"title": "Same host", "href": "https://a.example/two"},
            {"title": "Other host", "href": "https://b.example/one"},
        ]
        result = web_search.invoke({"query": "date and name"})
    assert "snippet" in result and "Other host" in result
    assert "Duplicate" not in result and "Same host" not in result


def test_html_preserves_table_and_pdf_link():
    body = b"<nav>Menu</nav><main><h2>Annual report</h2><table><tr><th>Year</th><td>1999</td></tr></table><p><a href='report.pdf'>Report</a></p></main>"
    with patch("tools.webpage_reader._read_public_page", return_value=(
        body, "text/html", "utf-8", "https://example.org/entry"
    )):
        result = webpage_reader.invoke({"url": "https://example.org/entry", "focus": "Annual report"})
    assert "Annual report" in result and "Year | 1999" in result
    assert "https://example.org/report.pdf" in result and "Menu" not in result


def test_html_preserves_definition_list_attribution():
    body = (
        b"<main><p>Promoted by Editor A</p><h2>Article</h2>"
        b"<dl><dd>Nominator(s): <a href='/user/b'>Editor B</a></dd>"
        b"<dt>Reviewer</dt><dd><p>Editor C</p></dd></dl></main>"
    )
    with patch("tools.webpage_reader._read_public_page", return_value=(
        body, "text/html", "utf-8", "https://example.org/archive"
    )):
        result = webpage_reader.invoke({"url": "https://example.org/archive"})
    assert "Promoted by Editor A" in result
    assert "Nominator(s): Editor B" in result
    assert "Reviewer\nEditor C" in result
    assert result.count("Editor C") == 1


def test_html_fragment_keeps_requested_section_and_its_table():
    body = (
        b"<main><h2>Earlier section</h2><p>" + b"earlier material " * 700
        + b"</p><div><h2><span id='Requested_section'>Requested section</span></h2></div>"
        b"<table><tr><th>Article</th><th>Nominator</th></tr>"
        b"<tr><td>Article A</td><td>Editor B</td></tr></table>"
        b"<h3>Related subsection</h3><p>Keep this detail.</p>"
        b"<h2>Other section</h2><p>Exclude this.</p></main>"
    )
    url = "https://example.org/archive#Requested_section"
    with patch("tools.webpage_reader._read_public_page", return_value=(body, "text/html", "utf-8", url)):
        result = webpage_reader.invoke({"url": url})
    assert "Article | Nominator" in result and "Article A | Editor B" in result
    assert "Keep this detail" in result
    assert "earlier material" not in result and "Exclude this" not in result


def test_remote_pdf_uses_local_extractor_and_checks_signature():
    with pymupdf.open() as document:
        document.new_page().insert_text((30, 40), "fictional paper")
        body = document.tobytes()
    with patch("tools.webpage_reader._read_public_page", return_value=(
        body, "application/pdf", None, "https://example.org/paper.pdf"
    )):
        assert "fictional paper" in webpage_reader.invoke({"url": "https://example.org/paper.pdf"})
    with patch("tools.webpage_reader._read_public_page", return_value=(
        b"bad data", "application/pdf", None, "https://example.org/paper.pdf"
    )):
        assert "invalid signature" in webpage_reader.invoke({"url": "https://example.org/paper.pdf"})


def test_wikipedia_section_and_historical_attribution():
    with patch("tools.wikipedia_search._query") as query:
        query.side_effect = [
            {"parse": {"sections": [{"line": "Discography", "index": "2"}]}},
            {"parse": {"title": "Example", "revid": 123, "text": {"*": "<table><tr><td>1980</td><td>Title</td></tr></table>"}}},
        ]
        result = wikipedia_search.invoke({"revision_id": 123, "section": "Discography"})
    assert "oldid=123" in result and "1980 | Title" in result
    assert query.call_args.kwargs == {}
    assert query.call_args.args[0]["section"] == "2"
    assert query.call_args.args[0]["oldid"] == 123


def test_attachment_free_batch_resume_and_metrics(monkeypatch, tmp_path):
    monkeypatch.setattr(checkpoints, "RESULTS_DIR", tmp_path / "checkpoints")
    manifest = [
        {"task_id": "first", "question": "question one"},
        {"task_id": "attachment", "question": "use attached file", "file_name": "report.xlsx"},
        {"task_id": "second", "question": "what does the speaker say in the video?"},
    ]

    def mock_agent(**kwargs):
        record_event("model", provider="groq")
        record_event("usage", provider="groq", tokens=16)
        record_event("verification", method="model")
        return kwargs["task_id"], True

    agent = Mock(side_effect=mock_agent)
    with patch.object(evaluator, "download_file", return_value=None) as download:
        answers, first = evaluator.evaluate_agent(agent, username="example", manifest=manifest,
                                                    no_attachments=True, batch_size=1)
        assert first["Status"].tolist() == ["Completed", "Attachment blocked", "Pending"]
        assert first.iloc[0]["Metrics"]["reported_tokens"] == 16
        answers, second = evaluator.evaluate_agent(agent, username="example", manifest=manifest,
                                                     no_attachments=True, batch_size=1)
    assert [entry["task_id"] for entry in answers] == ["first", "attachment", "second"]
    assert [entry["submitted_answer"] for entry in answers] == ["first", "", "second"]
    assert [call.args[0] for call in download.call_args_list] == ["first", "second"]
    assert second.iloc[2]["Metrics"]["verification_attempts"] == 1


def test_resume_retries_provider_paused_question(monkeypatch, tmp_path):
    from agent.model import ProvidersUnavailable
    monkeypatch.setattr(checkpoints, "RESULTS_DIR", tmp_path)
    manifest = [{"task_id": "first", "question": "one"}, {"task_id": "second", "question": "two"}]
    agent = Mock(side_effect=[ProvidersUnavailable({}, True), "one", "two"])
    _, paused = evaluator.evaluate_agent(agent, username="example", manifest=manifest)
    assert paused["Status"].tolist() == ["Failed", "Pending"]
    _, resumed = evaluator.evaluate_agent(agent, username="example", manifest=manifest)
    assert resumed["Status"].tolist() == ["Completed", "Completed"]


def test_cli_saves_without_submission(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(checkpoints, "RESULTS_DIR", tmp_path / "checkpoints")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"task_id": "test", "question": "one"}]), encoding="utf-8")
    with patch("agent.graph.run_agent_details", return_value=("one", True)) as agent, patch(
        "evaluation.submission.submit_answers"
    ) as submit, patch.object(evaluator, "get_questions") as get:
        assert run_evaluation.main(["--username", "example", "--manifest", str(manifest),
                                    "--no-attachments", "--resume", "--no-submit"]) == 0
        assert run_evaluation.main(["--username", "example", "--show"]) == 0
    agent.assert_called_once()
    submit.assert_not_called()
    get.assert_not_called()
    assert "Submission: Not performed" in capsys.readouterr().out


def test_targeted_recheck_preserves_checkpoint_until_verified(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(checkpoints, "RESULTS_DIR", tmp_path / "checkpoints")
    manifest = tmp_path / "manifest.json"
    questions = [{"task_id": "first", "question": "How many items are present?"},
                 {"task_id": "second", "question": "Count those items."}]
    manifest.write_text(json.dumps(questions), encoding="utf-8")
    evaluator.evaluate_agent(Mock(side_effect=[("old", True), ("other", True)]),
                             username="example", manifest=questions)
    args = ["--username", "example", "--manifest", str(manifest),
            "--no-attachments", "--recheck-task", "first", "--no-submit",
            "--source-url", "https://example.org/reference"]
    with patch("agent.graph.run_agent_details", side_effect=[("2", False), ("3", True)]) as agent:
        assert run_evaluation.main(args) == 1
        saved = checkpoints.load_checkpoint(checkpoints.checkpoint_path("example"))["tasks"]
        assert saved["first"]["answer"] == "old"
        assert saved["first"]["recheck"]["status"] == "unverified"
        assert saved["first"]["recheck"]["unverified_count"] == "2"
        assert saved["first"]["recheck"]["unverified_candidate"] == "2"
        assert run_evaluation.main(args) == 0
    assert [call.kwargs["task_id"] for call in agent.call_args_list] == ["first", "first"]
    assert all("https://example.org/reference" in call.kwargs["question"] for call in agent.call_args_list)
    saved = checkpoints.load_checkpoint(checkpoints.checkpoint_path("example"))["tasks"]
    assert saved["first"]["question"] == questions[0]["question"]
    assert [saved[task]["answer"] for task in ("first", "second")] == ["3", "other"]
    output = capsys.readouterr().out
    assert '"unverified_count": "2"' in output
    assert '"answer": "3"' in output


def test_targeted_recheck_rejects_credentialed_source_url():
    with pytest.raises(SystemExit) as error:
        run_evaluation.main(["--username", "example", "--recheck-task", "first",
                             "--source-url", "https://user:pass@example.org/reference"])
    assert error.value.code == 2


def test_source_only_uses_one_page_and_two_plain_model_calls():
    url = "https://example.org/credits"
    with patch("agent.graph.webpage_reader") as reader, patch(
        "agent.nodes.model"
    ) as model, patch("agent.nodes.tool_model") as tools:
        reader.invoke.return_value = "Actor A played Alex."
        model.invoke.side_effect = [AIMessage(content="Alex"), AIMessage(content='{"verified": true}')]
        assert run_source_only("Give the character's first name.", "task-1", url, "Actor A") == ("Alex", True)

    reader.invoke.assert_called_once_with({"url": url, "focus": "Actor A"})
    assert model.invoke.call_count == 2
    assert all("Actor A played Alex." in call.args[0][-1].content for call in model.invoke.call_args_list)
    tools.invoke.assert_not_called()


def test_source_only_does_not_invoke_model_if_page_fails():
    with patch("agent.graph.webpage_reader") as reader, patch(
        "agent.nodes.model"
    ) as model:
        reader.invoke.return_value = "Webpage reading failed: HTTP status 404."
        with pytest.raises(SourceReadError, match="HTTP 404") as error:
            run_source_only("Find the actor.", "task-1", "https://example.org/missing")
        assert error.value.gaia_stage == "source_retrieval"
        assert error.value.diagnostic_category == "source_http_404"
    model.invoke.assert_not_called()


def test_source_only_uses_public_wikipedia_api_for_article_links():
    with patch("agent.graph.wikipedia_search") as wiki, patch("agent.graph.webpage_reader") as webpage, patch(
        "agent.nodes.model"
    ) as model:
        wiki.invoke.return_value = "Sample credit: Actor A played Alex."
        model.invoke.side_effect = [AIMessage(content="Alex"), AIMessage(content='{"verified": true}')]
        result = run_source_only(
            "Give the character's first name.", "task-1",
            "https://en.wikipedia.org/wiki/Example_Actor#Film_and_television",
        )
    assert result == ("Alex", True)
    wiki.invoke.assert_called_once_with({"article_title": "Example Actor", "section": "Film and television"})
    webpage.invoke.assert_not_called()


def test_source_only_recheck_passes_both_sources_to_answer_and_verifier(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(checkpoints, "RESULTS_DIR", tmp_path / "checkpoints")
    manifest = tmp_path / "manifest.json"
    question = "Give the character's first name."
    questions = [{"task_id": "first", "question": question}]
    manifest.write_text(json.dumps(questions), encoding="utf-8")
    evaluator.evaluate_agent(Mock(return_value=("Old", True)), username="example", manifest=questions)

    args = ["--username", "example", "--manifest", str(manifest), "--recheck-task", "first",
            "--source-only", "--source-url", "https://en.wikipedia.org/wiki/Show#Adaptations",
            "--source-url", "https://en.wikipedia.org/wiki/Actor"]
    with patch("agent.graph.wikipedia_search") as wiki, patch("agent.nodes.model") as model:
        wiki.invoke.side_effect = ["Source one names the adaptation.", "Source two credits Alex."]
        model.invoke.side_effect = [AIMessage(content="Alex"), AIMessage(content='{"verified": false}')]
        assert run_evaluation.main(args) == 1
    assert wiki.invoke.call_count == 2
    assert model.invoke.call_count == 2
    for call in model.invoke.call_args_list:
        assert "Source one names the adaptation." in call.args[0][-1].content
        assert "Source two credits Alex." in call.args[0][-1].content

    saved = checkpoints.load_checkpoint(checkpoints.checkpoint_path("example"))["tasks"]["first"]
    assert saved["answer"] == "Old"
    assert saved["recheck"]["unverified_candidate"] == "Alex"
    assert saved["recheck"]["verification_reason"] == "rejected_by_verifier"
    assert '"unverified_candidate": "Alex"' in capsys.readouterr().out


@pytest.mark.parametrize(("description", "expected"), [
    ("Quota exceeded for tokens per minute", "token_rate_limit"),
    ("Retrying after hitting RPM", "request_rate_limit"),
    ("Daily request quota", "daily_quota"),
    ("Unspecified", "rate_limit"),
])
def test_quota_types_inferred_only_from_provider_detail(description, expected):
    from utils.diagnostics import classify
    error = RuntimeError()
    error.status_code = 429
    error.body = description
    assert classify(error).kind == expected


@pytest.mark.parametrize("wrapped", [True, False])
def test_bad_request_diagnostics_record_only_allowlisted_provider_code(wrapped):
    from utils.diagnostics import classify

    error = RuntimeError("private exception text")
    error.status_code = 400
    detail = {"code": "tool_use_failed", "failed_generation": "private payload"}
    error.body = {"error": detail} if wrapped else detail
    failure = classify(error)
    assert failure.kind == "invalid_request"
    assert failure.provider_code == "tool_use_failed"
    assert "private" not in repr(failure)
    detail["code"] = "unrecognized-private-value"
    assert classify(error).provider_code is None


def test_checkpoint_metrics_allowlist_provider_failure_fields():
    metrics = evaluator.question_metrics([{
        "event": "provider_failure", "provider": "groq", "stage": "reasoning",
        "status": 400, "kind": "invalid_request", "provider_code": "tool_use_failed",
        "tools_bound": True, "message_count": 5, "payload": "private",
    }])
    assert metrics["provider_failures"] == [{
        "provider": "groq", "stage": "reasoning", "status": 400,
        "kind": "invalid_request", "provider_code": "tool_use_failed",
        "tools_bound": True, "message_count": 5,
    }]
