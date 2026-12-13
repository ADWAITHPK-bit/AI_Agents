from unittest.mock import Mock, patch

import pytest
import requests
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import model
from agent.graph import initialize_state
from agent.nodes import verification_node
from evaluation import checkpoints, evaluator, gaia_api
from tools.source_reader import source_reader
from utils import file_handler
from utils.budget import scoped, stage_context


def test_submission_removes_discretionary_hyphens_and_normalizes_nonbreaking_spaces():
    saved_answer = "Crème\u202fbrû\u00adlée\u00a0à Saint-Émilion"
    item = {"question": "Sample question", "status": "Completed", "answer": saved_answer}

    answers, results = evaluator.result_views({"tasks": {"sample": item}})

    assert answers == [{"task_id": "sample", "submitted_answer": "Crème brûlée à Saint-Émilion"}]
    assert results.loc[0, "Submitted Answer"] == answers[0]["submitted_answer"]
    assert item["answer"] == saved_answer


def status_error(status, headers=None):
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers or {})
    return requests.HTTPError("secret diagnostic payload", response=response)


@pytest.fixture
def providers(monkeypatch):
    clock = [0]
    monkeypatch.setattr(model, "monotonic", lambda: clock[0])
    monkeypatch.setattr(model, "_health", {})
    google = Mock()
    groq = Mock()
    google.invoke.return_value = AIMessage(content="primary")
    groq.invoke.return_value = AIMessage(content="backup")
    candidates = [("google", "gemini", google), ("groq", "backup", groq)]
    return clock, google, groq, candidates


def test_cooldown_shared_and_recovers(providers):
    clock, google, groq, candidates = providers
    google.invoke.side_effect = status_error(429, {"Retry-After": "12"})
    messages = [HumanMessage(content="test")]
    assert model.ProviderModel(candidates).invoke(messages).content == "backup"
    assert model.ProviderModel(candidates).invoke(messages).content == "backup"
    assert google.invoke.call_count == 1
    clock[0] = 13
    google.invoke.side_effect = None
    assert model.ProviderModel(candidates).invoke(messages).content == "primary"


def test_both_provider_causes_preserved(providers):
    _, google, groq, candidates = providers
    google.invoke.side_effect = status_error(400)
    groq.invoke.side_effect = status_error(429)
    with pytest.raises(model.ProvidersUnavailable) as caught:
        model.ProviderModel(candidates).invoke([HumanMessage(content="test")])
    assert caught.value.failures == {
        "google": google.invoke.side_effect, "groq": groq.invoke.side_effect
    }
    assert not caught.value.deferred
    google.invoke.assert_called_once()
    groq.invoke.assert_called_once()


def test_gpt_oss_plain_budget_and_tool_binding(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "groq")
    monkeypatch.setenv("BACKUP_MODEL_NAME", "openai/gpt-oss-120b")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    with patch.object(model, "ChatGroq") as groq:
        model.get_model()
        assert groq.call_args.kwargs["max_tokens"] == 2048
        assert groq.call_args.kwargs["reasoning_effort"] == "low"
        tools = [Mock()]
        model.get_model(tools)
        groq.return_value.bind_tools.assert_called_once_with(tools, parallel_tool_calls=False)


def test_transient_retry_bounded(providers, monkeypatch):
    _, google, groq, candidates = providers
    monkeypatch.setattr(model, "sleep", lambda seconds: None)
    google.invoke.side_effect = status_error(503)
    model.ProviderModel(candidates).invoke([HumanMessage(content="test")])
    assert google.invoke.call_count == 2
    groq.invoke.assert_called_once()


@pytest.mark.parametrize(("hint", "second_limited", "expected", "attempts", "waits"), [
    ("8", False, "backup", 2, [8]),
    ("8", True, "primary", 2, [8]),
    ("17", False, "primary", 1, []),
])
def test_groq_short_token_limit_retry_before_fallback(
    providers, monkeypatch, hint, second_limited, expected, attempts, waits,
):
    clock, google, groq, candidates = providers
    rate_limit = status_error(429, {"Retry-After": hint})
    rate_limit.body = "Token rate limit reached (TPM)."
    groq.invoke.side_effect = [rate_limit, rate_limit if second_limited else AIMessage(content="backup")]
    delays = []

    def advance(seconds):
        delays.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(model, "sleep", advance)
    preferred = model.ProviderModel(list(reversed(candidates)))
    assert preferred.invoke([HumanMessage(content="test")]).content == expected
    assert groq.invoke.call_count == attempts
    assert google.invoke.call_count == int(expected == "primary")
    assert delays == waits


def test_groq_pacing_is_shared_across_model_instances(providers, monkeypatch):
    clock, google, groq, candidates = providers
    monkeypatch.setenv("GROQ_MIN_REQUEST_INTERVAL_SECONDS", "20")
    monkeypatch.setattr(model, "_groq_next_request", 0.0)
    delays = []

    def advance(seconds):
        delays.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(model, "sleep", advance)
    messages = [HumanMessage(content="test")]
    preferred = list(reversed(candidates))
    assert model.ProviderModel(preferred).invoke(messages).content == "backup"
    clock[0] = 4
    tool = Mock(args={}, description="A test tool")
    assert model.ProviderModel(preferred, [tool]).invoke(messages).content == "backup"
    assert delays == [16]
    google.invoke.assert_not_called()


def test_reasoning_keeps_native_history_and_restarts_on_switch(providers):
    _, google, groq, candidates = providers
    native = AIMessage(
        content=[{"type": "reasoning", "reasoning": "opaque"}],
        response_metadata={"gaia_provider": "groq", "native": "metadata"},
        tool_calls=[{"name": "calculator", "args": {"expression": "1+1"}, "id": "call_1"}],
    )
    messages = [HumanMessage(content="question"), native,
                ToolMessage(content="Exact result: 2", tool_call_id="call_1")]
    with scoped(stage_context, "reasoning"):
        model.ProviderModel(candidates).invoke(messages)
        assert groq.invoke.call_args.args[0] is messages
        groq.invoke.side_effect = status_error(429)
        assert model.ProviderModel(candidates).invoke(messages).content == "primary"
    prepared = google.invoke.call_args.args[0]
    assert [type(message) for message in prepared] == [HumanMessage, HumanMessage]
    assert "calculator" in prepared[-1].content
    assert "Exact result: 2" in prepared[-1].content
    assert "opaque" not in prepared[-1].content


def test_verifier_outage_keeps_draft():
    state = initialize_state("What is 1+1?")
    state["draft_answer"] = "2"
    with patch("agent.nodes.model") as verifier:
        verifier.invoke.side_effect = model.ProvidersUnavailable({}, True)
        verdict = verification_node(state)
    assert state["draft_answer"] == "2"
    assert verdict["verified"] is False
    assert verdict["verification_feedback"] == "Verification unavailable."


def binary_response(content, status=200, headers=None):
    return MagicResponse(status, headers or {}, content)


class MagicResponse:
    def __init__(self, status, headers, content):
        self.status_code = status
        self.headers = headers
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def raise_for_status(self):
        if self.status_code >= 400:
            raise status_error(self.status_code, self.headers)

    def iter_content(self, chunk_size):
        yield self.content


def test_source_download_retries_and_reuses_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(gaia_api, "DOWNLOAD_DIR", tmp_path)
    monkeypatch.setattr(file_handler, "DOWNLOAD_DIR", tmp_path)
    monkeypatch.setattr(gaia_api, "sleep", lambda seconds: None)
    verified = binary_response(b"print(40 + 2)\n")
    with patch.object(gaia_api.requests, "get",
                      side_effect=[binary_response(b"", 503), verified]) as get:
        name = gaia_api.download_file("task-1", "source.py")
        assert gaia_api.download_file("task-1", "source.py") == name
    assert get.call_count == 2
    with file_handler.attachment_scope(name):
        assert "1: print(40 + 2)" in source_reader.invoke({"file_path": name})


@pytest.mark.parametrize("response", [
    binary_response(b"", 404),
    binary_response(b"<html>error</html>"),
    binary_response(b"partial", headers={"Content-Length": "20"}),
])
def test_invalid_downloads_are_not_cached(monkeypatch, tmp_path, response):
    monkeypatch.setattr(gaia_api, "DOWNLOAD_DIR", tmp_path)
    with patch.object(gaia_api.requests, "get", return_value=response) as get:
        with pytest.raises((ValueError, requests.HTTPError)):
            gaia_api.download_file("task-1", "file.py")
        get.assert_called_once()
    assert not list((tmp_path / "task-1").iterdir())


def test_path_traversal_rejected_before_network():
    with patch.object(gaia_api.requests, "get") as get:
        with pytest.raises(ValueError, match="filename"):
            gaia_api.download_file("task-1", "../other.py")
        get.assert_not_called()


def test_checkpoint_resume_and_retry(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PROVIDER", "google")
    monkeypatch.setattr(checkpoints, "RESULTS_DIR", tmp_path)
    questions = [
        {"task_id": "first", "question": "one"},
        {"task_id": "second", "question": "two"},
        {"task_id": "third", "question": "three"},
    ]
    monkeypatch.setattr(evaluator, "get_questions", lambda: questions)
    agent = Mock(side_effect=[("one", True), KeyboardInterrupt])
    with pytest.raises(KeyboardInterrupt):
        evaluator.evaluate_agent(agent, username="owner")
    agent.side_effect = [("", False), ("three", False)]
    answers, _ = evaluator.evaluate_agent(agent, username="owner")
    assert [item["submitted_answer"] for item in answers] == ["one", "", "three"]
    agent.side_effect = [("two", True)]
    answers, results = evaluator.evaluate_agent(agent, username="owner", mode="retry_failed")
    assert [item["submitted_answer"] for item in answers] == ["one", "two", "three"]
    assert results["Verified"].tolist() == [True, True, False]
    questions[0]["question"] = "changed"
    agent.side_effect = [("changed", True)]
    answers, _ = evaluator.evaluate_agent(agent, username="owner")
    assert answers[0]["submitted_answer"] == "changed"
    monkeypatch.setenv("MODEL_PROVIDER", "groq")
    agent.reset_mock()
    answers, _ = evaluator.evaluate_agent(agent, username="owner")
    assert [item["submitted_answer"] for item in answers] == ["changed", "two", "three"]
    agent.assert_not_called()


def test_exhausted_providers_preserve_pending_questions(monkeypatch, tmp_path):
    monkeypatch.setattr(checkpoints, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(evaluator, "get_questions", lambda: [
        {"task_id": "first", "question": "one"}, {"task_id": "second", "question": "two"}
    ])
    agent = Mock(side_effect=model.ProvidersUnavailable({}, True))
    _, results = evaluator.evaluate_agent(agent, username="owner")
    assert results["Status"].tolist() == ["Failed", "Pending"]
    agent.assert_called_once()



def test_second_turn_after_switch_preserves_new_provider_tool_pair(providers):
    _, google, _, _ = providers
    previous = AIMessage(content="earlier work", response_metadata={"gaia_provider": "groq"})
    native = AIMessage(
        content=[{"type": "reasoning", "reasoning": "native signature"}],
        response_metadata={"gaia_provider": "google"},
        tool_calls=[{"name": "calculator", "args": {"expression": "1+1"}, "id": "new_call"}],
    )
    result = ToolMessage(content="Exact result: 2", tool_call_id="new_call")
    messages = [HumanMessage(content="question"), previous, native, result]
    model.ProviderModel([("google", "gemini", google)]).invoke(messages)
    outgoing = google.invoke.call_args.args[0]
    assert "earlier work" in outgoing[1].content
    assert outgoing[-2] is native
    assert outgoing[-1] is result


def test_image_and_audio_dispatch(monkeypatch, tmp_path):
    import base64
    import wave

    from tools.audio_transcriber import audio_transcriber
    from tools.image_analyzer import image_analyzer

    monkeypatch.setattr(file_handler, "DOWNLOAD_DIR", tmp_path)
    image = tmp_path / "pixel.png"
    image.write_bytes(base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aCfoAAAAASUVORK5CYII="
    ))
    audio = tmp_path / "recording.wav"
    with wave.open(str(audio), "wb") as recording:
        recording.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        recording.writeframes(bytes(160))

    with patch("tools.image_analyzer.ChatGoogleGenerativeAI") as gemini:
        gemini.return_value.invoke.return_value = AIMessage(content="image result")
        with file_handler.attachment_scope(str(image)):
            assert image_analyzer.invoke({"file_path": str(image), "question": "Describe it."}) == "image result"
        sent = gemini.return_value.invoke.call_args.args[0][0].content
        assert sent[1]["image_url"]["url"].startswith("data:image/png;base64,")

    with patch("tools.audio_transcriber.Groq") as groq:
        transcription = groq.return_value.audio.transcriptions.create
        transcription.side_effect = lambda *, file, **kwargs: Mock(
            text="transcript" if file.read(4) == b"RIFF" else "invalid audio"
        )
        with file_handler.attachment_scope(str(audio)):
            assert audio_transcriber.invoke({"file_path": str(audio)}) == "transcript"
