from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent.edges import MAX_AGENT_STEPS, MAX_RETRIES, route_reasoning, route_verification
from agent.graph import initialize_state
from agent.nodes import (
    answer_node,
    formatter_node,
    planner_node,
    reasoning_node,
    verification_node,
)


@pytest.fixture
def state():
    return initialize_state("What is 10 multiplied by 20?")


@pytest.fixture
def calculator_request():
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "calculator",
                "args": {"expression": "10*20"},
                "id": "call_001",
            }
        ],
    )


def test_state_has_question(state):
    assert state["question"] == "What is 10 multiplied by 20?"


def test_planner_node(state):
    with patch("agent.nodes.model") as mock_model:
        mock_model.invoke.return_value = AIMessage(
            content="1. Use calculator\n2. Verify answer"
        )
        result = planner_node(state)

    mock_model.invoke.assert_called_once()
    assert result["plan"] == ["1. Use calculator", "2. Verify answer"]
    assert isinstance(result["messages"][0], HumanMessage)
    assert result["step_count"] == 0


def test_verification_retry_reuses_evidence_without_a_planning_call(state):
    state["verification_feedback"] = "Check the calculation."
    state["evidence"] = ["Tool: calculator\nExact result: 200"]
    state["messages"] = [HumanMessage(content=state["question"])]
    with patch("agent.nodes.model") as mock_model:
        result = planner_node(state)

    mock_model.invoke.assert_not_called()
    assert "Check the calculation." in result["messages"][-1].content
    assert "Exact result: 200" in result["messages"][-1].content


def test_reasoning_node(state):
    state["messages"] = [HumanMessage(content=state["question"])]

    with patch("agent.nodes.tool_model") as mock_tool_model:
        mock_tool_model.invoke.return_value = AIMessage(content="200")
        result = reasoning_node(state)

    mock_tool_model.invoke.assert_called_once()
    assert result["step_count"] == 1
    message = result["messages"][0]
    assert isinstance(message, AIMessage)
    assert message.content == "200"


def test_reasoning_step_limit(state, calculator_request):
    state["step_count"] = MAX_AGENT_STEPS - 1
    state["messages"] = [
        HumanMessage(content=state["question"]),
        calculator_request,
        ToolMessage(content="Exact result: 200", tool_call_id="call_001"),
        ToolMessage(content="private failed output", tool_call_id="failed", status="error"),
    ]

    with (
        patch("agent.nodes.model") as mock_model,
        patch("agent.nodes.tool_model") as mock_tool_model,
    ):
        mock_model.invoke.return_value = AIMessage(content="200")
        mock_tool_model.invoke.return_value = AIMessage(content="200")
        result = reasoning_node(state)

    mock_model.invoke.assert_called_once()
    mock_tool_model.invoke.assert_not_called()
    outgoing = mock_model.invoke.call_args.args[0]
    assert [type(message) for message in outgoing] == [SystemMessage, HumanMessage]
    assert state["question"] in outgoing[1].content
    assert "Exact result: 200" in outgoing[1].content
    assert "private failed output" not in outgoing[1].content
    assert result["step_count"] == MAX_AGENT_STEPS
    message = result["messages"][0]
    assert isinstance(message, AIMessage)
    assert message.content == "200"
    assert message.tool_calls == []


def test_answer_node(state, calculator_request):
    state["messages"] = [
        HumanMessage(content="What is 10*20?"),
        calculator_request,
        ToolMessage(content="Exact result: 200", tool_call_id="call_001"),
        AIMessage(content="200"),
    ]

    result = answer_node(state)

    assert result["draft_answer"] == "200"
    assert "Tool: calculator\nExact result: 200" in result["evidence"]


def test_verification_success(state):
    state["draft_answer"] = "200"
    state["evidence"] = ["Exact result: 200"]

    with patch("agent.nodes.model") as mock_model:
        mock_model.invoke.return_value = AIMessage(
            content='{"verified": true, "feedback": "Correct"}'
        )
        result = verification_node(state)

    assert result["verified"] is True
    assert result["retry_count"] == 0
    assert result["verification_feedback"] == "Correct"


def test_verification_failure(state):
    state["draft_answer"] = "300"

    with patch("agent.nodes.model") as mock_model:
        mock_model.invoke.return_value = AIMessage(
            content='{"verified": false, "feedback": "Wrong answer"}'
        )
        result = verification_node(state)

    assert result["verified"] is False
    assert result["retry_count"] == 1
    assert result["verification_feedback"] == "Wrong answer"


def test_invalid_verification(state):
    with patch("agent.nodes.model") as mock_model:
        mock_model.invoke.return_value = AIMessage(content="This is not JSON")
        result = verification_node(state)

    assert result["verified"] is False
    assert result["retry_count"] == 1
    assert result["verification_feedback"]


def test_formatter_node(state):
    state["draft_answer"] = "FINAL ANSWER: **200**"

    assert formatter_node(state)["final_answer"] == "200"


def test_plain_count_prose_is_rejected_without_spending_a_verification_call(state):
    state["question"] = "How many books appeared between 2000 and 2009? You can use the archive."
    state["draft_answer"] = "The author released **two books** between 2000 and 2009."
    with patch("agent.nodes.model") as model:
        verdict = verification_node(state)
    model.invoke.assert_not_called()
    assert not verdict["verified"]
    assert verdict["retry_count"] == 1
    assert formatter_node(state)["final_answer"] == ""
    state["draft_answer"] = "**2**"
    assert formatter_node(state)["final_answer"] == "2"


def test_count_with_explanation_uses_the_requested_format(state):
    state["question"] = "How many people attended and how did you count them?"
    state["draft_answer"] = "Two people, counted from the roll call."
    assert formatter_node(state)["final_answer"] == state["draft_answer"]


def test_route_reasoning_tools(state, calculator_request):
    state["messages"] = [calculator_request]
    state["step_count"] = MAX_AGENT_STEPS - 1

    assert route_reasoning(state) == "tools"


def test_route_reasoning_answer(state):
    state["messages"] = [AIMessage(content="200")]

    assert route_reasoning(state) == "answer"


def test_route_reasoning_limit(state, calculator_request):
    state["messages"] = [calculator_request]
    state["step_count"] = MAX_AGENT_STEPS

    assert route_reasoning(state) == "answer"


def test_route_verification_success(state):
    state["verified"] = True

    assert route_verification(state) == "formatter"


def test_route_verification_retry(state):
    state["retry_count"] = MAX_RETRIES - 1

    assert route_verification(state) == "planner"


def test_route_verification_limit(state):
    state["retry_count"] = MAX_RETRIES

    assert route_verification(state) == "formatter"
