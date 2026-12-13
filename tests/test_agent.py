import os
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agent.graph import build_graph, initialize_state, run_agent, visualize_graph


QUESTION = "What is 10 multiplied by 20?"


def test_initialize_state():
    state = initialize_state(QUESTION, task_id="task-001")

    assert state == {
        "question": QUESTION,
        "task_id": "task-001",
        "file_path": None,
        "messages": [],
        "plan": [],
        "evidence": [],
        "draft_answer": "",
        "verification_feedback": "",
        "final_answer": "",
        "verified": False,
        "retry_count": 0,
        "step_count": 0,
    }

    fresh_state = initialize_state(QUESTION)
    for key in ("messages", "plan", "evidence"):
        assert state[key] is not fresh_state[key]


def test_graph_compilation():
    graph = build_graph()

    assert callable(graph.invoke)


def test_graph_nodes():
    nodes = build_graph().get_graph().nodes

    assert {"planner", "reasoning", "tools", "answer", "verification", "formatter"} <= nodes.keys()


def test_visualize_graph():
    mermaid = visualize_graph()

    assert isinstance(mermaid, str)
    assert "flowchart" in mermaid or "graph TD" in mermaid
    for name in ("planner", "reasoning", "verification"):
        assert name in mermaid


def test_agent_mocked():
    with (
        patch("agent.nodes.model") as mock_model,
        patch("agent.nodes.tool_model") as mock_tool_model,
    ):
        mock_model.invoke.side_effect = [
            AIMessage(content="1. Multiply 10 by 20\n2. Verify the result"),
            AIMessage(content='{"verified": true, "feedback": "Correct"}'),
        ]
        mock_tool_model.invoke.return_value = AIMessage(content="200")

        answer = run_agent(QUESTION)

    assert answer == "200"
    assert mock_model.invoke.call_count == 2
    mock_tool_model.invoke.assert_called_once()


def test_agent_with_tool():
    with (
        patch("agent.nodes.model") as mock_model,
        patch("agent.nodes.tool_model") as mock_tool_model,
    ):
        mock_model.invoke.side_effect = [
            AIMessage(content="1. Use the calculator"),
            AIMessage(content='{"verified": true, "feedback": "Correct"}'),
        ]
        mock_tool_model.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculator",
                        "args": {"expression": "10*20"},
                        "id": "call_001",
                    }
                ],
            ),
            AIMessage(content="200"),
        ]

        result = build_graph().invoke(initialize_state(QUESTION))

    assert result["final_answer"] == "200"
    assert result["step_count"] == 2
    assert result["verified"] is True
    assert any("Exact result: 200" in item for item in result["evidence"])
    assert any(
        isinstance(message, ToolMessage)
        and message.tool_call_id == "call_001"
        and "Exact result: 200" in message.content
        for message in result["messages"]
    )


def test_agent_retry():
    with (
        patch("agent.nodes.model") as mock_model,
        patch("agent.nodes.tool_model") as mock_tool_model,
    ):
        mock_model.invoke.side_effect = [
            AIMessage(content="1. Multiply 10 by 20"),
            AIMessage(content='{"verified": false, "feedback": "Recalculate"}'),
            AIMessage(content="1. Recalculate 10 times 20"),
            AIMessage(content='{"verified": true, "feedback": "Correct"}'),
        ]
        mock_tool_model.invoke.side_effect = [
            AIMessage(content="300"),
            AIMessage(content="200"),
        ]

        result = build_graph().invoke(initialize_state(QUESTION))

    assert result["final_answer"] == "200"
    assert result["retry_count"] == 1
    assert result["verified"] is True
    retry_prompt = mock_model.invoke.call_args_list[2].args[0][-1]
    assert "Recalculate" in retry_prompt.content


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Live API testing disabled",
)
def test_live_agent():
    answer = run_agent(f"{QUESTION} Return only the number.")

    assert answer == "200"
