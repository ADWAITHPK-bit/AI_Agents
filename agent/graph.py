import re
from functools import lru_cache
from time import monotonic
from urllib.parse import unquote, urlsplit

from langchain_core.messages import ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from agent.state import AgentState
from agent.tool_policy import ToolPolicy, successful, tool_policy
from utils.source_urls import public_source
from agent.model import ProvidersUnavailable
from utils.budget import (Budget, diagnostic_events, question_budget, record_event,
                          scoped, stage_context, task_context)
from utils.diagnostics import log_failure
from agent.nodes import (
    planner_node,
    reasoning_node,
    answer_node,
    verification_node,
    formatter_node
)

from agent.edges import (
    MAX_AGENT_STEPS,
    route_answer,
    route_planner,
    route_reasoning,
    route_verification
)

from tools import get_tools, webpage_reader, wikipedia_search
from utils import get_logger
from utils.file_handler import AttachmentProcessingError, AttachmentValidationError, attachment_scope

# Initialize the logger
logger = get_logger(__name__)

def _with_stage(stage, node):
    def invoke(state):
        started = monotonic()
        with scoped(stage_context, stage):
            try:
                return node(state)
            except Exception as error:
                error.gaia_stage = stage
                if not isinstance(error, ProvidersUnavailable):
                    log_failure(error, stage=stage, task_id=state["task_id"], started=started)
                raise
    return invoke


ATTACHMENT_TOOLS = {"spreadsheet_reader", "source_reader", "pdf_reader", "image_analyzer", "audio_transcriber"}
def _run_tool(request, execute):
    started = monotonic()
    call = request.tool_call
    name = call["name"]
    policy = tool_policy.get()
    key = None
    if policy is not None:
        key, reused = policy.begin(call)
        if reused is not None:
            return reused

    record_event("tool", name=name)
    response = None
    try:
        with scoped(stage_context, "tool"):
            response = execute(request)
        if isinstance(response, ToolMessage) and isinstance(response.content, str):
            success = successful(response)
            if name in ATTACHMENT_TOOLS:
                record_event("attachment_processing", success=success)
            if isinstance(response.artifact, dict):
                metadata = dict(response.artifact)
            else:
                metadata = {}

            source = public_source(call["args"].get("url"))
            if source:
                metadata["gaia_source"] = source
            content = response.content
            if len(content) > 8000:
                content = content[:8000] + "\n[Tool output truncated]"
            if success:
                status = "success"
            else:
                status = "error"
            response = response.model_copy(update={
                "content": content,
                "artifact": metadata,
                "status": status,
            })
        return response
    except Exception as error:
        error.gaia_stage = "tool_execution"
        log_failure(error, stage="tool_execution", task_id=task_context.get(), started=started)
        if name in ATTACHMENT_TOOLS:
            record_event("attachment_processing", success=False)
        raise
    finally:
        if policy is not None:
            policy.end(key, response)


@lru_cache(maxsize=1)
def build_graph():
    # Initialize the graph using our shared state schema
    workflow = StateGraph(AgentState)

    # Retrieve all registered tools
    tools = get_tools()

    # Create the built-in LangGraph tool execution node
    tool_node = ToolNode(tools, wrap_tool_call=_run_tool)

    workflow.add_node("planner", _with_stage("planner", planner_node))
    workflow.add_node("reasoning", _with_stage("reasoning", reasoning_node))
    workflow.add_node("tools", tool_node)
    workflow.add_node("answer", _with_stage("answer", answer_node))
    workflow.add_node("verification", _with_stage("verification", verification_node))
    workflow.add_node("formatter", _with_stage("formatter", formatter_node))

    workflow.add_edge(START, "planner")
    workflow.add_conditional_edges("planner", route_planner,
                                   {"formatter": "formatter", "reasoning": "reasoning"})
    workflow.add_edge("tools", "reasoning")
    workflow.add_conditional_edges("answer", route_answer,
                                   {"verification": "verification", "formatter": "formatter"})
    workflow.add_edge("formatter", END)

    workflow.add_conditional_edges(
        "reasoning",
        route_reasoning,
        {
            "tools":"tools",
            "answer":"answer"
        }

    )

    workflow.add_conditional_edges(
        "verification",
        route_verification,
        {
            "planner":"planner",
            "formatter":"formatter"
        }
    )

    graph = workflow.compile()
    return graph

def initialize_state(question, task_id="", file_path=None):

    # Create a fresh state dictionary for every question.
    state = {
        "question": question,
        "task_id": task_id,
        "file_path": file_path,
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

    return state

def run_agent_details(question, task_id="", file_path=None):
    budget = Budget.from_env("QUESTION", (18, 120000, 180))
    events = diagnostic_events.get()
    if events is None:
        events = []
    offset = len(events)
    try:
        with (
            attachment_scope(file_path) as attachment,
            scoped(task_context, task_id),
            scoped(question_budget, budget),
            scoped(diagnostic_events, events),
            scoped(tool_policy, ToolPolicy()),
        ):
            state = initialize_state(question, task_id, attachment)
            result = build_graph().invoke(state, config={"recursion_limit": 200})
    except (AttachmentValidationError, FileNotFoundError) as error:
        if not hasattr(error, "gaia_stage"):
            error.gaia_stage = "attachment_validation"
        raise
    processing = []
    for event in events[offset:]:
        if event["event"] == "attachment_processing":
            processing.append(event["success"])
    if file_path and processing and not any(processing):
        raise AttachmentProcessingError("The attachment tools could not process the supplied file.")
    return result["final_answer"], result.get("verified", False)


def run_agent(question, task_id="", file_path=None):
    answer, _ = run_agent_details(question, task_id, file_path)
    return answer


class SourceReadError(RuntimeError):
    gaia_stage = "source_retrieval"

    def __init__(self, content):
        match = re.fullmatch(r"Webpage reading failed: HTTP status ([1-5][0-9]{2})\.", content)
        if match:
            self.diagnostic_category = f"source_http_{match[1]}"
            message = f"The source returned HTTP {match[1]}."
        else:
            self.diagnostic_category = "source_unavailable"
            message = "The source returned no usable text."
        super().__init__(message)


def _read_source(source_url, focus):
    source = urlsplit(source_url)
    if source.netloc.lower() == "en.wikipedia.org" and source.path.startswith("/wiki/") and not source.query:
        tool = wikipedia_search
        args = {"article_title": unquote(source.path.removeprefix("/wiki/")).replace("_", " ")}
        if source.fragment:
            args["section"] = unquote(source.fragment).replace("_", " ")
    else:
        tool = webpage_reader
        args = {"url": source_url, "focus": focus}
    record_event("tool", name=tool.name)
    content = tool.invoke(args)
    evidence = ToolMessage(content=content, name="source_reader", tool_call_id="source")
    if not successful(evidence):
        raise SourceReadError(content)
    return f"Source: {source_url}\n{content}"


def run_source_only(question, task_id, source_urls, focus=""):
    """Use supplied public pages with the normal answer and verification nodes."""
    if isinstance(source_urls, str):
        urls = (source_urls,)
    else:
        urls = tuple(dict.fromkeys(source_urls))
    if not 1 <= len(urls) <= 3 or any(public_source(url) is None for url in urls):
        raise ValueError("Supply one to three public source URLs.")
    budget = Budget.from_env("QUESTION", (18, 120000, 180))
    with attachment_scope(None), scoped(task_context, task_id), scoped(question_budget, budget):
        state = initialize_state(question, task_id)
        per_source_limit = 12000 // len(urls) - 1
        evidence = []
        for url in urls:
            source_text = _read_source(url, focus)
            evidence.append(source_text[:per_source_limit])
        state["evidence"] = evidence
        state["step_count"] = MAX_AGENT_STEPS - 1
        state.update(_with_stage("reasoning", reasoning_node)(state))
        state.update(answer_node(state))
        if state["draft_answer"]:
            state.update(_with_stage("verification", verification_node)(state))
        return formatter_node(state)["final_answer"], state["verified"]


def visualize_graph():
    graph = build_graph()
    mermaid = graph.get_graph().draw_mermaid()
    return mermaid
