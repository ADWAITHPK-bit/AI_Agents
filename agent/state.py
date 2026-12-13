from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):

    # GAIA input
    question: str
    task_id: str
    file_path: str | None

    # Conversation memory
    messages: Annotated[list[BaseMessage], add_messages]

    # Planning
    plan: list[str]

    # Information gathered
    evidence: list[str]

    # Answer generation
    draft_answer: str

    # Verification
    verified: bool
    verification_feedback: str

    # Execution control
    retry_count: int
    step_count: int

    # Output
    final_answer: str