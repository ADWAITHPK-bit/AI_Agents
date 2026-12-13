import os
from dotenv import load_dotenv
from langchain_core.messages import AIMessage

# Load environment variables
load_dotenv()

# Retrieve maximum execution limits
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))


def route_planner(state):
    if state["verified"]:
        return "formatter"
    return "reasoning"


def route_answer(state):
    if state["draft_answer"]:
        return "verification"
    return "formatter"


def route_reasoning(state):
    last_message = state["messages"][-1]
    curr_step_count = state["step_count"]

    if isinstance(last_message, AIMessage):
        if last_message.tool_calls:
            if curr_step_count < MAX_AGENT_STEPS:
                return "tools"

    return "answer"

def route_verification(state):
    result_verified = state["verified"]
    result_retry_count = state["retry_count"]

    if result_verified == True:
        return  "formatter"
    elif result_retry_count < MAX_RETRIES:
        return "planner"
    
    else:
        return "formatter"
