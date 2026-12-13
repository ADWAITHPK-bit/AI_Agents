"""Question-local tool limits and evidence handling."""
import json
import os
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock

from langchain_core.messages import AIMessage, ToolMessage

from utils.budget import record_event, remaining_time
from utils.source_urls import public_source


tool_policy = ContextVar("tool_policy", default=None)
ERROR_PREFIXES = (
    "Web search failed", "Webpage reading failed", "Wikipedia search failed",
    "No web search results", "No Wikipedia results", "Calculation failed",
    "Invalid mathematical expression", "Expression is too", "Unsupported Python operation",
    "Python expression is too", "Spreadsheet reading failed", "Spreadsheet file not found",
    "PDF reading failed", "PDF file not found", "Invalid file format", "Image analysis failed",
    "Image file not found", "Audio transcription failed", "Audio file not found", "Unsupported",
    "Start line", "No file path", "Access outside", "Only the attachment", "File not found",
    "File exceeds", "Image analysis temporarily unavailable", "Audio transcription temporarily unavailable",
)


def successful(message):
    return (
        isinstance(message, ToolMessage) and message.status != "error"
        and isinstance(message.content, str) and bool(message.content.strip())
        and not message.content.lstrip().startswith(ERROR_PREFIXES)
    )


@dataclass
class ToolPolicy:
    limit: int = field(default_factory=lambda: max(0, int(os.getenv("QUESTION_MAX_TOOL_CALLS", "12"))))
    repetitions: int = field(default_factory=lambda: max(1, int(os.getenv("QUESTION_MAX_IDENTICAL_TOOL_CALLS", "2"))))
    counts: Counter = field(default_factory=Counter)
    results: dict = field(default_factory=dict)
    active: set = field(default_factory=set)
    total: int = 0
    lock: Lock = field(default_factory=Lock)

    def begin(self, call):
        key = (call["name"], json.dumps(call["args"], sort_keys=True))
        with self.lock:
            self.counts[key] += 1
            repeated = self.counts[key] > 1
            record_event("tool_request", repeated=repeated)
            if remaining_time() <= 0:
                return key, self._denied(call, "Question time budget reached.")
            if self.counts[key] > self.repetitions:
                return key, self._denied(call, "Identical tool-call limit reached. Change the query or tool.")
            if key in self.results:
                return key, self.results[key].model_copy(update={"tool_call_id": call["id"], "id": None})
            if key in self.active:
                return key, self._denied(call, "This call is already in progress. Use its paired result.")
            if self.total >= self.limit:
                return key, self._denied(call, "Question tool-call budget reached. Use existing evidence.")
            self.total += 1
            self.active.add(key)
            return key, None

    def end(self, key, message):
        with self.lock:
            self.active.discard(key)
            if successful(message):
                self.results[key] = message

    @staticmethod
    def _denied(call, message):
        return ToolMessage(content=message, name=call["name"], tool_call_id=call["id"], status="error")


def collect_evidence(previous, messages):
    limit = max(0, int(os.getenv("QUESTION_MAX_EVIDENCE_CHARS", "12000")))
    records = list(previous)
    names = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                names[call["id"]] = call["name"]
    for message in messages:
        if not successful(message):
            continue
        source = None
        if isinstance(message.artifact, dict):
            source = message.artifact.get("gaia_source")
        name = message.name or names.get(message.tool_call_id, "unknown")
        title = f"Tool: {name}"
        if source:
            title += f"\nSource: {source}"
        records.append(f"{title}\n{message.content.strip()}")
    result = []
    seen = set()
    remaining = limit
    for entry in dict.fromkeys(records):
        # Deduplicate before clipping so retries keep stable evidence.
        key = " ".join(entry.split())
        if key in seen or remaining <= 0:
            continue
        seen.add(key)
        result.append(entry[:remaining])
        remaining -= len(result[-1]) + 1
    return result
