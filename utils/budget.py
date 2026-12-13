"""Shared limits for provider attempts within a question and evaluation."""
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    requests: int
    tokens: int
    deadline: float
    lock: Lock = field(default_factory=Lock)

    @classmethod
    def from_env(cls, scope, defaults):
        requests, tokens, seconds = (
            int(os.getenv(f"{scope}_MAX_{name}", default))
            for name, default in zip(("REQUESTS", "TOKENS", "SECONDS"), defaults)
        )
        return cls(requests, tokens, monotonic() + seconds)


run_budget = ContextVar("run_budget", default=None)
question_budget = ContextVar("question_budget", default=None)
task_context = ContextVar("task_context", default="")
stage_context = ContextVar("stage_context", default="agent")
diagnostic_events = ContextVar("diagnostic_events", default=None)


def record_event(event, **fields):
    events = diagnostic_events.get()
    if events is not None:
        events.append({"event": event, **fields})



@contextmanager
def scoped(variable, value):
    token = variable.set(value)
    try:
        yield value
    finally:
        variable.reset(token)


def remaining_time():
    deadlines = [b.deadline for b in (run_budget.get(), question_budget.get()) if b]
    if deadlines:
        return min(deadlines) - monotonic()
    return float("inf")


def reserve(estimated_tokens):
    budgets = [b for b in (run_budget.get(), question_budget.get()) if b]
    for budget in budgets:
        budget.lock.acquire()
    try:
        if any(b.requests < 1 or b.tokens < estimated_tokens or b.deadline <= monotonic()
               for b in budgets):
            raise BudgetExceeded("Provider budget exhausted.")
        for budget in budgets:
            budget.requests -= 1
            budget.tokens -= estimated_tokens
        return budgets
    finally:
        for budget in reversed(budgets):
            budget.lock.release()


def reconcile(budgets, estimated, actual):
    if type(actual) is int and actual >= 0:
        for budget in budgets:
            with budget.lock:
                budget.tokens += estimated - actual
