"""LangGraph orchestration primitives for the deep research workflow."""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from models import TodoItem


class ResearchGraphState(TypedDict, total=False):
    """Shared state accumulated by the research graph."""

    research_topic: str
    streaming: bool
    todo_items: list[TodoItem]
    completed_tasks: Annotated[list[TodoItem], operator.add]
    report: str
    report_note_id: str | None
    report_note_path: str | None
    evidence_report: dict[str, object]


class ResearchWorkerState(TypedDict):
    """Input state sent to one dynamically-created research worker."""

    research_topic: str
    streaming: bool
    todo_items: list[TodoItem]
    task: TodoItem
    step: int


GraphNode = Callable[[dict[str, Any]], dict[str, Any]]


def assign_research_workers(
    state: ResearchGraphState,
) -> list[Send] | Literal["report"]:
    """Fan planned tasks out to independent LangGraph workers."""
    tasks = state.get("todo_items") or []
    if not tasks:
        return "report"

    return [
        Send(
            "research_task",
            {
                "research_topic": state["research_topic"],
                "streaming": state.get("streaming", False),
                "todo_items": tasks,
                "task": task,
                "step": step,
            },
        )
        for step, task in enumerate(tasks, start=1)
    ]


def build_research_graph(
    *,
    plan_node: GraphNode,
    research_node: GraphNode,
    report_node: GraphNode,
):
    """Compile the planner-worker-reporter graph with in-memory checkpoints."""
    builder = StateGraph(ResearchGraphState)
    builder.add_node("plan", plan_node)
    builder.add_node("research_task", research_node)
    builder.add_node("report", report_node)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges(
        "plan",
        assign_research_workers,
        ["research_task", "report"],
    )
    builder.add_edge("research_task", "report")
    builder.add_edge("report", END)

    return builder.compile(checkpointer=InMemorySaver())
