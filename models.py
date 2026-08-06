"""State models used by the deep research workflow."""

import operator
from dataclasses import dataclass, field

from typing_extensions import Annotated


@dataclass(kw_only=True)
class TodoItem:
    """Represent one research task."""

    id: int
    title: str
    intent: str
    query: str
    status: str = field(default="pending")
    summary: str | None = field(default=None)
    sources_summary: str | None = field(default=None)
    notices: list[str] = field(default_factory=list)
    note_id: str | None = field(default=None)
    note_path: str | None = field(default=None)
    stream_token: str | None = field(default=None)
    sources: list[dict[str, str]] = field(default_factory=list)
    metrics: dict[str, int | float] = field(default_factory=dict)
    evidence_assessments: list[dict[str, object]] = field(default_factory=list)


@dataclass(kw_only=True)
class SummaryState:
    """Store mutable state used by the existing research services."""

    research_topic: str | None = field(default=None)  # Report topic
    search_query: str | None = field(default=None)  # Deprecated placeholder
    web_research_results: Annotated[list, operator.add] = field(default_factory=list)
    sources_gathered: Annotated[list, operator.add] = field(default_factory=list)
    research_loop_count: int = field(default=0)  # Research loop count
    running_summary: str | None = field(default=None)  # Legacy summary field
    todo_items: Annotated[list, operator.add] = field(default_factory=list)
    structured_report: str | None = field(default=None)
    report_note_id: str | None = field(default=None)
    report_note_path: str | None = field(default=None)


@dataclass(kw_only=True)
class SummaryStateInput:
    """Represent the public input accepted by a research run."""

    research_topic: str | None = field(default=None)  # Report topic


@dataclass(kw_only=True)
class SummaryStateOutput:
    """Represent the public output returned by a research run."""

    running_summary: str | None = field(default=None)  # Backward-compatible文本
    report_markdown: str | None = field(default=None)
    todo_items: list[TodoItem] = field(default_factory=list)
    evidence_report: dict[str, object] = field(default_factory=dict)
