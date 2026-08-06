"""Run-level tracing for the server-sent event protocol."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from time import perf_counter
from typing import Any
from uuid import uuid4

URL_PATTERN = re.compile(r"https?://[^\s)>\]}]+")


def instrument_event_stream(
    events: Iterable[dict[str, Any]],
    *,
    mode: str,
    run_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Attach trace metadata and finish with one deterministic run summary."""

    trace_id = run_id or uuid4().hex
    started = perf_counter()
    sequence = 0
    task_ids: set[int | str] = set()
    completed_ids: set[int | str] = set()
    failed_ids: set[int | str] = set()
    source_urls: set[str] = set()
    citation_coverage: float | None = None

    def enrich(event: dict[str, Any]) -> dict[str, Any]:
        nonlocal sequence
        sequence += 1
        return {
            **event,
            "run_id": trace_id,
            "sequence": sequence,
            "timestamp": datetime.now(UTC).isoformat(),
            "elapsed_ms": round((perf_counter() - started) * 1000),
        }

    yield enrich({"type": "run_started", "mode": mode})

    for event in events:
        event_type = event.get("type")
        if event_type == "done":
            continue

        task_id = event.get("task_id")
        if task_id is not None:
            task_ids.add(task_id)
        if event_type == "todo_list":
            for task in event.get("tasks") or []:
                if isinstance(task, dict) and task.get("id") is not None:
                    task_ids.add(task["id"])
        if event_type == "task_status":
            if event.get("status") == "completed" and task_id is not None:
                completed_ids.add(task_id)
            if event.get("status") == "failed" and task_id is not None:
                failed_ids.add(task_id)
        if event_type == "sources":
            for source in event.get("sources") or []:
                if isinstance(source, dict) and source.get("url"):
                    source_urls.add(str(source["url"]))
            for key in ("latest_sources", "sources_summary"):
                value = event.get(key)
                if isinstance(value, str):
                    source_urls.update(URL_PATTERN.findall(value))
        if event_type in {"evidence_report", "final_report"}:
            report = event.get("evidence_report")
            if isinstance(report, dict) and isinstance(
                report.get("citation_coverage"), (int, float)
            ):
                citation_coverage = float(report["citation_coverage"])

        yield enrich(event)

    duration_ms = round((perf_counter() - started) * 1000)
    metrics = {
        "duration_ms": duration_ms,
        "task_total": len(task_ids),
        "task_completed": len(completed_ids),
        "task_failed": len(failed_ids),
        "source_count": len(source_urls),
        "citation_coverage": citation_coverage,
    }
    yield enrich({"type": "run_metrics", "metrics": metrics})
    yield enrich({"type": "done"})
