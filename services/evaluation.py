"""Deterministic evidence checks for a completed research run.

The evaluator intentionally avoids another LLM call.  It gives operators a fast,
repeatable signal about evidence coverage and traceability without inventing a
subjective aggregate score.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from urllib.parse import urlparse

from models import TodoItem

URL_PATTERN = re.compile(r"https?://[^\s)>\]}]+")


@dataclass(frozen=True)
class EvidenceReport:
    """Serializable objective evidence summary."""

    completed_tasks: int
    total_tasks: int
    tasks_with_evidence: int
    source_count: int
    domain_count: int
    cited_source_count: int
    uncited_source_count: int
    evidence_coverage: float
    citation_coverage: float
    issues: list[str]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible payload."""

        return asdict(self)


def _clean_url(value: str) -> str:
    return value.rstrip(".,;:!?\"'")


def _task_urls(task: TodoItem) -> set[str]:
    urls = {
        _clean_url(str(source.get("url") or ""))
        for source in task.sources
        if source.get("url")
    }
    if task.sources_summary:
        urls.update(_clean_url(url) for url in URL_PATTERN.findall(task.sources_summary))
    return {url for url in urls if url}


def build_evidence_report(tasks: list[TodoItem], report: str) -> EvidenceReport:
    """Measure task completion, evidence coverage, diversity, and citations."""

    total_tasks = len(tasks)
    completed_tasks = sum(task.status == "completed" for task in tasks)
    task_urls = [_task_urls(task) for task in tasks]
    all_urls = set().union(*task_urls) if task_urls else set()
    domains = {
        urlparse(url).netloc.lower().removeprefix("www.")
        for url in all_urls
        if urlparse(url).netloc
    }
    report_urls = {_clean_url(url) for url in URL_PATTERN.findall(report or "")}
    cited_urls = all_urls.intersection(report_urls)

    evidenced_tasks = sum(bool(urls) for urls in task_urls)
    evidence_coverage = evidenced_tasks / total_tasks if total_tasks else 0.0
    citation_coverage = len(cited_urls) / len(all_urls) if all_urls else 0.0

    issues: list[str] = []
    if completed_tasks < total_tasks:
        issues.append("存在未完成的研究任务，结论覆盖可能不完整。")
    if evidence_coverage < 1:
        issues.append("部分任务缺少可追溯来源。")
    if len(domains) < 2:
        issues.append("来源域名较集中，建议补充独立信源进行交叉验证。")
    if all_urls and citation_coverage < 0.6:
        issues.append("最终报告未充分引用已收集的来源链接。")
    if not issues:
        issues.append("自动检查未发现明显问题；关键事实仍建议人工复核。")

    return EvidenceReport(
        completed_tasks=completed_tasks,
        total_tasks=total_tasks,
        tasks_with_evidence=evidenced_tasks,
        source_count=len(all_urls),
        domain_count=len(domains),
        cited_source_count=len(cited_urls),
        uncited_source_count=len(all_urls - cited_urls),
        evidence_coverage=round(evidence_coverage, 3),
        citation_coverage=round(citation_coverage, 3),
        issues=issues,
    )
