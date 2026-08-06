"""Deterministic offline agent used for reliable product demonstrations."""

from __future__ import annotations

from collections.abc import Iterator
from time import perf_counter
from typing import Any

from models import SummaryStateOutput, TodoItem
from services.evaluation import build_evidence_report


class DemoResearchAgent:
    """Mirror the production event contract without network or model calls."""

    def __init__(self) -> None:
        self._tasks: list[TodoItem] = []

    @staticmethod
    def _build_tasks(topic: str) -> list[TodoItem]:
        definitions = [
            (
                "问题与生态梳理",
                "界定问题、关键参与者与方案边界，建立后续分析坐标系。",
                f"{topic} 背景 生态 关键方案",
                [
                    {
                        "title": "LangGraph: Workflows and agents",
                        "url": "https://docs.langchain.com/oss/python/langgraph/workflows-agents",
                        "snippet": "图状态、节点与可恢复执行的工程化参考。",
                    },
                    {
                        "title": "Anthropic: Building effective agents",
                        "url": "https://www.anthropic.com/research/building-effective-agents",
                        "snippet": "Agent 工作流与自主 Agent 的设计取舍。",
                    },
                ],
            ),
            (
                "工程方案对比",
                "比较编排、工具调用、状态管理和流式交互的实现路径。",
                f"{topic} 架构 工具调用 状态管理 对比",
                [
                    {
                        "title": "FastAPI: StreamingResponse",
                        "url": "https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse",
                        "snippet": "服务端流式响应的实现基础。",
                    },
                    {
                        "title": "OpenAI: Evaluation best practices",
                        "url": "https://platform.openai.com/docs/guides/evaluation-best-practices",
                        "snippet": "建立可重复评测与持续改进闭环。",
                    },
                ],
            ),
            (
                "风险与落地路线",
                "识别可靠性、成本、评测与可观测性风险，并给出迭代路径。",
                f"{topic} 风险 评测 可观测性 落地",
                [
                    {
                        "title": "OWASP Top 10 for LLM Applications",
                        "url": "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
                        "snippet": "提示注入、敏感信息与工具权限等安全风险。",
                    },
                    {
                        "title": "OpenTelemetry documentation",
                        "url": "https://opentelemetry.io/docs/",
                        "snippet": "Trace、Metric 与 Log 的统一可观测性模型。",
                    },
                ],
            ),
        ]
        return [
            TodoItem(
                id=index,
                title=title,
                intent=intent,
                query=query,
                sources=sources,
                sources_summary="\n".join(
                    f"* {source['title']} : {source['url']}" for source in sources
                ),
            )
            for index, (title, intent, query, sources) in enumerate(definitions, start=1)
        ]

    @staticmethod
    def _summary(task: TodoItem) -> str:
        if task.id == 1:
            return (
                "### 任务总结\n"
                "- 将复杂目标拆成边界清晰、可并行执行的子任务。\n"
                "- 用显式状态图约束执行边界，同时保留模型在规划和归纳环节的灵活性。\n"
                "- 生产方案需要让每条结论都能回溯到来源与工具调用。"
            )
        if task.id == 2:
            return (
                "### 任务总结\n"
                "- Planner–Worker–Reporter 适合深度研究：规划一次、并行取证、集中汇总。\n"
                "- SSE 可把节点状态、来源、生成片段和指标以统一事件协议推送到前端。\n"
                "- 结构化输出与确定性评测能降低模型漂移造成的维护成本。"
            )
        return (
            "### 任务总结\n"
            "- 主要风险来自幻觉、来源单一、提示注入、长任务失败与成本不可控。\n"
            "- 应同时记录 run_id、阶段耗时、任务成功率、来源覆盖率和引用覆盖率。\n"
            "- 落地顺序建议为：离线回归集 → 灰度流量 → 人工抽检 → 自动告警。"
        )

    @staticmethod
    def _report(topic: str, tasks: list[TodoItem]) -> str:
        return f"""## 背景概览

本报告围绕“{topic}”演示一条可观测的深度研究链路。离线模式使用固定证据，重点展示 Agent 编排与产品交互，不代表对该主题的实时研究结论。

## 核心洞见

1. 用 Planner–Worker–Reporter 将规划、并行取证和汇总解耦，可独立测试每个阶段。
2. Agent 的工程价值不仅是生成内容，还包括可恢复状态、工具边界、来源追踪和质量门禁。
3. 面向生产的系统应同时具备在线 trace 与离线 eval，避免仅凭主观体验判断效果。

## 证据与数据

- 3 个任务均完成，覆盖架构、工程实现与风险治理。
- 每个任务配置 2 个独立来源，并在报告中保留链接用于追溯。

## 风险与挑战

- 演示数据不是实时检索结果；真实模式仍需验证搜索质量、模型稳定性和成本。
- 自动证据检查只衡量覆盖率与可追溯性，不能替代事实核查和领域专家判断。

## 参考来源

- [LangGraph 工作流与 Agent](https://docs.langchain.com/oss/python/langgraph/workflows-agents)
- [Anthropic：构建有效 Agent](https://www.anthropic.com/research/building-effective-agents)
- [FastAPI StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse)
- [OpenAI 评测最佳实践](https://platform.openai.com/docs/guides/evaluation-best-practices)
- [OWASP LLM 应用风险](https://owasp.org/www-project-top-10-for-large-language-model-applications/)
- [OpenTelemetry](https://opentelemetry.io/docs/)
"""

    def run(self, topic: str) -> SummaryStateOutput:
        """Return a complete deterministic research result."""

        tasks = self._build_tasks(topic)
        for task in tasks:
            task.status = "completed"
            task.summary = self._summary(task)
        report = self._report(topic, tasks)
        evidence_report = build_evidence_report(tasks, report).to_dict()
        return SummaryStateOutput(
            running_summary=report,
            report_markdown=report,
            todo_items=tasks,
            evidence_report=evidence_report,
        )

    def run_stream(self, topic: str) -> Iterator[dict[str, Any]]:
        """Yield the same event shapes as the production LangGraph agent."""

        self._tasks = self._build_tasks(topic)
        yield {"type": "status", "message": "离线演示：初始化研究流程"}
        yield {
            "type": "todo_list",
            "tasks": [self._serialize_task(task) for task in self._tasks],
            "step": 0,
        }

        for step, task in enumerate(self._tasks, start=1):
            started = perf_counter()
            task.status = "in_progress"
            yield {
                "type": "task_status",
                "task_id": task.id,
                "status": "in_progress",
                "title": task.title,
                "intent": task.intent,
                "query": task.query,
                "step": step,
                "stream_token": f"task_{task.id}",
            }
            yield {
                "type": "tool_call",
                "task_id": task.id,
                "event_id": task.id,
                "agent": "ResearchWorker",
                "tool": "demo_search",
                "parameters": {"query": task.query, "max_results": 2},
                "result": f"命中 {len(task.sources)} 条离线演示来源",
                "step": step,
            }
            yield {
                "type": "sources",
                "task_id": task.id,
                "latest_sources": task.sources_summary,
                "sources": task.sources,
                "backend": "offline-demo",
                "step": step,
            }

            task.summary = self._summary(task)
            for chunk in task.summary.splitlines(keepends=True):
                yield {
                    "type": "task_summary_chunk",
                    "task_id": task.id,
                    "content": chunk,
                    "step": step,
                }

            task.status = "completed"
            task.metrics = {
                "duration_ms": round((perf_counter() - started) * 1000),
                "search_ms": 0,
                "summary_ms": 0,
                "source_count": len(task.sources),
                "search_rounds": 1,
                "critic_calls": 0,
            }
            yield {
                "type": "task_status",
                "task_id": task.id,
                "status": "completed",
                "summary": task.summary,
                "sources_summary": task.sources_summary,
                "sources": task.sources,
                "metrics": task.metrics,
                "step": step,
                "stream_token": f"task_{task.id}",
            }

        report = self._report(topic, self._tasks)
        evidence_report = build_evidence_report(self._tasks, report).to_dict()
        yield {"type": "evidence_report", "evidence_report": evidence_report}
        yield {
            "type": "final_report",
            "report": report,
            "evidence_report": evidence_report,
        }
        yield {"type": "done"}

    @staticmethod
    def _serialize_task(task: TodoItem) -> dict[str, Any]:
        return {
            "id": task.id,
            "title": task.title,
            "intent": task.intent,
            "query": task.query,
            "status": task.status,
            "sources": task.sources,
            "metrics": task.metrics,
            "stream_token": f"task_{task.id}",
        }
