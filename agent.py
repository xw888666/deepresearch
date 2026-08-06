"""Orchestrator coordinating the deep research workflow."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Callable, Iterator
from uuid import uuid4

from hello_agents import HelloAgentsLLM, ToolAwareSimpleAgent
from hello_agents.tools import ToolRegistry
from hello_agents.tools.builtin.note_tool import NoteTool
from langgraph.config import get_stream_writer

from config import Configuration
from models import SummaryState, SummaryStateOutput, TodoItem
from prompts import (
    evidence_critic_system_prompt,
    report_writer_instructions,
    task_summarizer_instructions,
    todo_planner_system_prompt,
)
from services.evaluation import build_evidence_report
from services.evidence_critic import EvidenceCriticService
from services.planner import PlanningService
from services.reporter import ReportingService
from services.search import dispatch_search, normalize_sources, prepare_research_context
from services.summarizer import SummarizationService
from services.tool_events import ToolCallTracker
from workflow import ResearchGraphState, ResearchWorkerState, build_research_graph

logger = logging.getLogger(__name__)


class DeepResearchAgent:
    """Coordinator orchestrating TODO-based research workflow using HelloAgents."""

    def __init__(self, config: Configuration | None = None) -> None:
        """Initialise the coordinator with configuration and shared tools."""
        self.config = config or Configuration.from_env()
        self.llm = self._init_llm()

        self.note_tool = (
            NoteTool(workspace=self.config.notes_workspace)
            if self.config.enable_notes
            else None
        )
        self.tools_registry: ToolRegistry | None = None
        if self.note_tool:
            registry = ToolRegistry()
            registry.register_tool(self.note_tool)
            self.tools_registry = registry

        self._tool_tracker = ToolCallTracker(
            self.config.notes_workspace if self.config.enable_notes else None
        )
        self._tool_event_sink_enabled = False
        self._state_lock = Lock()

        self.todo_agent = self._create_tool_aware_agent(
            name="研究规划专家",
            system_prompt=todo_planner_system_prompt.strip(),
        )
        self.report_agent = self._create_tool_aware_agent(
            name="报告撰写专家",
            system_prompt=report_writer_instructions.strip(),
        )

        self._summarizer_factory: Callable[[], ToolAwareSimpleAgent] = lambda: self._create_tool_aware_agent(  # noqa: E501
            name="任务总结专家",
            system_prompt=task_summarizer_instructions.strip(),
        )
        self._critic_factory: Callable[[], ToolAwareSimpleAgent] = lambda: self._create_tool_aware_agent(  # noqa: E501
            name="证据审查专家",
            system_prompt=evidence_critic_system_prompt.strip(),
            with_tools=False,
        )

        self.planner = PlanningService(self.todo_agent, self.config)
        self.summarizer = SummarizationService(self._summarizer_factory, self.config)
        self.evidence_critic = EvidenceCriticService(self._critic_factory, self.config)
        self.reporting = ReportingService(self.report_agent, self.config)
        self._last_search_notices: list[str] = []
        self.graph = build_research_graph(
            plan_node=self._plan_node,
            research_node=self._research_node,
            report_node=self._report_node,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def _init_llm(self) -> HelloAgentsLLM:
        """Instantiate HelloAgentsLLM following configuration preferences."""
        llm_kwargs: dict[str, Any] = {"temperature": 0.0}

        model_id = self.config.llm_model_id or self.config.local_llm
        if model_id:
            llm_kwargs["model"] = model_id

        provider = (self.config.llm_provider or "").strip()
        if provider:
            llm_kwargs["provider"] = provider

        if provider == "ollama":
            llm_kwargs["base_url"] = self.config.sanitized_ollama_url()
            if self.config.llm_api_key:
                llm_kwargs["api_key"] = self.config.llm_api_key
            else:
                llm_kwargs["api_key"] = "ollama"
        elif provider == "lmstudio":
            llm_kwargs["base_url"] = self.config.lmstudio_base_url
            if self.config.llm_api_key:
                llm_kwargs["api_key"] = self.config.llm_api_key
        else:
            if self.config.llm_base_url:
                llm_kwargs["base_url"] = self.config.llm_base_url
            if self.config.llm_api_key:
                llm_kwargs["api_key"] = self.config.llm_api_key

        return HelloAgentsLLM(**llm_kwargs)

    def _create_tool_aware_agent(
        self,
        *,
        name: str,
        system_prompt: str,
        with_tools: bool = True,
    ) -> ToolAwareSimpleAgent:
        """Instantiate a ToolAwareSimpleAgent sharing tool registry and tracker."""
        tool_registry = self.tools_registry if with_tools else None
        return ToolAwareSimpleAgent(
            name=name,
            llm=self.llm,
            system_prompt=system_prompt,
            enable_tool_calling=tool_registry is not None,
            tool_registry=tool_registry,
            tool_call_listener=self._tool_tracker.record if with_tools else None,
        )

    def _set_tool_event_sink(self, sink: Callable[[dict[str, Any]], None] | None) -> None:
        """Enable or disable immediate tool event callbacks."""
        self._tool_event_sink_enabled = sink is not None
        self._tool_tracker.set_event_sink(sink)

    def run(self, topic: str) -> SummaryStateOutput:
        """Execute the compiled LangGraph workflow and return the final report."""
        self._tool_tracker.reset()
        graph_state = self.graph.invoke(
            {
                "research_topic": topic,
                "streaming": False,
                "completed_tasks": [],
            },
            config=self._graph_config(),
        )
        report = str(graph_state.get("report") or "")
        todo_items = list(
            graph_state.get("completed_tasks")
            or graph_state.get("todo_items")
            or []
        )
        todo_items.sort(key=lambda item: item.id)

        return SummaryStateOutput(
            running_summary=report,
            report_markdown=report,
            todo_items=todo_items,
            evidence_report=dict(graph_state.get("evidence_report") or {}),
        )

    def run_stream(self, topic: str) -> Iterator[dict[str, Any]]:
        """Stream custom SSE-compatible events from the LangGraph workflow."""
        logger.debug("Starting streaming research: topic=%s", topic)
        self._tool_tracker.reset()
        for event in self.graph.stream(
            {
                "research_topic": topic,
                "streaming": True,
                "completed_tasks": [],
            },
            config=self._graph_config(),
            stream_mode="custom",
        ):
            if isinstance(event, dict):
                yield event
        yield {"type": "done"}

    @staticmethod
    def _graph_config() -> dict[str, dict[str, str]]:
        """Create an isolated checkpoint thread for one research run."""
        return {"configurable": {"thread_id": str(uuid4())}}

    @staticmethod
    def _emit_graph_event(event: dict[str, Any], *, streaming: bool) -> None:
        """Write one custom event when the graph is running in stream mode."""
        if streaming:
            get_stream_writer()(event)

    def _plan_node(self, state: ResearchGraphState) -> dict[str, Any]:
        """Plan research tasks and expose them to the graph workers."""
        streaming = state.get("streaming", False)
        self._emit_graph_event(
            {"type": "status", "message": "初始化研究流程"},
            streaming=streaming,
        )

        runtime_state = SummaryState(research_topic=state["research_topic"])
        runtime_state.todo_items = self.planner.plan_todo_list(runtime_state)
        if not runtime_state.todo_items:
            logger.info("No TODO items generated; falling back to single task")
            runtime_state.todo_items = [self.planner.create_fallback_task(runtime_state)]

        for task in runtime_state.todo_items:
            task.stream_token = f"task_{task.id}"

        for event in self._drain_tool_events(runtime_state, step=0):
            self._emit_graph_event(event, streaming=streaming)

        self._emit_graph_event(
            {
                "type": "todo_list",
                "tasks": [self._serialize_task(task) for task in runtime_state.todo_items],
                "step": 0,
            },
            streaming=streaming,
        )
        return {"todo_items": runtime_state.todo_items}

    def _research_node(self, state: ResearchWorkerState) -> dict[str, Any]:
        """Execute search and summarization for one dynamically-sent task."""
        task = state["task"]
        step = state["step"]
        streaming = state["streaming"]
        runtime_state = SummaryState(
            research_topic=state["research_topic"],
            todo_items=state["todo_items"],
            research_loop_count=max(0, step - 1),
        )

        self._emit_graph_event(
            self._decorate_task_event(
                {
                    "type": "task_status",
                    "status": "in_progress",
                    "title": task.title,
                    "intent": task.intent,
                    "note_id": task.note_id,
                    "note_path": task.note_path,
                },
                task=task,
                step=step,
                tasks=state["todo_items"],
            ),
            streaming=streaming,
        )

        try:
            for event in self._execute_task(
                runtime_state,
                task,
                emit_stream=streaming,
                step=step,
            ):
                self._emit_graph_event(
                    self._decorate_task_event(
                        event,
                        task=task,
                        step=step,
                        tasks=state["todo_items"],
                    ),
                    streaming=streaming,
                )
        except Exception as exc:  # pragma: no cover - backend integration guardrail
            logger.exception("Task execution failed", exc_info=exc)
            task.status = "failed"
            self._emit_graph_event(
                self._decorate_task_event(
                    {
                        "type": "task_status",
                        "status": "failed",
                        "detail": str(exc),
                        "title": task.title,
                        "intent": task.intent,
                        "note_id": task.note_id,
                        "note_path": task.note_path,
                    },
                    task=task,
                    step=step,
                    tasks=state["todo_items"],
                ),
                streaming=streaming,
            )

        return {"completed_tasks": [task]}

    def _report_node(self, state: ResearchGraphState) -> dict[str, Any]:
        """Join worker results and generate the final report."""
        streaming = state.get("streaming", False)
        tasks = list(state.get("completed_tasks") or state.get("todo_items") or [])
        tasks.sort(key=lambda item: item.id)
        runtime_state = SummaryState(
            research_topic=state["research_topic"],
            todo_items=tasks,
        )

        report = self.reporting.generate_report(runtime_state)
        evidence_report = build_evidence_report(tasks, report).to_dict()
        final_step = len(tasks) + 1
        for event in self._drain_tool_events(runtime_state, step=final_step):
            self._emit_graph_event(event, streaming=streaming)

        runtime_state.structured_report = report
        runtime_state.running_summary = report
        note_event = self._persist_final_report(runtime_state, report)
        if note_event:
            self._emit_graph_event(note_event, streaming=streaming)

        self._emit_graph_event(
            {"type": "evidence_report", "evidence_report": evidence_report},
            streaming=streaming,
        )
        self._emit_graph_event(
            {
                "type": "final_report",
                "report": report,
                "evidence_report": evidence_report,
                "note_id": runtime_state.report_note_id,
                "note_path": runtime_state.report_note_path,
            },
            streaming=streaming,
        )
        return {
            "todo_items": tasks,
            "report": report,
            "report_note_id": runtime_state.report_note_id,
            "report_note_path": runtime_state.report_note_path,
            "evidence_report": evidence_report,
        }

    @staticmethod
    def _decorate_task_event(
        event: dict[str, Any],
        *,
        task: TodoItem,
        step: int,
        tasks: list[TodoItem],
    ) -> dict[str, Any]:
        """Attach the task routing metadata expected by the existing frontend."""
        payload = dict(event)
        target_task_id = payload.get("task_id")
        if target_task_id is None:
            target_task_id = task.id
            payload["task_id"] = task.id

        step_by_task_id = {item.id: index for index, item in enumerate(tasks, start=1)}
        payload["step"] = step_by_task_id.get(target_task_id, step)
        payload["stream_token"] = f"task_{target_task_id}"
        return payload

    # ------------------------------------------------------------------
    # Execution helpers
    # ------------------------------------------------------------------
    def _execute_task(
        self,
        state: SummaryState,
        task: TodoItem,
        *,
        emit_stream: bool,
        step: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Run search + summarization for a single task."""
        task_started = perf_counter()
        task.status = "in_progress"

        search_started = perf_counter()
        max_rounds = self.config.max_web_research_loops
        aggregated_results: list[dict[str, Any]] = []
        seen_results: set[str] = set()
        notices: list[str] = []
        answers: list[str] = []
        backend = self.config.search_api.value
        search_rounds = 0
        critic_calls = 0
        current_query = task.query

        for round_index in range(max_rounds):
            search_rounds += 1
            round_result, round_notices, round_answer, backend = dispatch_search(
                current_query,
                self.config,
                round_index,
            )
            notices.extend(round_notices)
            if round_answer:
                answers.append(round_answer)

            if round_result:
                for item in round_result.get("results") or []:
                    if not isinstance(item, dict):
                        continue
                    url = str(item.get("url") or "").strip()
                    identity = url or f"{item.get('title')}::{item.get('content')}"
                    if identity and identity not in seen_results:
                        seen_results.add(identity)
                        aggregated_results.append(item)

            current_sources = normalize_sources({"results": aggregated_results})
            assessment = self.evidence_critic.assess(
                task,
                current_sources,
                round_index=round_index,
            )
            critic_calls += 1
            assessment_payload = assessment.to_dict()
            task.evidence_assessments.append(assessment_payload)

            if emit_stream:
                yield {
                    "type": "status",
                    "message": (
                        f"完成第 {search_rounds}/{max_rounds} 轮检索，"
                        f"累计 {len(aggregated_results)} 个独立来源"
                    ),
                    "task_id": task.id,
                    "step": step,
                }
                for event in self._drain_tool_events(state, step=step):
                    yield event
                yield {
                    "type": "evidence_assessment",
                    "task_id": task.id,
                    "round": search_rounds,
                    "assessment": assessment_payload,
                    "step": step,
                }

            if assessment.is_sufficient:
                break
            if assessment.next_query:
                current_query = assessment.next_query

        search_result = {
            "results": aggregated_results,
            "backend": backend,
            "notices": notices,
        }
        answer_text = "\n\n".join(answers) or None
        search_ms = round((perf_counter() - search_started) * 1000)
        self._last_search_notices = notices
        task.notices = notices

        if emit_stream:
            for event in self._drain_tool_events(state, step=step):
                yield event
        else:
            self._drain_tool_events(state)

        if notices and emit_stream:
            for notice in notices:
                if notice:
                    yield {
                        "type": "status",
                        "message": notice,
                        "task_id": task.id,
                        "step": step,
                    }

        if not search_result or not search_result.get("results"):
            task.status = "skipped"
            task.metrics = {
                "duration_ms": round((perf_counter() - task_started) * 1000),
                "search_ms": search_ms,
                "summary_ms": 0,
                "source_count": 0,
                "search_rounds": search_rounds,
                "critic_calls": critic_calls,
            }
            if emit_stream:
                for event in self._drain_tool_events(state, step=step):
                    yield event
                yield {
                    "type": "task_status",
                    "task_id": task.id,
                    "status": "skipped",
                    "title": task.title,
                    "intent": task.intent,
                    "note_id": task.note_id,
                    "note_path": task.note_path,
                    "metrics": task.metrics,
                    "step": step,
                }
            else:
                self._drain_tool_events(state)
            return
        else:
            if not emit_stream:
                self._drain_tool_events(state)

        sources_summary, context = prepare_research_context(
            search_result,
            answer_text,
            self.config,
        )

        task.sources_summary = sources_summary
        task.sources = normalize_sources(search_result)

        with self._state_lock:
            state.web_research_results.append(context)
            state.sources_gathered.append(sources_summary)
            state.research_loop_count += 1

        summary_text: str | None = None
        summary_started = perf_counter()

        if emit_stream:
            for event in self._drain_tool_events(state, step=step):
                yield event
            yield {
                "type": "sources",
                "task_id": task.id,
                "latest_sources": sources_summary,
                "sources": task.sources,
                "raw_context": context,
                "step": step,
                "backend": backend,
                "note_id": task.note_id,
                "note_path": task.note_path,
            }

            summary_stream, summary_getter = self.summarizer.stream_task_summary(state, task, context)
            try:
                for event in self._drain_tool_events(state, step=step):
                    yield event
                for chunk in summary_stream:
                    if chunk:
                        yield {
                            "type": "task_summary_chunk",
                            "task_id": task.id,
                            "content": chunk,
                            "note_id": task.note_id,
                            "step": step,
                        }
                    for event in self._drain_tool_events(state, step=step):
                        yield event
            finally:
                summary_text = summary_getter()
        else:
            summary_text = self.summarizer.summarize_task(state, task, context)
            self._drain_tool_events(state)

        task.summary = summary_text.strip() if summary_text else "暂无可用信息"
        task.status = "completed"
        task.metrics = {
            "duration_ms": round((perf_counter() - task_started) * 1000),
            "search_ms": search_ms,
            "summary_ms": round((perf_counter() - summary_started) * 1000),
            "source_count": len(task.sources),
            "search_rounds": search_rounds,
            "critic_calls": critic_calls,
        }

        if emit_stream:
            for event in self._drain_tool_events(state, step=step):
                yield event
            yield {
                "type": "task_status",
                "task_id": task.id,
                "status": "completed",
                "summary": task.summary,
                "sources_summary": task.sources_summary,
                "sources": task.sources,
                "metrics": task.metrics,
                "note_id": task.note_id,
                "note_path": task.note_path,
                "step": step,
            }
        else:
            self._drain_tool_events(state)

    def _drain_tool_events(
        self,
        state: SummaryState,
        *,
        step: int | None = None,
    ) -> list[dict[str, Any]]:
        """Proxy to the shared tool call tracker."""
        events = self._tool_tracker.drain(state, step=step)
        if self._tool_event_sink_enabled:
            return []
        return events

    @property
    def _tool_call_events(self) -> list[dict[str, Any]]:
        """Expose recorded tool events for legacy integrations."""
        return self._tool_tracker.as_dicts()

    def _serialize_task(self, task: TodoItem) -> dict[str, Any]:
        """Convert task dataclass to serializable dict for frontend."""
        return {
            "id": task.id,
            "title": task.title,
            "intent": task.intent,
            "query": task.query,
            "status": task.status,
            "summary": task.summary,
            "sources_summary": task.sources_summary,
            "note_id": task.note_id,
            "note_path": task.note_path,
            "stream_token": task.stream_token,
            "sources": task.sources,
            "metrics": task.metrics,
            "evidence_assessments": task.evidence_assessments,
        }

    def _persist_final_report(self, state: SummaryState, report: str) -> dict[str, Any] | None:
        if not self.note_tool or not report or not report.strip():
            return None

        note_title = f"研究报告：{state.research_topic}".strip() or "研究报告"
        tags = ["deep_research", "report"]
        content = report.strip()

        note_id = self._find_existing_report_note_id(state)
        response = ""

        if note_id:
            response = self.note_tool.run(
                {
                    "action": "update",
                    "note_id": note_id,
                    "title": note_title,
                    "note_type": "conclusion",
                    "tags": tags,
                    "content": content,
                }
            )
            if response.startswith("❌"):
                note_id = None

        if not note_id:
            response = self.note_tool.run(
                {
                    "action": "create",
                    "title": note_title,
                    "note_type": "conclusion",
                    "tags": tags,
                    "content": content,
                }
            )
            note_id = self._extract_note_id_from_text(response)

        if not note_id:
            return None

        state.report_note_id = note_id
        if self.config.notes_workspace:
            note_path = Path(self.config.notes_workspace) / f"{note_id}.md"
            state.report_note_path = str(note_path)
        else:
            note_path = None

        payload = {
            "type": "report_note",
            "note_id": note_id,
            "title": note_title,
            "content": content,
        }
        if note_path:
            payload["note_path"] = str(note_path)

        return payload

    def _find_existing_report_note_id(self, state: SummaryState) -> str | None:
        if state.report_note_id:
            return state.report_note_id

        for event in reversed(self._tool_tracker.as_dicts()):
            if event.get("tool") != "note":
                continue

            parameters = event.get("parsed_parameters") or {}
            if not isinstance(parameters, dict):
                continue

            action = parameters.get("action")
            if action not in {"create", "update"}:
                continue

            note_type = parameters.get("note_type")
            if note_type != "conclusion":
                title = parameters.get("title")
                if not (isinstance(title, str) and title.startswith("研究报告")):
                    continue

            note_id = parameters.get("note_id")
            if not note_id:
                note_id = self._tool_tracker._extract_note_id(event.get("result", ""))  # type: ignore[attr-defined]

            if note_id:
                return note_id

        return None

    @staticmethod
    def _extract_note_id_from_text(response: str) -> str | None:
        if not response:
            return None

        match = re.search(r"ID:\s*([^\n]+)", response)
        if not match:
            return None

        return match.group(1).strip()


def run_deep_research(topic: str, config: Configuration | None = None) -> SummaryStateOutput:
    """Run deep research through the class-based API."""
    agent = DeepResearchAgent(config=config)
    return agent.run(topic)
