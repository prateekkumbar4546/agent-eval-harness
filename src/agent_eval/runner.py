"""Running a suite against an agent and building a report.

An agent is any callable taking an ``AgentInput`` and returning a
string, a dict, or an ``AgentResult``. Agent exceptions fail that task
and are recorded in the trace; they never abort the run, because one
crashing task should not hide the other ninety-nine results.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .accounting import Accounting, PriceTable, summarise
from .graders import grade
from .models import AgentInput, AgentResult, GradeResult, Suite, Task

AgentFn = Callable[[AgentInput], Any]


@dataclass
class TaskOutcome:
    task_id: str
    passed: bool
    score: float
    weight: float
    grader: str
    reason: str
    tags: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    priced: bool = True
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    grade_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "score": self.score,
            "weight": self.weight,
            "grader": self.grader,
            "reason": self.reason,
            "tags": self.tags,
            "cost_usd": round(self.cost_usd, 10),
            "priced": self.priced,
            "latency_ms": round(self.latency_ms, 3),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "error": self.error,
            "grade_details": self.grade_details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskOutcome":
        return cls(
            task_id=str(data.get("task_id", "")),
            passed=bool(data.get("passed")),
            score=float(data.get("score", 0.0)),
            weight=float(data.get("weight", 1.0)),
            grader=str(data.get("grader", "")),
            reason=str(data.get("reason", "")),
            tags=list(data.get("tags") or []),
            cost_usd=float(data.get("cost_usd", 0.0)),
            priced=bool(data.get("priced", True)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            error=data.get("error"),
            grade_details=dict(data.get("grade_details") or {}),
        )


@dataclass
class RunReport:
    suite_name: str
    suite_version: str
    agent_name: str
    outcomes: list[TaskOutcome] = field(default_factory=list)
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.outcomes)

    @property
    def passed(self) -> int:
        return sum(1 for o in self.outcomes if o.passed)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def weighted_score(self) -> float:
        total_weight = sum(o.weight for o in self.outcomes)
        if not total_weight:
            return 0.0
        return sum(o.score * o.weight for o in self.outcomes) / total_weight

    @property
    def mean_score(self) -> float:
        return sum(o.score for o in self.outcomes) / self.total if self.total else 0.0

    def accounting(self) -> Accounting:
        latencies = [o.latency_ms for o in self.outcomes]
        total_cost = sum(o.cost_usd for o in self.outcomes)
        return Accounting(
            total_cost_usd=total_cost,
            unpriced_tasks=sum(1 for o in self.outcomes if not o.priced),
            input_tokens=sum(o.input_tokens for o in self.outcomes),
            output_tokens=sum(o.output_tokens for o in self.outcomes),
            latency=summarise(latencies),
            cost_per_passed_usd=(total_cost / self.passed) if self.passed else None,
        )

    def by_tag(self) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[TaskOutcome]] = {}
        for outcome in self.outcomes:
            for tag in outcome.tags or ["(untagged)"]:
                groups.setdefault(tag, []).append(outcome)
        return {tag: _group_summary(items) for tag, items in sorted(groups.items())}

    def by_grader(self) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[TaskOutcome]] = {}
        for outcome in self.outcomes:
            groups.setdefault(outcome.grader, []).append(outcome)
        return {name: _group_summary(items) for name, items in sorted(groups.items())}

    def outcome(self, task_id: str) -> TaskOutcome | None:
        for item in self.outcomes:
            if item.task_id == task_id:
                return item
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "suite": self.suite_name,
            "suite_version": self.suite_version,
            "agent": self.agent_name,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": round(self.pass_rate, 6),
            "weighted_score": round(self.weighted_score, 6),
            "mean_score": round(self.mean_score, 6),
            "accounting": self.accounting().to_dict(),
            "by_tag": self.by_tag(),
            "by_grader": self.by_grader(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "suite_version": self.suite_version,
            "agent_name": self.agent_name,
            "created_at": self.created_at,
            "metadata": self.metadata,
            "summary": self.summary(),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunReport":
        return cls(
            suite_name=str(data.get("suite_name", "")),
            suite_version=str(data.get("suite_version", "")),
            agent_name=str(data.get("agent_name", "")),
            created_at=str(data.get("created_at", "")),
            metadata=dict(data.get("metadata") or {}),
            outcomes=[TaskOutcome.from_dict(o) for o in data.get("outcomes") or []],
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, default=str) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RunReport":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def headline(self) -> str:
        acct = self.accounting()
        return (
            f"{self.agent_name} on {self.suite_name} v{self.suite_version}: "
            f"{self.passed}/{self.total} passed "
            f"(pass rate {self.pass_rate:.1%}, weighted score {self.weighted_score:.3f}, "
            f"cost ${acct.total_cost_usd:.4f}, "
            f"p95 latency {acct.latency['p95']:.1f}ms)"
        )


def _group_summary(items: list[TaskOutcome]) -> dict[str, Any]:
    passed = sum(1 for o in items if o.passed)
    return {
        "total": len(items),
        "passed": passed,
        "pass_rate": round(passed / len(items), 6) if items else 0.0,
        "mean_score": round(sum(o.score for o in items) / len(items), 6) if items else 0.0,
    }


def _resolve_cost(result: AgentResult, prices: PriceTable | None) -> tuple[float, bool]:
    if result.cost_usd is not None:
        return float(result.cost_usd), True
    if prices is not None and (result.input_tokens or result.output_tokens):
        return prices.cost(result.input_tokens, result.output_tokens), True
    if result.input_tokens or result.output_tokens:
        return 0.0, False
    return 0.0, True


def run_suite(
    agent: AgentFn,
    suite: Suite,
    agent_name: str = "agent",
    prices: PriceTable | None = None,
    trace_path: str | Path | None = None,
    clock: Callable[[], float] | None = None,
    created_at: str = "",
    metadata: dict[str, Any] | None = None,
) -> RunReport:
    """Run every task once, in suite order. Returns a report.

    ``clock`` returns seconds and exists so tests can measure latency
    deterministically. ``trace_path`` writes one JSON object per line.
    """
    if prices is None:
        prices = PriceTable.from_dict(suite.defaults.get("prices"))
    now = clock or time.perf_counter
    report = RunReport(
        suite_name=suite.name,
        suite_version=suite.version,
        agent_name=agent_name,
        created_at=created_at,
        metadata=dict(metadata or {}),
    )
    trace_lines: list[str] = []
    for task in suite.tasks:
        outcome, trace = _run_task(agent, task, agent_name, prices, now)
        report.outcomes.append(outcome)
        trace_lines.append(json.dumps(trace, default=str, sort_keys=True))
    if trace_path is not None:
        path = Path(trace_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(trace_lines) + ("\n" if trace_lines else ""), encoding="utf-8")
    return report


def _run_task(
    agent: AgentFn,
    task: Task,
    agent_name: str,
    prices: PriceTable | None,
    now: Callable[[], float],
) -> tuple[TaskOutcome, dict[str, Any]]:
    started = now()
    error: str | None = None
    try:
        raw = agent(AgentInput.from_task(task))
        result = AgentResult.from_any(raw)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        result = AgentResult(output="")
    measured_ms = max(0.0, (now() - started) * 1000.0)
    if result.latency_ms is None:
        result.latency_ms = measured_ms
    cost, priced = _resolve_cost(result, prices)
    if result.cost_usd is None:
        result.cost_usd = cost

    if error is not None:
        grade_result = GradeResult(False, 0.0, str(task.grader.get("type", "")),
                                   f"agent raised {error}")
    else:
        grade_result = grade(task.grader, task, result)

    outcome = TaskOutcome(
        task_id=task.id,
        passed=grade_result.passed,
        score=grade_result.score,
        weight=task.weight,
        grader=grade_result.grader,
        reason=grade_result.reason,
        tags=list(task.tags),
        cost_usd=cost,
        priced=priced,
        latency_ms=float(result.latency_ms),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        error=error,
        grade_details=grade_result.details,
    )
    trace = {
        "task_id": task.id,
        "agent": agent_name,
        "prompt": task.prompt,
        "output": result.output,
        "tool_calls": [c.to_dict() for c in result.tool_calls],
        "trajectory": result.trajectory,
        "passed": grade_result.passed,
        "score": grade_result.score,
        "grader": grade_result.grader,
        "reason": grade_result.reason,
        "cost_usd": round(cost, 10),
        "priced": priced,
        "latency_ms": round(float(result.latency_ms), 3),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "error": error,
    }
    return outcome, trace


def read_traces(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]
