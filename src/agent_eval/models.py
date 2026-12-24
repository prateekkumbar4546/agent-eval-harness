"""Core data types for the harness.

A suite is a list of tasks. An agent receives an ``AgentInput`` (never the
expected answer or the grader spec) and returns an ``AgentResult``. Graders
turn that result into a ``GradeResult``. Everything serialises to plain
dicts so reports and traces stay readable without this package installed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Task:
    """One eval task inside a suite."""

    id: str
    prompt: str
    grader: dict[str, Any]
    input: Any = None
    expected: Any = None
    tags: list[str] = field(default_factory=list)
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        if not isinstance(data, dict):
            raise ValueError("task must be an object")
        unknown = set(data) - {
            "id", "prompt", "grader", "input", "expected",
            "tags", "weight", "metadata",
        }
        if unknown:
            raise ValueError(f"task has unknown fields: {sorted(unknown)}")
        return cls(
            id=data.get("id", ""),
            prompt=data.get("prompt", ""),
            grader=data.get("grader") or {},
            input=data.get("input"),
            expected=data.get("expected"),
            tags=list(data.get("tags") or []),
            weight=float(data.get("weight", 1.0)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class Suite:
    """A named, versioned set of tasks."""

    name: str
    tasks: list[Task]
    version: str = "1"
    description: str = ""
    defaults: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "defaults": self.defaults,
            "tasks": [t.to_dict() for t in self.tasks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Suite":
        if not isinstance(data, dict):
            raise ValueError("suite must be an object")
        unknown = set(data) - {"name", "version", "description", "defaults", "tasks"}
        if unknown:
            raise ValueError(f"suite has unknown fields: {sorted(unknown)}")
        raw_tasks = data.get("tasks")
        if not isinstance(raw_tasks, list):
            raise ValueError("suite tasks must be a list")
        return cls(
            name=data.get("name", ""),
            version=str(data.get("version", "1")),
            description=data.get("description", ""),
            defaults=dict(data.get("defaults") or {}),
            tasks=[Task.from_dict(t) for t in raw_tasks],
        )

    def task_ids(self) -> list[str]:
        return [t.id for t in self.tasks]

    def get(self, task_id: str) -> Task:
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise KeyError(task_id)


@dataclass(frozen=True)
class AgentInput:
    """What an agent is allowed to see. No expected answer, no grader."""

    task_id: str
    prompt: str
    input: Any = None
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_task(cls, task: Task) -> "AgentInput":
        return cls(
            task_id=task.id,
            prompt=task.prompt,
            input=task.input,
            tags=tuple(task.tags),
            metadata=dict(task.metadata),
        )


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "args": self.args}

    @classmethod
    def from_any(cls, value: Any) -> "ToolCall":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(name=value)
        if isinstance(value, dict):
            name = value.get("name") or value.get("tool") or ""
            args = value.get("args") or value.get("arguments") or {}
            if not isinstance(args, dict):
                args = {"value": args}
            return cls(name=str(name), args=dict(args))
        raise ValueError(f"cannot read tool call from {type(value).__name__}")


@dataclass
class AgentResult:
    """What an agent returns for one task.

    ``cost_usd`` and ``latency_ms`` may be reported by the agent (for
    example from a provider bill). When latency is omitted the runner
    measures wall time. When cost is omitted it is derived from token
    counts and a price table if one is supplied, else counted as zero
    and flagged as unpriced in the report.
    """

    output: Any = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": self.output,
            "tool_calls": [c.to_dict() for c in self.tool_calls],
            "trajectory": self.trajectory,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "metadata": self.metadata,
        }

    @classmethod
    def from_any(cls, value: Any) -> "AgentResult":
        """Accept a plain string, a dict, or an AgentResult."""
        if isinstance(value, cls):
            return value
        if value is None:
            return cls(output="")
        if isinstance(value, (str, int, float, bool, list)):
            return cls(output=value)
        if isinstance(value, dict):
            return cls(
                output=value.get("output", value.get("answer", "")),
                tool_calls=[ToolCall.from_any(c) for c in value.get("tool_calls") or []],
                trajectory=list(value.get("trajectory") or value.get("steps") or []),
                input_tokens=int(value.get("input_tokens") or 0),
                output_tokens=int(value.get("output_tokens") or 0),
                cost_usd=value.get("cost_usd"),
                latency_ms=value.get("latency_ms"),
                metadata=dict(value.get("metadata") or {}),
            )
        raise ValueError(f"cannot read agent result from {type(value).__name__}")

    def output_text(self) -> str:
        if isinstance(self.output, str):
            return self.output
        if self.output is None:
            return ""
        return str(self.output)


@dataclass
class GradeResult:
    passed: bool
    score: float
    grader: str
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.score = max(0.0, min(1.0, float(self.score)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GradeResult":
        return cls(
            passed=bool(data.get("passed")),
            score=float(data.get("score", 0.0)),
            grader=str(data.get("grader", "")),
            reason=str(data.get("reason", "")),
            details=dict(data.get("details") or {}),
        )
