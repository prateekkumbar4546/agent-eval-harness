"""Loading and validating task suites.

Suites are JSON files. JSON is used on purpose: it parses with the
standard library, diffs cleanly in review, and every field below maps
one to one onto the dataclasses in ``models``. A suite that fails
validation is rejected with every problem listed at once, so fixing a
suite is one edit pass, not ten runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contracts import INVARIANT_KINDS
from .graders import GRADERS, canonical_grader
from .models import Suite, Task


class SuiteError(ValueError):
    """Raised when a suite file cannot be loaded or fails validation."""


def validate_suite(suite: Suite) -> list[str]:
    """Return every validation problem found, empty list when clean."""
    problems: list[str] = []
    if not suite.name or not str(suite.name).strip():
        problems.append("suite name is empty")
    if not suite.tasks:
        problems.append("suite has no tasks")
    seen: set[str] = set()
    for task in suite.tasks:
        problems.extend(_validate_task(task, seen))
    return problems


def _validate_task(task: Task, seen: set[str]) -> list[str]:
    problems: list[str] = []
    label = task.id or "<missing id>"
    if not task.id or not str(task.id).strip():
        problems.append("task with missing id")
    elif task.id in seen:
        problems.append(f"duplicate task id {task.id!r}")
    seen.add(task.id)
    if not task.prompt or not str(task.prompt).strip():
        problems.append(f"task {label}: prompt is empty")
    if not isinstance(task.weight, (int, float)) or task.weight <= 0:
        problems.append(f"task {label}: weight must be positive")
    if not all(isinstance(t, str) and t for t in task.tags):
        problems.append(f"task {label}: tags must be non-empty strings")
    if not isinstance(task.grader, dict) or not task.grader:
        problems.append(f"task {label}: grader spec is missing")
        return problems
    problems.extend(_validate_grader(task.grader, label))
    return problems


def _validate_grader(spec: dict[str, Any], label: str) -> list[str]:
    problems: list[str] = []
    name = canonical_grader(str(spec.get("type", "")))
    if name not in GRADERS:
        return [f"task {label}: unknown grader type {spec.get('type')!r}"]
    if name == "regex" and not (spec.get("pattern") or spec.get("expected")):
        problems.append(f"task {label}: regex grader needs a pattern")
    if name == "contract":
        invariants = spec.get("invariants") or []
        if not invariants:
            problems.append(f"task {label}: contract grader needs invariants")
        for inv in invariants:
            if not isinstance(inv, dict) or inv.get("kind") not in INVARIANT_KINDS:
                problems.append(
                    f"task {label}: unknown invariant kind "
                    f"{(inv or {}).get('kind')!r}" if isinstance(inv, dict)
                    else f"task {label}: invariant must be an object"
                )
    if name == "all":
        subs = spec.get("graders") or []
        if not subs:
            problems.append(f"task {label}: composite grader needs sub-graders")
        for sub in subs:
            if isinstance(sub, dict):
                problems.extend(_validate_grader(sub, label))
            else:
                problems.append(f"task {label}: sub-grader must be an object")
    if name == "tool_calls":
        sequence = spec.get("sequence", spec.get("expected"))
        if sequence is not None and not isinstance(sequence, list):
            problems.append(f"task {label}: tool sequence must be a list")
        if spec.get("mode") not in (None, "exact", "subsequence", "set"):
            problems.append(f"task {label}: unknown tool_calls mode {spec.get('mode')!r}")
    if name == "numeric":
        for key in ("tolerance", "abs_tolerance", "rel_tolerance"):
            if key in spec and float(spec[key]) < 0:
                problems.append(f"task {label}: {key} must not be negative")
    return problems


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SuiteError(f"cannot read suite {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SuiteError(f"suite {path} is not valid JSON: {exc}") from exc
    return suite_from_dict(data, source=str(path))


def suite_from_dict(data: dict[str, Any], source: str = "<dict>") -> Suite:
    try:
        suite = Suite.from_dict(data)
    except (ValueError, TypeError) as exc:
        raise SuiteError(f"invalid suite {source}: {exc}") from exc
    problems = validate_suite(suite)
    if problems:
        raise SuiteError(
            f"invalid suite {source}:\n" + "\n".join(f"- {p}" for p in problems))
    return suite


def save_suite(suite: Suite, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(suite.to_dict(), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
