"""Suite hygiene audit: defects in the eval itself, before any run.

A pass rate is only as honest as the suite behind it. This audit looks
for the quiet ways a suite inflates or corrupts its own score:

- duplicate tasks, which double-count one question and shrink the
  effective suite while the headline still says N tasks;
- contradictory labels, the same prompt graded against two different
  expected answers, so a deterministic agent cannot pass both;
- near-duplicate prompts, which measure one skill several times and
  narrow what the score generalises to;
- leaked answers, where the expected answer already sits in the
  prompt and the task tests copying, not capability;
- weight concentration, where one task carries so much weight that
  the weighted score is mostly that task.

Findings carry a severity. Contradictions and leaks are errors: the
score they produce is wrong, not merely noisy. Duplicates, near
duplicates, and concentration are warnings: sometimes deliberate,
always worth naming. The audit never rewrites the suite; it reports.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .models import Suite, Task

_TOKEN = re.compile(r"[a-z0-9]+")
# Expected answers shorter than this appear in prompts by accident too
# often to call it a leak ("yes", "no", "4").
_MIN_LEAK_CHARS = 4
# One task above this share of total weight dominates the score.
_MAX_WEIGHT_SHARE = 0.5


@dataclass
class HygieneFinding:
    kind: str
    severity: str  # "error" or "warning"
    task_ids: list[str]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "task_ids": list(self.task_ids),
            "detail": self.detail,
        }


@dataclass
class HygieneReport:
    suite_name: str
    suite_version: str
    task_count: int
    effective_tasks: float
    findings: list[HygieneFinding] = field(default_factory=list)

    @property
    def errors(self) -> list[HygieneFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[HygieneFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "suite_version": self.suite_version,
            "task_count": self.task_count,
            "effective_tasks": self.effective_tasks,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "findings": [f.to_dict() for f in self.findings],
        }


def _normalise(text: str) -> str:
    return " ".join(_TOKEN.findall(str(text).lower()))


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(str(text).lower()))


def _expected_values(task: Task) -> list[str]:
    """String expected answers a leak or contradiction check can use."""
    values: list[str] = []
    if isinstance(task.expected, str):
        values.append(task.expected)
    grader = task.grader or {}
    for key in ("expected", "contains"):
        value = grader.get(key)
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, list):
            values.extend(v for v in value if isinstance(v, str))
    # De-duplicate, keep order.
    return list(dict.fromkeys(values))


def _grader_signature(task: Task) -> str:
    return json.dumps(task.grader, sort_keys=True, default=str)


def audit_suite(suite: Suite, near_threshold: float = 0.85) -> HygieneReport:
    """Audit one suite for duplicate, contradictory, leaked, and
    weight-concentrated tasks. ``near_threshold`` is the token-set
    Jaccard similarity at or above which two prompts count as near
    duplicates; it must sit in (0, 1]."""
    if not 0 < near_threshold <= 1:
        raise ValueError("near_threshold must be in (0, 1]")
    tasks = list(suite.tasks)
    findings: list[HygieneFinding] = []

    normalised = [_normalise(t.prompt) for t in tasks]
    token_sets = [_tokens(t.prompt) for t in tasks]

    for i, first in enumerate(tasks):
        for j in range(i + 1, len(tasks)):
            second = tasks[j]
            if normalised[i] and normalised[i] == normalised[j]:
                if _grader_signature(first) == _grader_signature(second):
                    findings.append(HygieneFinding(
                        kind="duplicate_task",
                        severity="warning",
                        task_ids=[first.id, second.id],
                        detail="same prompt and grader; this question is "
                               "counted twice in every pass rate",
                    ))
                else:
                    first_expected = {_normalise(v) for v in
                                      _expected_values(first)}
                    second_expected = {_normalise(v) for v in
                                       _expected_values(second)}
                    if (first_expected and second_expected
                            and first_expected.isdisjoint(second_expected)):
                        findings.append(HygieneFinding(
                            kind="contradictory_labels",
                            severity="error",
                            task_ids=[first.id, second.id],
                            detail="same prompt graded against different "
                                   f"expected answers "
                                   f"({sorted(first_expected)} vs "
                                   f"{sorted(second_expected)}); a "
                                   "deterministic agent cannot pass both",
                        ))
                    else:
                        # Same prompt, complementary graders (a JSON
                        # shape check beside a contract check, say).
                        # Both can pass at once, so this is a warning
                        # about double counting, not a contradiction.
                        findings.append(HygieneFinding(
                            kind="same_prompt_different_grader",
                            severity="warning",
                            task_ids=[first.id, second.id],
                            detail="same prompt graded two different "
                                   "ways; deliberate multi-grader "
                                   "coverage still counts one prompt "
                                   "twice",
                        ))
                continue
            union = token_sets[i] | token_sets[j]
            if not union:
                continue
            similarity = len(token_sets[i] & token_sets[j]) / len(union)
            if similarity >= near_threshold:
                findings.append(HygieneFinding(
                    kind="near_duplicate",
                    severity="warning",
                    task_ids=[first.id, second.id],
                    detail=f"prompt token similarity {similarity:.2f}; "
                           "these tasks mostly measure the same thing",
                ))

    for task in tasks:
        prompt_norm = f" {_normalise(task.prompt)} "
        for expected in _expected_values(task):
            needle = _normalise(expected)
            if len(needle.replace(" ", "")) < _MIN_LEAK_CHARS:
                continue
            # A classification prompt that lists its label options
            # ("positive or negative") names the answer without
            # giving it away; that is not a leak.
            if (f" {needle} or " in prompt_norm
                    or f" or {needle} " in prompt_norm):
                continue
            if f" {needle} " in prompt_norm:
                findings.append(HygieneFinding(
                    kind="leaked_answer",
                    severity="error",
                    task_ids=[task.id],
                    detail=f"expected answer {expected!r} already "
                           "appears in the prompt; the task tests "
                           "copying, not capability",
                ))
                break

    total_weight = sum(t.weight for t in tasks)
    if total_weight > 0:
        shares = [(t.weight / total_weight) for t in tasks]
        effective = 1.0 / sum(s * s for s in shares)
        for task, share in zip(tasks, shares):
            if share > _MAX_WEIGHT_SHARE and len(tasks) > 1:
                findings.append(HygieneFinding(
                    kind="weight_concentration",
                    severity="warning",
                    task_ids=[task.id],
                    detail=f"task carries {share:.0%} of total weight; "
                           "the weighted score is mostly this task",
                ))
    else:
        effective = float(len(tasks))

    return HygieneReport(
        suite_name=suite.name,
        suite_version=str(suite.version),
        task_count=len(tasks),
        effective_tasks=effective,
        findings=findings,
    )


def hygiene_markdown(report: HygieneReport) -> str:
    lines = [
        f"# Suite hygiene: {report.suite_name} v{report.suite_version}",
        "",
        f"{report.task_count} tasks, effective tasks "
        f"{report.effective_tasks:.2f} after weight concentration, "
        f"{len(report.errors)} errors, {len(report.warnings)} warnings.",
        "",
    ]
    if not report.findings:
        lines.append("No duplicate, contradictory, near-duplicate, "
                     "leaked-answer, or weight-concentration findings.")
    for finding in report.findings:
        lines.append(
            f"- [{finding.severity}] {finding.kind} "
            f"({', '.join(finding.task_ids)}): {finding.detail}")
    return "\n".join(lines) + "\n"
