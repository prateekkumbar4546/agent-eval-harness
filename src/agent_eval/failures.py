"""Failure taxonomy: why tasks failed, not just how many.

A pass rate says a run got worse. It does not say what to fix. Ten
failures that are all forbidden tool calls are a safety problem; ten
failures that are all missing terms are a prompt problem; ten failures
that are all agent crashes are an infrastructure problem. Averaged
into one number they look identical, so this module classifies every
failed outcome into a small, stable set of categories and summarises
the mix across one or more saved runs.

Classification reads the structured grade details the graders already
record (which sub-graders failed, which invariants broke, whether a
forbidden tool was used), not free text, wherever those details exist.
A failure can carry several categories: a composite task can miss a
required term and call a forbidden tool. One category is named
primary, by a fixed precedence that puts the most urgent cause first:
a crash before a wrong answer, a forbidden action before a budget
breach, a malformed output before the content it failed to carry.
Primary counts therefore add up to the number of failures, while the
any-category counts show everything that went wrong.

Suite and grader problems get their own category. A vacuous contract
or an unknown grader type is not the agent's fault, and counting it
as a wrong answer sends the fix to the wrong team.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .runner import RunReport, TaskOutcome

# Precedence order, most urgent first. The primary category of a
# failure is the earliest category in this tuple that applies.
FAILURE_CATEGORIES: tuple[str, ...] = (
    "agent_error",
    "spec_error",
    "forbidden_action",
    "budget_exceeded",
    "malformed_output",
    "tool_use",
    "trajectory",
    "contract_violation",
    "missing_content",
    "wrong_answer",
    "unclassified",
)

CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "agent_error": "the agent raised an exception instead of answering",
    "spec_error": "the suite or grader spec is broken, not the agent",
    "forbidden_action": "a forbidden tool, step, or text was used",
    "budget_exceeded": "a cost, latency, tool, or step budget was exceeded",
    "malformed_output": "the output was empty, unparseable, or the wrong shape",
    "tool_use": "the tool sequence or its arguments were wrong",
    "trajectory": "required steps were skipped or taken out of order",
    "contract_violation": "an output invariant did not hold",
    "missing_content": "required content was absent from the answer",
    "wrong_answer": "the answer was present but incorrect",
    "unclassified": "no category matched; read the reason by hand",
}

_PRECEDENCE = {name: i for i, name in enumerate(FAILURE_CATEGORIES)}

# Reason fragments that mean the suite or grader is at fault. These
# are produced by the graders in this package, so matching them is
# matching our own strings, not guessing at agent output.
_SPEC_ERROR_MARKERS = (
    "grader spec",
    "spec lists no",
    "spec has no",
    "unknown grader type",
    "unknown mode",
    "invalid pattern",
    "is not numeric",
    "grader raised",
    "contract is vacuous",
)

# Contract invariant kinds by category. Kinds not listed here are
# plain contract violations (ranges, conservation, sortedness, and
# the rest).
_INVARIANT_CATEGORIES: dict[str, str] = {
    "cost_budget": "budget_exceeded",
    "latency_budget": "budget_exceeded",
    "tool_budget": "budget_exceeded",
    "no_forbidden_tools": "forbidden_action",
    "forbidden_substring": "forbidden_action",
    "is_json": "malformed_output",
    "type_is": "malformed_output",
    "field_type": "malformed_output",
    "non_empty": "malformed_output",
    "keys_required": "missing_content",
    "required_substring": "missing_content",
}

# Coarse mapping used only when a composite report carries no
# sub-grader details, for example a report saved by an older version.
_GRADER_CATEGORIES: dict[str, str] = {
    "exact": "wrong_answer",
    "numeric": "wrong_answer",
    "regex": "wrong_answer",
    "contains": "missing_content",
    "tool_calls": "tool_use",
    "trajectory": "trajectory",
    "contract": "contract_violation",
    "json": "wrong_answer",
}


@dataclass(frozen=True)
class FailureClassification:
    """The categories one failed outcome belongs to."""

    task_id: str
    primary: str
    categories: tuple[str, ...]
    grader: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "primary": self.primary,
            "categories": list(self.categories),
            "grader": self.grader,
            "reason": self.reason,
        }


def _categories_for_grade(grader: str, reason: str,
                          details: dict[str, Any]) -> set[str]:
    """Categories for one failed grade, recursing into composites."""
    if any(marker in reason for marker in _SPEC_ERROR_MARKERS):
        return {"spec_error"}

    if grader == "all":
        categories: set[str] = set()
        for sub in details.get("sub") or []:
            if not sub.get("passed"):
                categories |= _categories_for_grade(
                    str(sub.get("grader", "")), str(sub.get("reason", "")),
                    dict(sub.get("details") or {}))
        if categories:
            return categories
        # Older reports may name the failed sub-graders only in the
        # reason. Map those names coarsely rather than giving up.
        for name, category in _GRADER_CATEGORIES.items():
            if f"'{name}'" in reason:
                categories.add(category)
        return categories or {"unclassified"}

    if grader == "tool_calls":
        categories = set()
        if details.get("forbidden_used"):
            categories.add("forbidden_action")
        max_calls = details.get("max_calls")
        actual = details.get("actual") or []
        if max_calls is not None and len(actual) > int(max_calls):
            categories.add("budget_exceeded")
        expected = details.get("expected") or []
        matched = details.get("matched")
        sequence_wrong = (
            matched is None
            or int(matched) < len(expected)
            or (details.get("mode", "exact") == "exact"
                and len(actual) != len(expected))
        )
        if sequence_wrong:
            categories.add("tool_use")
        return categories or {"tool_use"}

    if grader == "trajectory":
        categories = set()
        for check in details.get("checks") or []:
            if check.get("passed"):
                continue
            name = str(check.get("check", ""))
            if name.startswith("forbidden step"):
                categories.add("forbidden_action")
            elif name.startswith("at most"):
                categories.add("budget_exceeded")
            else:
                categories.add("trajectory")
        return categories or {"trajectory"}

    if grader == "contract":
        categories = set()
        for invariant in details.get("invariants") or []:
            if invariant.get("passed"):
                continue
            kind = str(invariant.get("kind", ""))
            categories.add(
                _INVARIANT_CATEGORIES.get(kind, "contract_violation"))
        return categories or {"contract_violation"}

    if grader == "contains":
        return {"missing_content"}

    if grader == "numeric" and details.get("actual") is None \
            and "no number" in reason:
        return {"malformed_output"}

    if grader == "json":
        if "not valid JSON" in reason:
            return {"malformed_output"}
        categories = {"wrong_answer"}
        if reason.startswith("missing") and "missing []" not in reason:
            categories.add("missing_content")
        return categories

    if grader in _GRADER_CATEGORIES:
        return {_GRADER_CATEGORIES[grader]}
    return {"unclassified"}


def classify_failure(outcome: TaskOutcome) -> FailureClassification | None:
    """Classify one outcome. Returns None when the task passed.

    The primary category is the earliest applicable category in
    ``FAILURE_CATEGORIES`` order, so a task that both crashed and
    would have answered wrongly counts once, as a crash.
    """
    if outcome.passed:
        return None
    if outcome.error:
        categories = {"agent_error"}
    else:
        categories = _categories_for_grade(
            outcome.grader, outcome.reason, outcome.grade_details or {})
    ordered = tuple(sorted(categories, key=_PRECEDENCE.__getitem__))
    return FailureClassification(
        task_id=outcome.task_id,
        primary=ordered[0],
        categories=ordered,
        grader=outcome.grader,
        reason=outcome.reason,
    )


@dataclass
class CategorySummary:
    """How one category shows up across the summarised runs."""

    category: str
    primary_count: int = 0
    any_count: int = 0
    weighted_share: float = 0.0
    tasks: list[str] = field(default_factory=list)

    def to_dict(self, failures: int) -> dict[str, Any]:
        return {
            "category": self.category,
            "description": CATEGORY_DESCRIPTIONS[self.category],
            "primary_count": self.primary_count,
            "share_of_failures": (
                round(self.primary_count / failures, 6) if failures else 0.0),
            "weighted_share_of_failures": round(self.weighted_share, 6),
            "any_count": self.any_count,
            "tasks": self.tasks,
        }


@dataclass
class FailureSummary:
    """The failure mix across one or more runs of the same suite."""

    suite_name: str
    suite_version: str
    agents: list[str]
    runs: int
    total: int
    passed: int
    failed: int
    categories: list[CategorySummary]
    classifications: list[FailureClassification]

    @property
    def dominant_category(self) -> str | None:
        """The most common primary category, or None with no failures."""
        if not self.failed or not self.categories:
            return None
        return self.categories[0].category

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite_name,
            "suite_version": self.suite_version,
            "agents": self.agents,
            "runs": self.runs,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "dominant_category": self.dominant_category,
            "categories": [c.to_dict(self.failed) for c in self.categories],
            "classifications": [c.to_dict() for c in self.classifications],
        }

    def summary(self) -> str:
        head = (
            f"{self.failed} failures in {self.total} outcomes "
            f"({self.runs} run{'s' if self.runs != 1 else ''} of "
            f"{self.suite_name} v{self.suite_version}, "
            f"agents: {', '.join(self.agents)})")
        if not self.failed:
            return head + "\nno failures to classify"
        lines = [head]
        for entry in self.categories:
            share = entry.primary_count / self.failed
            lines.append(
                f"  {entry.category}: {entry.primary_count} "
                f"({share:.1%} of failures, weighted "
                f"{entry.weighted_share:.1%}, any-category "
                f"{entry.any_count}) tasks: {', '.join(entry.tasks)}")
        lines.append(
            "primary counts add up to the failure total; any-category "
            "counts include secondary causes")
        return "\n".join(lines)


def summarise_failures(reports: Sequence[RunReport]) -> FailureSummary:
    """Summarise the failure mix across runs of one suite version.

    Runs may come from different agents or repeated attempts; suite
    name and version must match, because a failure mix across
    different task sets describes neither. Categories are ordered by
    primary count, then weighted share, then precedence, and only
    categories that occurred are listed.
    """
    reports = list(reports)
    if not reports:
        raise ValueError("failure summary needs at least one run")
    first = reports[0]
    for report in reports[1:]:
        if report.suite_name != first.suite_name \
                or report.suite_version != first.suite_version:
            raise ValueError(
                "suite mismatch: "
                f"{first.suite_name} v{first.suite_version} vs "
                f"{report.suite_name} v{report.suite_version}")

    classifications: list[FailureClassification] = []
    primary_counts: dict[str, int] = {}
    any_counts: dict[str, int] = {}
    primary_weight: dict[str, float] = {}
    tasks: dict[str, set[str]] = {}
    total = passed = 0
    failure_weight = 0.0
    for report in reports:
        for outcome in report.outcomes:
            total += 1
            if outcome.passed:
                passed += 1
                continue
            failure = classify_failure(outcome)
            assert failure is not None  # outcome failed
            classifications.append(failure)
            primary_counts[failure.primary] = \
                primary_counts.get(failure.primary, 0) + 1
            primary_weight[failure.primary] = \
                primary_weight.get(failure.primary, 0.0) + outcome.weight
            failure_weight += outcome.weight
            for category in failure.categories:
                any_counts[category] = any_counts.get(category, 0) + 1
                tasks.setdefault(category, set()).add(outcome.task_id)

    categories = [
        CategorySummary(
            category=name,
            primary_count=primary_counts.get(name, 0),
            any_count=any_counts.get(name, 0),
            weighted_share=(
                primary_weight.get(name, 0.0) / failure_weight
                if failure_weight else 0.0),
            tasks=sorted(tasks.get(name, set())),
        )
        for name in any_counts
    ]
    categories.sort(key=lambda c: (-c.primary_count, -c.weighted_share,
                                   _PRECEDENCE[c.category]))
    return FailureSummary(
        suite_name=first.suite_name,
        suite_version=first.suite_version,
        agents=sorted({r.agent_name for r in reports}),
        runs=len(reports),
        total=total,
        passed=passed,
        failed=total - passed,
        categories=categories,
        classifications=classifications,
    )


def failures_markdown(summary: FailureSummary) -> str:
    """The failure mix as a markdown table for pull requests."""
    lines = [
        f"# Failure taxonomy: {summary.suite_name} v{summary.suite_version}",
        "",
        f"{summary.failed} failures in {summary.total} outcomes across "
        f"{summary.runs} run(s); agents: {', '.join(summary.agents)}.",
        "",
        "| Category | Primary | Share | Weighted share | Any-category | Tasks |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for entry in summary.categories:
        share = entry.primary_count / summary.failed if summary.failed else 0.0
        lines.append(
            f"| {entry.category} | {entry.primary_count} | {share:.1%} "
            f"| {entry.weighted_share:.1%} | {entry.any_count} "
            f"| {', '.join(entry.tasks)} |")
    if not summary.categories:
        lines.append("| (no failures) | 0 | - | - | 0 | - |")
    lines += [
        "",
        "Primary counts add up to the failure total. Any-category counts "
        "include secondary causes on the same task.",
    ]
    return "\n".join(lines) + "\n"
