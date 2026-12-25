"""pass@k and pass^k: capability and reliability from repeated attempts.

One run gives one pass rate, and that number answers neither of the
two questions people actually ask of a sampled agent:

- Capability: if I let it try k times and keep any success, how often
  does it solve the task? That is pass@k, the probability that at
  least one of k attempts passes.
- Reliability: if I ship it and it runs k times in production, how
  often does it pass every time? That is pass^k, the probability that
  all k attempts pass.

An agent that passes a task once in five attempts has pass@5 of 1.0
on the observed attempts and pass^2 of 0.0. Both numbers are true.
Reporting only the first is how a lucky sample gets sold as a
reliable system, and reporting only a single-run pass rate hides the
difference entirely.

Given n attempts at a task with c passes, the estimators used here
are the standard combinatorial ones. Drawing k attempts without
replacement from the n observed ones:

    pass@k = 1 - C(n - c, k) / C(n, k)
    pass^k = C(c, k) / C(n, k)

These are unbiased for the corresponding probabilities under
independent attempts with a fixed per-task pass probability, and
they use every attempt instead of splitting n attempts into disjoint
groups of k and throwing the remainder away. They are computed as a
product of k fractions rather than with binomial coefficients, so
large n cannot overflow.

k larger than n is an error, never an extrapolation. Five attempts
say nothing direct about pass@10, and a harness that quietly
invents that number is doing the thing this package exists to stop.

Each task also carries a Wilson interval for its plain pass rate.
pass@k and pass^k are point estimates from n attempts, and n is
usually small: a task that passed all 5 attempts has pass^5 of 1.0
on the observed attempts, while its pass rate interval still starts
near 0.57 at 95% confidence. The interval keeps a handful of clean
attempts from reading as proof.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from .accounting import PriceTable
from .models import Suite
from .runner import RunReport, run_suite
from .stats import _check_confidence, wilson_interval


def _check_counts(attempts: int, passes: int, k: int) -> None:
    for name, value in (("attempts", attempts), ("passes", passes), ("k", k)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer, got {value!r}")
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    if not 0 <= passes <= attempts:
        raise ValueError(f"passes {passes} outside 0..{attempts}")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if k > attempts:
        raise ValueError(
            f"k={k} exceeds attempts n={attempts}; "
            "run more attempts instead of extrapolating")


def pass_at_k(attempts: int, passes: int, k: int) -> float:
    """Probability at least one of k attempts passes, from n attempts.

    ``attempts`` is n, ``passes`` is c, and 1 <= k <= n. With c = 0
    the result is 0 for every k; a task that never passed does not
    gain credit for being retried in the estimator.
    """
    _check_counts(attempts, passes, k)
    failures = attempts - passes
    if failures < k:
        return 1.0
    all_fail = 1.0
    for i in range(k):
        all_fail *= (failures - i) / (attempts - i)
    return 1.0 - all_fail


def pass_pow_k(attempts: int, passes: int, k: int) -> float:
    """Probability all k attempts pass, from n attempts (pass^k).

    ``attempts`` is n, ``passes`` is c, and 1 <= k <= n. With c < k
    the result is 0: the observed attempts already contain a draw of
    k that cannot all pass.
    """
    _check_counts(attempts, passes, k)
    if passes < k:
        return 0.0
    all_pass = 1.0
    for i in range(k):
        all_pass *= (passes - i) / (attempts - i)
    return all_pass


def _normalise_ks(ks: Iterable[int] | None, attempts: int) -> tuple[int, ...]:
    if ks is None:
        return (1,) if attempts == 1 else (1, attempts)
    values = tuple(ks)
    if not values:
        raise ValueError("ks must name at least one k")
    for k in values:
        _check_counts(attempts, 0, k)
    return tuple(sorted(set(values)))


@dataclass
class TaskSampling:
    """Repeated-attempt results for one task."""

    task_id: str
    attempts: int
    passes: int
    weight: float = 1.0
    tags: list[str] = field(default_factory=list)
    mean_score: float = 0.0
    mean_cost_usd: float = 0.0
    mean_latency_ms: float = 0.0
    pass_at: dict[int, float] = field(default_factory=dict)
    pass_pow: dict[int, float] = field(default_factory=dict)
    confidence: float = 0.95

    @property
    def pass_rate(self) -> float:
        return self.passes / self.attempts if self.attempts else 0.0

    @property
    def pass_rate_ci(self) -> tuple[float, float]:
        """Wilson interval for this task's pass rate over the attempts.

        With no attempts there is no evidence at all, so the interval
        is the whole range rather than a point at zero.
        """
        if self.attempts < 1:
            return (0.0, 1.0)
        return wilson_interval(self.passes, self.attempts, self.confidence)

    @property
    def solved(self) -> bool:
        """At least one observed attempt passed."""
        return self.passes > 0

    @property
    def reliable(self) -> bool:
        """Every observed attempt passed."""
        return self.passes == self.attempts

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "attempts": self.attempts,
            "passes": self.passes,
            "pass_rate": round(self.pass_rate, 6),
            "pass_rate_ci": [round(self.pass_rate_ci[0], 6),
                             round(self.pass_rate_ci[1], 6)],
            "weight": self.weight,
            "tags": self.tags,
            "mean_score": round(self.mean_score, 6),
            "mean_cost_usd": round(self.mean_cost_usd, 10),
            "mean_latency_ms": round(self.mean_latency_ms, 3),
            "pass_at_k": {str(k): round(v, 6)
                          for k, v in sorted(self.pass_at.items())},
            "pass_pow_k": {str(k): round(v, 6)
                           for k, v in sorted(self.pass_pow.items())},
        }


@dataclass
class SamplingSummary:
    """pass@k and pass^k aggregated over a suite's tasks.

    Aggregates are means over tasks, plain and weighted by task
    weight. ``total_cost_usd`` is the observed cost of every attempt
    that fed the estimate, so a pass@5 number never appears without
    the price of the five attempts behind it.
    """

    suite_name: str
    suite_version: str
    agent_name: str
    attempts: int
    ks: tuple[int, ...]
    tasks: list[TaskSampling] = field(default_factory=list)
    total_cost_usd: float = 0.0
    confidence: float = 0.95

    def _mean(self, values: list[float], weighted: bool) -> float:
        if not values:
            return 0.0
        if not weighted:
            return statistics.fmean(values)
        weights = [t.weight for t in self.tasks]
        total = sum(weights)
        if not total:
            return 0.0
        return sum(v * w for v, w in zip(values, weights)) / total

    def mean_pass_at(self, k: int, weighted: bool = False) -> float:
        return self._mean([t.pass_at[k] for t in self.tasks], weighted)

    def mean_pass_pow(self, k: int, weighted: bool = False) -> float:
        return self._mean([t.pass_pow[k] for t in self.tasks], weighted)

    @property
    def mean_pass_rate(self) -> float:
        return self._mean([t.pass_rate for t in self.tasks], False)

    @property
    def solved_tasks(self) -> list[str]:
        return [t.task_id for t in self.tasks if t.solved]

    @property
    def never_passed_tasks(self) -> list[str]:
        return [t.task_id for t in self.tasks if not t.solved]

    @property
    def always_passed_tasks(self) -> list[str]:
        return [t.task_id for t in self.tasks if t.reliable]

    @property
    def mean_cost_per_run_usd(self) -> float:
        return self.total_cost_usd / self.attempts if self.attempts else 0.0

    @property
    def cost_per_solved_task_usd(self) -> float | None:
        """Observed spend on all attempts per task solved at least once."""
        solved = len(self.solved_tasks)
        return self.total_cost_usd / solved if solved else None

    @property
    def widest_pass_rate_ci(self) -> tuple[str, float, float] | None:
        """The least pinned down task: (task_id, low, high) or None.

        Every task has the same attempt count, so the widest interval
        is the task whose observed rate sits closest to one half. It
        is the honest headline for how much the attempts actually
        prove, next to the pass@k point estimates.
        """
        if not self.tasks:
            return None
        task = max(self.tasks,
                   key=lambda t: t.pass_rate_ci[1] - t.pass_rate_ci[0])
        lo, hi = task.pass_rate_ci
        return (task.task_id, lo, hi)

    def to_dict(self) -> dict[str, Any]:
        widest = self.widest_pass_rate_ci
        return {
            "suite": self.suite_name,
            "suite_version": self.suite_version,
            "agent": self.agent_name,
            "attempts_per_task": self.attempts,
            "tasks": len(self.tasks),
            "ks": list(self.ks),
            "mean_pass_rate": round(self.mean_pass_rate, 6),
            "confidence": self.confidence,
            "widest_pass_rate_ci": (
                {"task_id": widest[0], "low": round(widest[1], 6),
                 "high": round(widest[2], 6)} if widest else None),
            "pass_at_k": {str(k): round(self.mean_pass_at(k), 6)
                          for k in self.ks},
            "pass_at_k_weighted": {
                str(k): round(self.mean_pass_at(k, weighted=True), 6)
                for k in self.ks},
            "pass_pow_k": {str(k): round(self.mean_pass_pow(k), 6)
                           for k in self.ks},
            "pass_pow_k_weighted": {
                str(k): round(self.mean_pass_pow(k, weighted=True), 6)
                for k in self.ks},
            "solved_tasks": self.solved_tasks,
            "never_passed_tasks": self.never_passed_tasks,
            "always_passed_tasks": self.always_passed_tasks,
            "total_cost_usd": round(self.total_cost_usd, 10),
            "mean_cost_per_run_usd": round(self.mean_cost_per_run_usd, 10),
            "cost_per_solved_task_usd": (
                round(self.cost_per_solved_task_usd, 10)
                if self.cost_per_solved_task_usd is not None else None),
            "per_task": [t.to_dict() for t in self.tasks],
        }

    def summary(self) -> str:
        lines = [
            f"{self.agent_name} on {self.suite_name} v{self.suite_version}: "
            f"{self.attempts} attempts per task, {len(self.tasks)} tasks",
            f"  mean pass rate {self.mean_pass_rate:.3f} "
            f"(solved at least once: {len(self.solved_tasks)}, "
            f"always passed: {len(self.always_passed_tasks)}, "
            f"never passed: {len(self.never_passed_tasks)})",
        ]
        for k in self.ks:
            lines.append(
                f"  k={k}: pass@{k} {self.mean_pass_at(k):.3f} "
                f"(weighted {self.mean_pass_at(k, weighted=True):.3f}), "
                f"pass^{k} {self.mean_pass_pow(k):.3f} "
                f"(weighted {self.mean_pass_pow(k, weighted=True):.3f})")
        widest = self.widest_pass_rate_ci
        if widest:
            lines.append(
                f"  widest per task pass rate interval: {widest[0]} "
                f"{widest[1]:.3f} to {widest[2]:.3f} "
                f"({self.confidence:.0%} Wilson, {self.attempts} attempts)")
        lines.append(
            f"  observed cost ${self.total_cost_usd:.4f} for all attempts "
            f"(${self.mean_cost_per_run_usd:.4f} per run)")
        if self.never_passed_tasks:
            lines.append(
                f"  never passed: {', '.join(self.never_passed_tasks)}")
        return "\n".join(lines)


@dataclass
class SamplingResult:
    """The reports behind a sampling summary, kept for audit."""

    reports: list[RunReport]
    summary: SamplingSummary


def _validate_reports(reports: Sequence[RunReport]) -> None:
    if not reports:
        raise ValueError("sampling summary needs at least one run")
    first = reports[0]
    if not first.outcomes:
        raise ValueError("runs contain no tasks")
    seen: set[str] = set()
    for outcome in first.outcomes:
        if outcome.task_id in seen:
            raise ValueError(f"duplicate task id in run: {outcome.task_id!r}")
        seen.add(outcome.task_id)
    for other in reports[1:]:
        if other.suite_name != first.suite_name:
            raise ValueError(
                f"suite mismatch: {first.suite_name!r} vs {other.suite_name!r}")
        if other.suite_version != first.suite_version:
            raise ValueError(
                f"suite version mismatch: v{first.suite_version} "
                f"vs v{other.suite_version}")
        ids = [o.task_id for o in other.outcomes]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate task id in run")
        if set(ids) != seen:
            only_first = sorted(seen - set(ids))
            only_other = sorted(set(ids) - seen)
            raise ValueError(
                f"task sets differ: only in first run {only_first}, "
                f"only in another run {only_other}")


def summarise_sampling(
    reports: Sequence[RunReport],
    ks: Iterable[int] | None = None,
    confidence: float = 0.95,
) -> SamplingSummary:
    """pass@k and pass^k from repeated runs of one suite.

    Each report is one attempt at every task, so the number of
    reports is n. All reports must be the same suite name, version,
    and task set; a mismatch is an error, never a silent partial
    summary. Default ks are 1 and n.
    """
    _check_confidence(confidence)
    reports = list(reports)
    _validate_reports(reports)
    attempts = len(reports)
    chosen = _normalise_ks(ks, attempts)
    first = reports[0]
    tasks: list[TaskSampling] = []
    for outcome in first.outcomes:
        seen = [r.outcome(outcome.task_id) for r in reports]
        present = [o for o in seen if o is not None]
        passes = sum(1 for o in present if o.passed)
        tasks.append(TaskSampling(
            task_id=outcome.task_id,
            attempts=attempts,
            passes=passes,
            weight=outcome.weight,
            tags=list(outcome.tags),
            mean_score=statistics.fmean([o.score for o in present]),
            mean_cost_usd=statistics.fmean([o.cost_usd for o in present]),
            mean_latency_ms=statistics.fmean([o.latency_ms for o in present]),
            pass_at={k: pass_at_k(attempts, passes, k) for k in chosen},
            pass_pow={k: pass_pow_k(attempts, passes, k) for k in chosen},
            confidence=confidence,
        ))
    return SamplingSummary(
        suite_name=first.suite_name,
        suite_version=first.suite_version,
        agent_name=first.agent_name,
        attempts=attempts,
        ks=chosen,
        tasks=tasks,
        total_cost_usd=sum(o.cost_usd for r in reports for o in r.outcomes),
        confidence=confidence,
    )


def run_sampling(
    agent: Callable[..., Any],
    suite: Suite,
    attempts: int,
    agent_name: str = "agent",
    ks: Iterable[int] | None = None,
    prices: PriceTable | None = None,
    created_at: str = "",
    confidence: float = 0.95,
) -> SamplingResult:
    """Run a suite ``attempts`` times and summarise pass@k / pass^k.

    Attempts run sequentially in suite order, like ``run_suite``.
    Every attempt is a full run with its own report, returned in the
    result, so any number in the summary can be traced back to the
    runs behind it. Cost scales with attempts; the summary reports
    the observed total.
    """
    if isinstance(attempts, bool) or not isinstance(attempts, int):
        raise ValueError(f"attempts must be an integer, got {attempts!r}")
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    # Checked before any attempt runs: a bad confidence value should
    # not be discovered after paying for every attempt.
    _check_confidence(confidence)
    chosen = _normalise_ks(ks, attempts)
    reports = [
        run_suite(
            agent, suite, agent_name=agent_name, prices=prices,
            created_at=created_at,
            metadata={"attempt": i + 1, "attempts": attempts})
        for i in range(attempts)
    ]
    return SamplingResult(
        reports=reports,
        summary=summarise_sampling(reports, ks=chosen,
                                   confidence=confidence))
