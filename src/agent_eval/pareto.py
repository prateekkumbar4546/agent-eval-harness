"""Pareto frontier: quality against cost and latency, together.

A leaderboard ranks by one number and hides the trade. The run at the
top may cost fifty times the runner-up for two points of score, and a
cheaper, slightly weaker run may be the right production choice. The
opposite error is just as common: paying more for a run that is worse
on every axis at once. Neither fact is visible in a single ranking.

This module compares saved runs of the same suite on three objectives
at once: quality (weighted score by default, pass rate or mean score
on request) to maximise, total cost to minimise, and latency (p95 by
default, p50 or mean on request) to minimise.

- A run dominates another when it is at least as good on all three
  objectives and strictly better on at least one. Dominated runs are
  never the right choice on these numbers: something else is better
  or equal everywhere and better somewhere. Identical twins dominate
  neither each other nor themselves; both stay on the frontier,
  because the numbers given cannot separate them.
- The frontier is the set of runs nothing dominates. Everything on it
  is a real trade: giving up quality buys cost or speed, or paying
  more buys quality. Runs off it are peeled into layers by repeated
  non-dominated sorting, so a run dominated only by frontier runs is
  layer 2, and the depth says how far from defensible it sits.
- Adjacent frontier runs, ordered by cost, carry their tradeoffs:
  quality gained, cost and latency paid, and the incremental cost per
  unit of quality when quality actually rose. A step that buys speed
  instead of quality says so in its deltas rather than hiding behind
  a ratio.
- Selection under constraints (a cost ceiling, a latency ceiling, a
  quality floor) filters first and ranks second, so a budget question
  gets a budget answer instead of a leaderboard position.
- Optional epsilon tolerances treat small differences as ties: a
  quality epsilon in score points, cost and latency epsilons as
  fractions. With tolerances set, a run can dominate while being a
  little worse on one axis, provided it is clearly better on another.
  That is a stated judgement about what differences matter, so the
  summary names the tolerances whenever they are nonzero.

Limits, stated plainly. The frontier is only as honest as its three
inputs. One run per system is one sample, so a frontier built on
single runs inherits their noise; repeated runs belong in the
repeatability analysis, and a quality gap inside the noise should be
read with an epsilon, not as a verdict. Cost is total cost over the
suite, which is comparable only because the suite, version, task set,
and task weights must match across runs; unpriced tasks make a cost
figure a floor rather than a total, and the summary warns instead of
pretending otherwise. The closest-to-ideal pick normalises each
objective across the compared runs (log scale for cost and latency
when every value is positive, because ratios are how those axes are
felt), so it is relative to the field supplied, not an absolute
standard. Adding a new run can move it. Nothing here knows about
objectives the reports do not carry, such as safety or style; a
dominated run may still be the right choice for a reason outside
these three numbers, and then the reason should be written down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from .runner import RunReport

QUALITY_METRICS = ("weighted_score", "pass_rate", "mean_score")
LATENCY_METRICS = ("p95", "p50", "mean")


@dataclass
class ParetoEntry:
    """One run placed on the quality, cost, latency axes."""

    name: str
    quality: float
    pass_rate: float
    weighted_score: float
    mean_score: float
    passed: int
    total: int
    total_cost_usd: float
    cost_per_task_usd: float
    cost_per_passed_usd: float | None
    latency_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_mean_ms: float
    unpriced_tasks: int
    frontier: bool = False
    layer: int = 0
    dominated_by: list[str] = field(default_factory=list)
    dominates: list[str] = field(default_factory=list)
    ideal_distance: float = 0.0

    @property
    def dominated(self) -> bool:
        return not self.frontier

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "quality": round(self.quality, 6),
            "pass_rate": round(self.pass_rate, 6),
            "weighted_score": round(self.weighted_score, 6),
            "mean_score": round(self.mean_score, 6),
            "passed": self.passed,
            "total": self.total,
            "total_cost_usd": round(self.total_cost_usd, 10),
            "cost_per_task_usd": round(self.cost_per_task_usd, 10),
            "cost_per_passed_usd": (
                round(self.cost_per_passed_usd, 10)
                if self.cost_per_passed_usd is not None else None),
            "latency_ms": round(self.latency_ms, 3),
            "latency_p50_ms": round(self.latency_p50_ms, 3),
            "latency_p95_ms": round(self.latency_p95_ms, 3),
            "latency_mean_ms": round(self.latency_mean_ms, 3),
            "unpriced_tasks": self.unpriced_tasks,
            "frontier": self.frontier,
            "layer": self.layer,
            "dominated_by": list(self.dominated_by),
            "dominates": list(self.dominates),
            "ideal_distance": round(self.ideal_distance, 6),
        }


@dataclass(frozen=True)
class ParetoTradeoff:
    """The step between two adjacent frontier runs, ordered by cost."""

    from_name: str
    to_name: str
    quality_delta: float
    cost_delta_usd: float
    cost_ratio: float | None
    latency_delta_ms: float
    cost_per_quality: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "from": self.from_name,
            "to": self.to_name,
            "quality_delta": round(self.quality_delta, 6),
            "cost_delta_usd": round(self.cost_delta_usd, 10),
            "cost_ratio": (round(self.cost_ratio, 6)
                           if self.cost_ratio is not None else None),
            "latency_delta_ms": round(self.latency_delta_ms, 3),
            "cost_per_quality": (
                round(self.cost_per_quality, 10)
                if self.cost_per_quality is not None else None),
        }


@dataclass
class ParetoSummary:
    suite_name: str
    suite_version: str
    tasks: int
    quality_metric: str
    latency_metric: str
    entries: list[ParetoEntry]
    tradeoffs: list[ParetoTradeoff] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    quality_epsilon: float = 0.0
    cost_epsilon_frac: float = 0.0
    latency_epsilon_frac: float = 0.0

    @property
    def frontier(self) -> list[ParetoEntry]:
        """Frontier entries ordered by cost, then latency, then name."""
        return sorted(
            (e for e in self.entries if e.frontier),
            key=lambda e: (e.total_cost_usd, e.latency_ms,
                           -e.quality, e.name))

    @property
    def dominated(self) -> list[ParetoEntry]:
        return [e for e in self.entries if not e.frontier]

    def entry(self, name: str) -> ParetoEntry:
        for item in self.entries:
            if item.name == name:
                return item
        raise ValueError(
            f"no run named {name!r} in this comparison; "
            f"runs are {[e.name for e in self.entries]}")

    @property
    def best_quality(self) -> ParetoEntry:
        return min(self.entries,
                   key=lambda e: (-e.quality, e.total_cost_usd,
                                  e.latency_ms, e.name))

    @property
    def cheapest(self) -> ParetoEntry:
        return min(self.entries,
                   key=lambda e: (e.total_cost_usd, -e.quality,
                                  e.latency_ms, e.name))

    @property
    def fastest(self) -> ParetoEntry:
        return min(self.entries,
                   key=lambda e: (e.latency_ms, -e.quality,
                                  e.total_cost_usd, e.name))

    @property
    def closest_to_ideal(self) -> ParetoEntry:
        """Frontier run nearest the best-on-every-axis point.

        Distances normalise each objective across the compared runs,
        so this is a relative pick within the field, not a standard.
        """
        return min(self.frontier,
                   key=lambda e: (e.ideal_distance, e.total_cost_usd,
                                  e.name))

    def select(self, max_cost_usd: float | None = None,
               max_latency_ms: float | None = None,
               min_quality: float | None = None,
               frontier_only: bool = False) -> list[ParetoEntry]:
        """Runs meeting every stated constraint, best quality first.

        Ties break toward cheaper, then faster, then name, so the
        answer is deterministic. An empty list means no compared run
        meets the constraints, which is itself the answer.
        """
        for label, value in (("max_cost_usd", max_cost_usd),
                             ("max_latency_ms", max_latency_ms),
                             ("min_quality", min_quality)):
            if value is not None and (not math.isfinite(value)
                                      or value < 0):
                raise ValueError(
                    f"{label} must be a finite number at least 0, "
                    f"got {value}")
        chosen = [
            e for e in self.entries
            if (max_cost_usd is None
                or e.total_cost_usd <= max_cost_usd)
            and (max_latency_ms is None
                 or e.latency_ms <= max_latency_ms)
            and (min_quality is None or e.quality >= min_quality)
            and (not frontier_only or e.frontier)
        ]
        return sorted(chosen, key=lambda e: (-e.quality,
                                             e.total_cost_usd,
                                             e.latency_ms, e.name))

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite_name,
            "suite_version": self.suite_version,
            "tasks": self.tasks,
            "quality_metric": self.quality_metric,
            "latency_metric": self.latency_metric,
            "quality_epsilon": self.quality_epsilon,
            "cost_epsilon_frac": self.cost_epsilon_frac,
            "latency_epsilon_frac": self.latency_epsilon_frac,
            "frontier": [e.name for e in self.frontier],
            "dominated": [e.name for e in self.dominated],
            "best_quality": self.best_quality.name,
            "cheapest": self.cheapest.name,
            "fastest": self.fastest.name,
            "closest_to_ideal": self.closest_to_ideal.name,
            "entries": [e.to_dict() for e in self.entries],
            "tradeoffs": [t.to_dict() for t in self.tradeoffs],
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        lines = [
            f"Pareto frontier on {self.suite_name} "
            f"v{self.suite_version} ({self.tasks} tasks, "
            f"{len(self.entries)} runs, quality = "
            f"{self.quality_metric}, latency = "
            f"{self.latency_metric})",
        ]
        if (self.quality_epsilon or self.cost_epsilon_frac
                or self.latency_epsilon_frac):
            lines.append(
                f"  epsilon tolerances: quality "
                f"{self.quality_epsilon:.3f}, cost "
                f"{self.cost_epsilon_frac:.1%}, latency "
                f"{self.latency_epsilon_frac:.1%} "
                f"(differences inside these count as ties)")
        lines.append("  frontier, cheapest first:")
        for entry in self.frontier:
            lines.append("    " + _entry_line(entry))
        if self.dominated:
            lines.append("  dominated (never the right pick on "
                         "these three numbers):")
            for entry in self.dominated:
                lines.append(
                    "    " + _entry_line(entry)
                    + f", layer {entry.layer}, dominated by "
                    + ", ".join(entry.dominated_by))
        if self.tradeoffs:
            lines.append("  frontier steps, cheapest first:")
            for step in self.tradeoffs:
                lines.append("    " + _tradeoff_line(step))
        lines.append(
            f"  best quality: {self.best_quality.name}; cheapest: "
            f"{self.cheapest.name}; fastest: {self.fastest.name}; "
            f"closest to ideal within this field: "
            f"{self.closest_to_ideal.name}")
        for warning in self.warnings:
            lines.append(f"  warning: {warning}")
        return "\n".join(lines)


def _entry_line(entry: ParetoEntry) -> str:
    return (f"{entry.name}: quality {entry.quality:.3f}, "
            f"cost ${entry.total_cost_usd:.4f}, "
            f"latency {entry.latency_ms:.1f}ms")


def _tradeoff_line(step: ParetoTradeoff) -> str:
    ratio = (f", {step.cost_ratio:.2f}x the cost"
             if step.cost_ratio is not None else "")
    per = ""
    if step.cost_per_quality is not None:
        per = (f", ${step.cost_per_quality * 0.01:.4f} per "
               f"+0.01 quality")
    return (f"{step.from_name} to {step.to_name}: quality "
            f"{step.quality_delta:+.3f}, cost "
            f"${step.cost_delta_usd:+.4f}{ratio}, latency "
            f"{step.latency_delta_ms:+.1f}ms{per}")


def _dominates(first: ParetoEntry, second: ParetoEntry,
               quality_epsilon: float, cost_epsilon_frac: float,
               latency_epsilon_frac: float) -> bool:
    """True when first is no worse anywhere and better somewhere.

    With epsilons set, no worse means within the tolerance, and
    better means beyond it, so a difference inside the tolerance
    never decides dominance on its own.
    """
    if first.quality < second.quality - quality_epsilon:
        return False
    if first.total_cost_usd > second.total_cost_usd * (
            1.0 + cost_epsilon_frac):
        return False
    if first.latency_ms > second.latency_ms * (
            1.0 + latency_epsilon_frac):
        return False
    return (
        first.quality > second.quality + quality_epsilon
        or first.total_cost_usd < second.total_cost_usd * (
            1.0 - cost_epsilon_frac)
        or first.latency_ms < second.latency_ms * (
            1.0 - latency_epsilon_frac))


def _check_report(report: RunReport) -> dict[str, float]:
    """Validate one report and return its task weights by id."""
    if not report.agent_name:
        raise ValueError("every run needs a name to place it on "
                         "the frontier")
    if not report.outcomes:
        raise ValueError(
            f"run {report.agent_name!r} has no task outcomes")
    weights: dict[str, float] = {}
    for outcome in report.outcomes:
        if outcome.task_id in weights:
            raise ValueError(
                f"run {report.agent_name!r} repeats task "
                f"{outcome.task_id!r}")
        for label, value in (("score", outcome.score),
                             ("weight", outcome.weight),
                             ("cost_usd", outcome.cost_usd),
                             ("latency_ms", outcome.latency_ms)):
            if not math.isfinite(value):
                raise ValueError(
                    f"run {report.agent_name!r} task "
                    f"{outcome.task_id!r} has a non-finite {label}")
        if not 0.0 <= outcome.score <= 1.0:
            raise ValueError(
                f"run {report.agent_name!r} task "
                f"{outcome.task_id!r} score {outcome.score} is "
                f"outside 0 to 1")
        if outcome.weight <= 0:
            raise ValueError(
                f"run {report.agent_name!r} task "
                f"{outcome.task_id!r} weight must be positive")
        if outcome.cost_usd < 0 or outcome.latency_ms < 0:
            raise ValueError(
                f"run {report.agent_name!r} task "
                f"{outcome.task_id!r} has a negative cost or latency")
        weights[outcome.task_id] = outcome.weight
    return weights


def _badness(values: list[float], value: float,
             log_scale: bool) -> float:
    """Distance from the best value, scaled to 0 at best, 1 at worst."""
    low, high = min(values), max(values)
    if high == low:
        return 0.0
    if log_scale and low > 0:
        return ((math.log(value) - math.log(low))
                / (math.log(high) - math.log(low)))
    return (value - low) / (high - low)


def summarise_pareto(
        reports: Sequence[RunReport],
        quality: str = "weighted_score",
        latency: str = "p95",
        quality_epsilon: float = 0.0,
        cost_epsilon_frac: float = 0.0,
        latency_epsilon_frac: float = 0.0) -> ParetoSummary:
    """Place runs of one suite on the quality, cost, latency frontier.

    Every report must cover the same suite name, version, task set,
    and task weights, because total cost and weighted quality are
    only comparable over the same work. Run names must be unique;
    rename configurations rather than comparing two runs under one
    name. At least two runs are required, since a frontier of one
    says nothing.
    """
    reports = list(reports)
    if quality not in QUALITY_METRICS:
        raise ValueError(
            f"quality must be one of {QUALITY_METRICS}, got {quality!r}")
    if latency not in LATENCY_METRICS:
        raise ValueError(
            f"latency must be one of {LATENCY_METRICS}, got {latency!r}")
    if not math.isfinite(quality_epsilon) \
            or not 0.0 <= quality_epsilon <= 1.0:
        raise ValueError(
            f"quality_epsilon must be between 0 and 1, "
            f"got {quality_epsilon}")
    for label, value in (("cost_epsilon_frac", cost_epsilon_frac),
                         ("latency_epsilon_frac", latency_epsilon_frac)):
        if not math.isfinite(value) or not 0.0 <= value < 1.0:
            raise ValueError(
                f"{label} must be at least 0 and below 1, got {value}")
    if len(reports) < 2:
        raise ValueError(
            "a frontier needs at least two runs to compare")
    names = [r.agent_name for r in reports]
    if len(set(names)) != len(names):
        raise ValueError(
            f"run names must be unique to place them on the "
            f"frontier, got {names}")
    first = reports[0]
    reference_weights = _check_report(first)
    for report in reports[1:]:
        weights = _check_report(report)
        if (report.suite_name, report.suite_version) != (
                first.suite_name, first.suite_version):
            raise ValueError(
                f"run {report.agent_name!r} is on "
                f"{report.suite_name} v{report.suite_version}, not "
                f"{first.suite_name} v{first.suite_version}; cost and "
                f"quality across suites are not comparable")
        if weights != reference_weights:
            raise ValueError(
                f"run {report.agent_name!r} covers a different task "
                f"set or different task weights than "
                f"{first.agent_name!r}; cost and quality over "
                f"different work are not comparable")

    entries: list[ParetoEntry] = []
    for report in reports:
        acct = report.accounting()
        quality_value = {
            "weighted_score": report.weighted_score,
            "pass_rate": report.pass_rate,
            "mean_score": report.mean_score,
        }[quality]
        entries.append(ParetoEntry(
            name=report.agent_name,
            quality=quality_value,
            pass_rate=report.pass_rate,
            weighted_score=report.weighted_score,
            mean_score=report.mean_score,
            passed=report.passed,
            total=report.total,
            total_cost_usd=acct.total_cost_usd,
            cost_per_task_usd=acct.total_cost_usd / report.total,
            cost_per_passed_usd=acct.cost_per_passed_usd,
            latency_ms=acct.latency[latency],
            latency_p50_ms=acct.latency["p50"],
            latency_p95_ms=acct.latency["p95"],
            latency_mean_ms=acct.latency["mean"],
            unpriced_tasks=acct.unpriced_tasks,
        ))

    for entry in entries:
        entry.dominated_by = sorted(
            other.name for other in entries
            if other is not entry and _dominates(
                other, entry, quality_epsilon, cost_epsilon_frac,
                latency_epsilon_frac))
        entry.dominates = sorted(
            other.name for other in entries
            if other is not entry and _dominates(
                entry, other, quality_epsilon, cost_epsilon_frac,
                latency_epsilon_frac))

    warnings: list[str] = []
    # Non-dominated sorting: peel one frontier at a time. Exact
    # dominance cannot cycle, but epsilon dominance can in principle,
    # so an empty peel puts the rest in one layer and says why
    # instead of looping.
    remaining = list(entries)
    layer = 1
    while remaining:
        front = [e for e in remaining
                 if not any(other is not e and _dominates(
                     other, e, quality_epsilon, cost_epsilon_frac,
                     latency_epsilon_frac) for other in remaining)]
        if not front:
            warnings.append(
                "the epsilon tolerances make dominance cycle among "
                + ", ".join(sorted(e.name for e in remaining))
                + "; they share one layer and none is called "
                "frontier or dominated on that basis alone")
            front = remaining
        for entry in front:
            entry.layer = layer
            entry.frontier = layer == 1
        front_ids = {id(e) for e in front}
        remaining = [e for e in remaining if id(e) not in front_ids]
        layer += 1

    qualities = [e.quality for e in entries]
    costs = [e.total_cost_usd for e in entries]
    latencies = [e.latency_ms for e in entries]
    for entry in entries:
        quality_bad = _badness([-q for q in qualities], -entry.quality,
                               log_scale=False)
        cost_bad = _badness(costs, entry.total_cost_usd, log_scale=True)
        latency_bad = _badness(latencies, entry.latency_ms,
                               log_scale=True)
        entry.ideal_distance = math.sqrt(
            (quality_bad ** 2 + cost_bad ** 2 + latency_bad ** 2) / 3.0)

    for entry in entries:
        if entry.unpriced_tasks:
            warnings.append(
                f"{entry.name} has {entry.unpriced_tasks} unpriced "
                f"task(s); its cost is a floor, not a total, so its "
                f"frontier place may flatter it")
    if all(e.total_cost_usd == 0 for e in entries):
        warnings.append(
            "every run reports zero cost, so the cost axis carries "
            "no information in this comparison")
    if all(e.latency_ms == 0 for e in entries):
        warnings.append(
            "every run reports zero latency, so the latency axis "
            "carries no information in this comparison")
    if len(set(qualities)) == 1:
        warnings.append(
            "every run has the same quality, so the frontier is "
            "decided by cost and latency alone")

    entries.sort(key=lambda e: (e.layer, e.total_cost_usd,
                                e.latency_ms, -e.quality, e.name))
    summary = ParetoSummary(
        suite_name=first.suite_name,
        suite_version=first.suite_version,
        tasks=first.total,
        quality_metric=quality,
        latency_metric=latency,
        entries=entries,
        warnings=warnings,
        quality_epsilon=quality_epsilon,
        cost_epsilon_frac=cost_epsilon_frac,
        latency_epsilon_frac=latency_epsilon_frac,
    )
    frontier = summary.frontier
    summary.tradeoffs = [
        ParetoTradeoff(
            from_name=lower.name,
            to_name=higher.name,
            quality_delta=higher.quality - lower.quality,
            cost_delta_usd=higher.total_cost_usd - lower.total_cost_usd,
            cost_ratio=(higher.total_cost_usd / lower.total_cost_usd
                        if lower.total_cost_usd > 0 else None),
            latency_delta_ms=higher.latency_ms - lower.latency_ms,
            cost_per_quality=(
                (higher.total_cost_usd - lower.total_cost_usd)
                / (higher.quality - lower.quality)
                if higher.quality > lower.quality else None),
        )
        for lower, higher in zip(frontier, frontier[1:])
    ]
    return summary


def pareto_markdown(summary: ParetoSummary) -> str:
    """The frontier as a pull-request table."""
    def escape(text: str) -> str:
        return str(text).replace("|", "\\|").replace("\n", " ")

    lines = [
        f"# Pareto frontier: {summary.suite_name} "
        f"v{summary.suite_version}",
        "",
        f"Quality is {summary.quality_metric} (higher is better), "
        f"cost is total USD over {summary.tasks} tasks, latency is "
        f"{summary.latency_metric} ms. A dominated run is worse or "
        f"equal on all three and worse on at least one.",
        "",
        "| Run | Quality | Cost (USD) | Latency (ms) | Layer | "
        "Frontier | Dominated by |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for entry in summary.entries:
        lines.append(
            f"| {escape(entry.name)} | {entry.quality:.3f} "
            f"| {entry.total_cost_usd:.4f} | {entry.latency_ms:.1f} "
            f"| {entry.layer} "
            f"| {'yes' if entry.frontier else 'no'} "
            f"| {escape(', '.join(entry.dominated_by) or '-')} |")
    if summary.tradeoffs:
        lines += ["", "Frontier steps, cheapest first:", ""]
        for step in summary.tradeoffs:
            lines.append(f"- {_tradeoff_line(step)}")
    lines += [
        "",
        f"Best quality: {summary.best_quality.name}. Cheapest: "
        f"{summary.cheapest.name}. Fastest: {summary.fastest.name}. "
        f"Closest to ideal within this field: "
        f"{summary.closest_to_ideal.name}.",
    ]
    for warning in summary.warnings:
        lines.append(f"\nWarning: {warning}.")
    return "\n".join(lines) + "\n"
