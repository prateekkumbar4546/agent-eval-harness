"""Per-tag slice comparison: the headline can hide a broken slice.

An overall pass rate averages every task together, so a candidate can
hold the headline flat, or even improve it, while one slice of the
suite collapses. Ten payment tasks going from all passing to half
passing is a production incident; averaged into two hundred tasks
where everything else got slightly better, it reads as no change.
This module compares two runs slice by slice, one slice per task
tag, so that trade is named instead of averaged away.

Each slice gets the same paired treatment as the whole-suite
comparison: baseline and candidate pass rates, the delta with a
paired bootstrap interval over the slice's tasks, the flipped tasks
by name, and an exact McNemar p-value on the flips. Slicing creates
a second problem, though. Test twenty tags at a 5% level and one
will usually look significant by chance alone, so a raw per-slice
p-value would manufacture a regression alarm on most runs. The
verdict therefore uses Holm-adjusted p-values: the family of slice
tests is corrected together, which controls the chance of any false
alarm across the family without assuming the slices are independent
(they are not; a task with two tags sits in two slices). The raw
p-value and the bootstrap interval stay in the output for reading,
but only the adjusted p-value can earn a "regression" or
"improvement" verdict.

A regressed slice under a flat or improving headline is reported as
a masked regression, because that is the case a headline gate waves
through. Everything is seeded and deterministic, like the rest of
the statistics here: same reports, same seed, same intervals.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from .runner import RunReport, TaskOutcome
from .stats import _check_confidence, _paired, _percentile, mcnemar_exact_p

UNTAGGED = "(untagged)"


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values for a family of tests.

    Sort the raw p-values smallest first. The smallest is multiplied
    by the family size, the next by one less, and so on, with each
    adjusted value kept at least as large as the one before it so
    the ordering cannot invert. Adjusted values cap at 1. A slice
    earns a verdict only when its adjusted p-value clears the level,
    which keeps the chance of one false alarm across the whole
    family at that level.
    """
    for name, p in p_values.items():
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p-value for {name!r} outside 0..1: {p}")
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    total = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(ordered):
        running = max(running, (total - rank) * p)
        adjusted[name] = min(1.0, running)
    return adjusted


@dataclass
class SliceComparison:
    tag: str
    tasks: int
    baseline_passed: int
    candidate_passed: int
    delta_ci: tuple[float, float]
    score_delta: float
    regressions: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    mcnemar_p: float = 1.0
    mcnemar_p_holm: float = 1.0
    confidence: float = 0.95

    @property
    def baseline_pass_rate(self) -> float:
        return self.baseline_passed / self.tasks if self.tasks else 0.0

    @property
    def candidate_pass_rate(self) -> float:
        return self.candidate_passed / self.tasks if self.tasks else 0.0

    @property
    def pass_rate_delta(self) -> float:
        return self.candidate_pass_rate - self.baseline_pass_rate

    @property
    def verdict(self) -> str:
        """Regression or improvement only on the adjusted p-value.

        The raw p-value and the bootstrap interval are reported, but
        with several slices tested at once they would cry wolf. The
        Holm-adjusted p-value is the one that has paid for the
        number of slices looked at.
        """
        if self.mcnemar_p_holm < 1.0 - self.confidence:
            if self.pass_rate_delta < 0.0:
                return "regression"
            if self.pass_rate_delta > 0.0:
                return "improvement"
        return "inconclusive"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "tasks": self.tasks,
            "baseline_passed": self.baseline_passed,
            "candidate_passed": self.candidate_passed,
            "baseline_pass_rate": round(self.baseline_pass_rate, 6),
            "candidate_pass_rate": round(self.candidate_pass_rate, 6),
            "pass_rate_delta": round(self.pass_rate_delta, 6),
            "delta_ci": [round(self.delta_ci[0], 6),
                         round(self.delta_ci[1], 6)],
            "score_delta": round(self.score_delta, 6),
            "regressions": self.regressions,
            "improvements": self.improvements,
            "mcnemar_p": round(self.mcnemar_p, 6),
            "mcnemar_p_holm": round(self.mcnemar_p_holm, 6),
            "verdict": self.verdict,
        }


@dataclass
class SliceSummary:
    slices: list[SliceComparison]
    overall_baseline_pass_rate: float
    overall_candidate_pass_rate: float
    excluded_tags: list[str] = field(default_factory=list)
    confidence: float = 0.95
    resamples: int = 2000
    seed: int = 0
    min_tasks: int = 1

    @property
    def overall_delta(self) -> float:
        return (self.overall_candidate_pass_rate
                - self.overall_baseline_pass_rate)

    @property
    def regressed_slices(self) -> list[str]:
        return [s.tag for s in self.slices if s.verdict == "regression"]

    @property
    def improved_slices(self) -> list[str]:
        return [s.tag for s in self.slices if s.verdict == "improvement"]

    @property
    def masked_regressions(self) -> list[str]:
        """Regressed slices the headline does not show.

        When the overall delta is flat or positive, a headline gate
        passes the candidate. A slice that still regressed after
        correction is exactly the failure that gate cannot see.
        """
        if self.overall_delta < 0.0:
            return []
        return self.regressed_slices

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_baseline_pass_rate": round(
                self.overall_baseline_pass_rate, 6),
            "overall_candidate_pass_rate": round(
                self.overall_candidate_pass_rate, 6),
            "overall_delta": round(self.overall_delta, 6),
            "confidence": self.confidence,
            "resamples": self.resamples,
            "seed": self.seed,
            "min_tasks": self.min_tasks,
            "excluded_tags": self.excluded_tags,
            "regressed_slices": self.regressed_slices,
            "improved_slices": self.improved_slices,
            "masked_regressions": self.masked_regressions,
            "slices": [s.to_dict() for s in self.slices],
        }

    def summary(self) -> str:
        pct = f"{self.confidence:.0%}"
        lines = [
            f"slices ({len(self.slices)} tags tested, {pct} intervals, "
            f"{self.resamples} bootstrap resamples, seed {self.seed}, "
            f"Holm-adjusted p-values):",
            f"  overall pass rate {self.overall_baseline_pass_rate:.3f} "
            f"to {self.overall_candidate_pass_rate:.3f} "
            f"(delta {self.overall_delta:+.3f})",
        ]
        for item in self.slices:
            lines.append(
                f"  {item.tag}: {item.baseline_passed}/{item.tasks} to "
                f"{item.candidate_passed}/{item.tasks} "
                f"(delta {item.pass_rate_delta:+.3f}, paired bootstrap "
                f"{item.delta_ci[0]:+.3f} to {item.delta_ci[1]:+.3f}, "
                f"McNemar p = {item.mcnemar_p:.4f}, "
                f"Holm p = {item.mcnemar_p_holm:.4f}) "
                f"verdict: {item.verdict}")
            if item.regressions:
                lines.append(f"    regressed tasks: {item.regressions}")
            if item.improvements:
                lines.append(f"    improved tasks: {item.improvements}")
        if self.excluded_tags:
            lines.append(
                f"  excluded under {self.min_tasks} tasks: "
                f"{self.excluded_tags}")
        if self.masked_regressions:
            lines.append(
                f"  masked regressions: {self.masked_regressions} "
                f"regressed while the overall pass rate did not drop")
        return "\n".join(lines)


def _slice_pairs(pairs: list[tuple[TaskOutcome, TaskOutcome]],
                 ) -> dict[str, list[tuple[TaskOutcome, TaskOutcome]]]:
    groups: dict[str, list[tuple[TaskOutcome, TaskOutcome]]] = {}
    for base, cand in pairs:
        if sorted(base.tags) != sorted(cand.tags):
            raise ValueError(
                f"tags changed for task {base.task_id!r}: "
                f"{sorted(base.tags)} in baseline vs "
                f"{sorted(cand.tags)} in candidate; retagging between "
                f"runs changes the measurement, bump the suite version")
        for tag in base.tags or [UNTAGGED]:
            groups.setdefault(tag, []).append((base, cand))
    return groups


def compare_slices(
    baseline: RunReport,
    candidate: RunReport,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
    min_tasks: int = 1,
) -> SliceSummary:
    """Compare two runs of one suite tag by tag.

    A task with several tags appears in each of its slices, and a
    task with none lands in an "(untagged)" slice, matching the
    per-tag breakdown in run reports. Tags must be identical across
    the two runs; a retagged task is a different measurement, not a
    result. Slices smaller than ``min_tasks`` are listed as excluded
    and left out of the Holm family, for suites where a one-task tag
    would otherwise spend correction budget on noise.
    """
    _check_confidence(confidence)
    if resamples < 100:
        raise ValueError("resamples must be at least 100 for a usable interval")
    if min_tasks < 1:
        raise ValueError("min_tasks must be at least 1")
    pairs = _paired(baseline, candidate)
    groups = _slice_pairs(pairs)

    slices: list[SliceComparison] = []
    excluded: list[str] = []
    alpha = 1.0 - confidence
    for tag in sorted(groups):
        members = groups[tag]
        if len(members) < min_tasks:
            excluded.append(tag)
            continue
        n = len(members)
        pass_deltas = [(1.0 if c.passed else 0.0)
                       - (1.0 if b.passed else 0.0) for b, c in members]
        # Seed per tag so adding or removing another slice cannot
        # move this slice's interval.
        rng = random.Random(f"{seed}:{tag}")
        boot = sorted(
            sum(pass_deltas[rng.randrange(n)] for _ in range(n)) / n
            for _ in range(resamples))
        regressions = sorted(b.task_id for b, c in members
                             if b.passed and not c.passed)
        improvements = sorted(b.task_id for b, c in members
                              if not b.passed and c.passed)
        slices.append(SliceComparison(
            tag=tag,
            tasks=n,
            baseline_passed=sum(1 for b, _ in members if b.passed),
            candidate_passed=sum(1 for _, c in members if c.passed),
            delta_ci=(_percentile(boot, alpha / 2),
                      _percentile(boot, 1 - alpha / 2)),
            score_delta=sum(c.score - b.score for b, c in members) / n,
            regressions=regressions,
            improvements=improvements,
            mcnemar_p=mcnemar_exact_p(len(regressions), len(improvements)),
            confidence=confidence,
        ))

    adjusted = holm_adjust({s.tag: s.mcnemar_p for s in slices})
    for item in slices:
        item.mcnemar_p_holm = adjusted[item.tag]
    # Worst delta first: the slice that needs attention leads.
    slices.sort(key=lambda s: (s.pass_rate_delta, s.tag))
    return SliceSummary(
        slices=slices,
        overall_baseline_pass_rate=baseline.pass_rate,
        overall_candidate_pass_rate=candidate.pass_rate,
        excluded_tags=excluded,
        confidence=confidence,
        resamples=resamples,
        seed=seed,
        min_tasks=min_tasks,
    )


def slices_markdown(summary: SliceSummary) -> str:
    """A pull-request-ready table of the slice comparison."""
    lines = [
        f"Overall pass rate {summary.overall_baseline_pass_rate:.3f} to "
        f"{summary.overall_candidate_pass_rate:.3f} "
        f"(delta {summary.overall_delta:+.3f}). "
        f"Verdicts use Holm-adjusted McNemar p-values across "
        f"{len(summary.slices)} tested tags.",
        "",
        "| Tag | Tasks | Baseline | Candidate | Delta | Holm p | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in summary.slices:
        lines.append(
            f"| {item.tag} | {item.tasks} | "
            f"{item.baseline_pass_rate:.3f} | "
            f"{item.candidate_pass_rate:.3f} | "
            f"{item.pass_rate_delta:+.3f} | "
            f"{item.mcnemar_p_holm:.4f} | {item.verdict} |")
    if summary.masked_regressions:
        lines += [
            "",
            f"Masked regressions: {', '.join(summary.masked_regressions)} "
            f"regressed while the overall pass rate did not drop.",
        ]
    if summary.excluded_tags:
        lines += [
            "",
            f"Excluded under {summary.min_tasks} tasks: "
            f"{', '.join(summary.excluded_tags)}.",
        ]
    return "\n".join(lines) + "\n"
