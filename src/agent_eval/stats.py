"""Statistics for comparing eval runs without fooling yourself.

A pass rate from one run is one sample. On a 15 task suite, one flipped
task moves the headline by almost seven points, and a gate that treats
that the same as losing half the suite will cry wolf until people stop
reading it. This module puts intervals around the numbers:

- Wilson score intervals for each run's pass rate. Wilson behaves at
  the edges (0 of 15, 15 of 15) where the textbook normal interval
  collapses to a point or escapes [0, 1].
- A paired bootstrap over tasks for the pass rate and score deltas.
  Tasks are resampled with replacement, keeping each task's baseline
  and candidate outcome together, because the two runs saw the same
  tasks and that pairing is real information.
- An exact McNemar test on the discordant tasks, the ones that
  flipped. Only flips carry evidence about direction; tasks that
  passed or failed in both runs say nothing about the change.
- Repeated-run summaries that name flaky tasks, the ones that pass
  sometimes. A flaky task in a baseline makes every later comparison
  noisier, so it should be visible by name. Each task also carries a
  Wilson interval for its own pass rate: 2 passes in 3 runs and 66 in
  100 have the same point estimate and very different evidence behind
  it, and 3 clean runs out of 3 still leave the true rate anywhere
  above roughly 0.44 at 95% confidence.

The verdict is deliberately coarse: "regression" or "improvement" only
when the whole bootstrap interval sits on one side of zero, and
"inconclusive" otherwise. Inconclusive is an honest answer. It means
the suite, at this size, cannot tell the two runs apart, and the fix
is more tasks or repeated runs, not a louder threshold.

Everything is seeded and deterministic. Same reports, same seed, same
interval, so a CI failure can be reproduced locally.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field
from typing import Any

from .runner import RunReport


def _check_confidence(confidence: float) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")


def wilson_interval(passed: int, total: int,
                    confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    _check_confidence(confidence)
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 <= passed <= total:
        raise ValueError(f"passed {passed} outside 0..{total}")
    z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = passed / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total
                         + z * z / (4 * total * total)) / denom
    lo = 0.0 if passed == 0 else max(0.0, centre - half)
    hi = 1.0 if passed == total else min(1.0, centre + half)
    return (lo, hi)


def mcnemar_exact_p(regressions: int, improvements: int) -> float:
    """Exact two-sided McNemar p-value from discordant task counts.

    Under no real change, each flipped task is a fair coin for
    direction, so the count of one kind is binomial. The p-value is
    twice the smaller tail, capped at 1.
    """
    if regressions < 0 or improvements < 0:
        raise ValueError("flip counts cannot be negative")
    n = regressions + improvements
    if n == 0:
        return 1.0
    k = min(regressions, improvements)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2.0 * tail)


@dataclass
class StatisticalComparison:
    tasks: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    baseline_ci: tuple[float, float]
    candidate_ci: tuple[float, float]
    delta_ci: tuple[float, float]
    score_delta: float
    score_delta_ci: tuple[float, float]
    regressions: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    unchanged_pass: int = 0
    unchanged_fail: int = 0
    mcnemar_p: float = 1.0
    confidence: float = 0.95
    resamples: int = 2000
    seed: int = 0

    @property
    def verdict(self) -> str:
        if self.delta_ci[1] < 0.0:
            return "regression"
        if self.delta_ci[0] > 0.0:
            return "improvement"
        return "inconclusive"

    def to_dict(self) -> dict[str, Any]:
        def ci(pair: tuple[float, float]) -> list[float]:
            return [round(pair[0], 6), round(pair[1], 6)]

        return {
            "tasks": self.tasks,
            "baseline_pass_rate": round(self.baseline_pass_rate, 6),
            "candidate_pass_rate": round(self.candidate_pass_rate, 6),
            "pass_rate_delta": round(self.pass_rate_delta, 6),
            "baseline_ci": ci(self.baseline_ci),
            "candidate_ci": ci(self.candidate_ci),
            "delta_ci": ci(self.delta_ci),
            "score_delta": round(self.score_delta, 6),
            "score_delta_ci": ci(self.score_delta_ci),
            "regressions": self.regressions,
            "improvements": self.improvements,
            "unchanged_pass": self.unchanged_pass,
            "unchanged_fail": self.unchanged_fail,
            "mcnemar_p": round(self.mcnemar_p, 6),
            "confidence": self.confidence,
            "resamples": self.resamples,
            "seed": self.seed,
            "verdict": self.verdict,
        }

    def summary(self) -> str:
        pct = f"{self.confidence:.0%}"
        lines = [
            f"statistics ({self.tasks} paired tasks, {pct} intervals, "
            f"{self.resamples} bootstrap resamples, seed {self.seed}):",
            f"  baseline pass rate {self.baseline_pass_rate:.3f} "
            f"(Wilson {self.baseline_ci[0]:.3f} to {self.baseline_ci[1]:.3f})",
            f"  candidate pass rate {self.candidate_pass_rate:.3f} "
            f"(Wilson {self.candidate_ci[0]:.3f} to {self.candidate_ci[1]:.3f})",
            f"  pass rate delta {self.pass_rate_delta:+.3f} "
            f"(paired bootstrap {self.delta_ci[0]:+.3f} to {self.delta_ci[1]:+.3f})",
            f"  score delta {self.score_delta:+.3f} "
            f"(paired bootstrap {self.score_delta_ci[0]:+.3f} to "
            f"{self.score_delta_ci[1]:+.3f})",
            f"  flips: {len(self.regressions)} regressions, "
            f"{len(self.improvements)} improvements, "
            f"{self.unchanged_pass} unchanged pass, "
            f"{self.unchanged_fail} unchanged fail",
            f"  McNemar exact p = {self.mcnemar_p:.4f}",
            f"  verdict: {self.verdict}",
        ]
        if self.regressions:
            lines.append(f"  regressed tasks: {self.regressions}")
        if self.improvements:
            lines.append(f"  improved tasks: {self.improvements}")
        return "\n".join(lines)


def _paired(baseline: RunReport, candidate: RunReport):
    if baseline.suite_name != candidate.suite_name:
        raise ValueError(
            f"suite mismatch: {baseline.suite_name!r} vs {candidate.suite_name!r}")
    if baseline.suite_version != candidate.suite_version:
        raise ValueError(
            f"suite version mismatch: v{baseline.suite_version} "
            f"vs v{candidate.suite_version}")
    base_by_id = {o.task_id: o for o in baseline.outcomes}
    cand_by_id = {o.task_id: o for o in candidate.outcomes}
    if set(base_by_id) != set(cand_by_id):
        only_base = sorted(set(base_by_id) - set(cand_by_id))
        only_cand = sorted(set(cand_by_id) - set(base_by_id))
        raise ValueError(
            f"task sets differ: only in baseline {only_base}, "
            f"only in candidate {only_cand}")
    if not base_by_id:
        raise ValueError("no tasks to compare")
    ids = [o.task_id for o in baseline.outcomes]
    return [(base_by_id[i], cand_by_id[i]) for i in ids]


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[int(pos)]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def compare_statistically(
    baseline: RunReport,
    candidate: RunReport,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> StatisticalComparison:
    """Paired statistical comparison of two runs of the same suite."""
    _check_confidence(confidence)
    if resamples < 100:
        raise ValueError("resamples must be at least 100 for a usable interval")
    pairs = _paired(baseline, candidate)
    n = len(pairs)

    regressions = sorted(b.task_id for b, c in pairs if b.passed and not c.passed)
    improvements = sorted(b.task_id for b, c in pairs if not b.passed and c.passed)
    unchanged_pass = sum(1 for b, c in pairs if b.passed and c.passed)
    unchanged_fail = sum(1 for b, c in pairs if not b.passed and not c.passed)

    pass_deltas = [(1.0 if c.passed else 0.0) - (1.0 if b.passed else 0.0)
                   for b, c in pairs]
    score_deltas = [c.score - b.score for b, c in pairs]

    rng = random.Random(seed)
    boot_pass: list[float] = []
    boot_score: list[float] = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        boot_pass.append(sum(pass_deltas[i] for i in idx) / n)
        boot_score.append(sum(score_deltas[i] for i in idx) / n)
    boot_pass.sort()
    boot_score.sort()
    alpha = 1.0 - confidence
    delta_ci = (_percentile(boot_pass, alpha / 2),
                _percentile(boot_pass, 1 - alpha / 2))
    score_ci = (_percentile(boot_score, alpha / 2),
                _percentile(boot_score, 1 - alpha / 2))

    return StatisticalComparison(
        tasks=n,
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=candidate.pass_rate,
        pass_rate_delta=candidate.pass_rate - baseline.pass_rate,
        baseline_ci=wilson_interval(baseline.passed, baseline.total, confidence),
        candidate_ci=wilson_interval(candidate.passed, candidate.total, confidence),
        delta_ci=delta_ci,
        score_delta=sum(score_deltas) / n,
        score_delta_ci=score_ci,
        regressions=regressions,
        improvements=improvements,
        unchanged_pass=unchanged_pass,
        unchanged_fail=unchanged_fail,
        mcnemar_p=mcnemar_exact_p(len(regressions), len(improvements)),
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )


@dataclass
class TaskStability:
    task_id: str
    runs: int
    passes: int
    mean_score: float
    score_std: float
    confidence: float = 0.95

    @property
    def pass_rate(self) -> float:
        return self.passes / self.runs if self.runs else 0.0

    @property
    def pass_rate_ci(self) -> tuple[float, float]:
        """Wilson interval for this task's pass rate over the runs.

        With no runs there is no evidence at all, so the interval is
        the whole range rather than a point at zero.
        """
        if self.runs < 1:
            return (0.0, 1.0)
        return wilson_interval(self.passes, self.runs, self.confidence)

    @property
    def flaky(self) -> bool:
        return 0 < self.passes < self.runs

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "runs": self.runs,
            "passes": self.passes,
            "pass_rate": round(self.pass_rate, 6),
            "pass_rate_ci": [round(self.pass_rate_ci[0], 6),
                             round(self.pass_rate_ci[1], 6)],
            "mean_score": round(self.mean_score, 6),
            "score_std": round(self.score_std, 6),
            "flaky": self.flaky,
        }


@dataclass
class RepeatedSummary:
    runs: int
    tasks: list[TaskStability]
    mean_pass_rate: float
    min_pass_rate: float
    max_pass_rate: float
    confidence: float = 0.95

    @property
    def flaky_tasks(self) -> list[str]:
        return [t.task_id for t in self.tasks if t.flaky]

    @property
    def always_pass(self) -> list[str]:
        return [t.task_id for t in self.tasks if t.passes == t.runs]

    @property
    def always_fail(self) -> list[str]:
        return [t.task_id for t in self.tasks if t.passes == 0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "confidence": self.confidence,
            "mean_pass_rate": round(self.mean_pass_rate, 6),
            "min_pass_rate": round(self.min_pass_rate, 6),
            "max_pass_rate": round(self.max_pass_rate, 6),
            "flaky_tasks": self.flaky_tasks,
            "always_pass": self.always_pass,
            "always_fail": self.always_fail,
            "tasks": [t.to_dict() for t in self.tasks],
        }

    def summary(self) -> str:
        lines = [
            f"{self.runs} repeated runs: mean pass rate "
            f"{self.mean_pass_rate:.3f} (min {self.min_pass_rate:.3f}, "
            f"max {self.max_pass_rate:.3f})",
            f"always pass: {len(self.always_pass)}, "
            f"always fail: {len(self.always_fail)}, "
            f"flaky: {len(self.flaky_tasks)}",
        ]
        if self.flaky_tasks:
            lines.append(f"flaky tasks: {', '.join(self.flaky_tasks)}")
            for task in self.tasks:
                if task.flaky:
                    lo, hi = task.pass_rate_ci
                    lines.append(
                        f"  {task.task_id}: passed {task.passes}/{task.runs} "
                        f"({self.confidence:.0%} Wilson {lo:.3f} to {hi:.3f}, "
                        f"mean score {task.mean_score:.3f}, "
                        f"std {task.score_std:.3f})")
        return "\n".join(lines)


def summarise_repeated(
    reports: list[RunReport], confidence: float = 0.95,
) -> RepeatedSummary:
    """Summarise repeated runs of one suite and name the flaky tasks.

    ``confidence`` sets the per task Wilson intervals. It is checked
    before anything is summarised, so a bad value is an error rather
    than a silently defaulted interval.
    """
    _check_confidence(confidence)
    if len(reports) < 2:
        raise ValueError("repeated-run summary needs at least two runs")
    first = reports[0]
    for other in reports[1:]:
        _paired(first, other)
    tasks: list[TaskStability] = []
    for outcome in first.outcomes:
        seen = [r.outcome(outcome.task_id) for r in reports]
        scores = [o.score for o in seen if o is not None]
        tasks.append(TaskStability(
            task_id=outcome.task_id,
            runs=len(reports),
            passes=sum(1 for o in seen if o is not None and o.passed),
            mean_score=statistics.fmean(scores),
            score_std=statistics.stdev(scores) if len(scores) > 1 else 0.0,
            confidence=confidence,
        ))
    rates = [r.pass_rate for r in reports]
    return RepeatedSummary(
        runs=len(reports),
        tasks=tasks,
        mean_pass_rate=statistics.fmean(rates),
        min_pass_rate=min(rates),
        max_pass_rate=max(rates),
        confidence=confidence,
    )
