"""Run-over-run trend: slow drift no single step gate can see.

Pairwise gates compare two runs. That misses the common failure
where quality leaks a little every release: each step drops one or
two tasks, every step reads as noise, no gate fires, and eight
releases later a third of the suite is gone. The evidence is not in
any one step. It is in the ordering of the whole sequence, so this
module tests the sequence.

Two estimators, answering different questions. The Theil-Sen slope
is the median of every pairwise pass rate slope between runs, so
one catastrophic run cannot manufacture a trend on its own: seven
flat runs and one bad final run have a Theil-Sen slope of zero.
The p-value comes from a permutation test on the linear trend
contrast of the pass counts. Under no trend the run order carries
no information, so shuffling the order should produce contrasts as
large as the observed one about as often as the p-value says. The
permutation is seeded, like the bootstrap elsewhere, so the same
reports give the same verdict in CI and locally.

A verdict of "declining" or "improving" needs both pieces: the
permutation p-value under the level, and the robust slope pointing
the same way as the linear contrast. Anything else is
"no_clear_trend", which is not a claim that quality is stable. It
means this many runs, at this noise level, cannot separate drift
from shuffling.

The largest single step is reported alongside, because a trend test
cannot tell gradual drift from one step change halfway through the
window. Both deserve attention, but they have different fixes, and
the step size and position are the first clue which one happened.
Runs are taken in the order given, oldest first. When every report
carries a timestamp, an out-of-order sequence is an error rather
than a silently reversed trend.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field
from typing import Any

from .runner import RunReport
from .stats import _check_confidence, _paired, wilson_interval


def _min_runs(confidence: float) -> int:
    """Fewest runs that could ever earn a verdict at this level.

    With n runs there are n! orderings, and the smallest two-sided
    permutation p-value is 2/n!. Four runs floor at 0.083, so at a
    5% level even a perfect monotone decline cannot be called one.
    Refusing the input beats returning a verdict that was decided
    by arithmetic before the data was looked at. Four is the floor
    at any level, because three points are not a trend.
    """
    alpha = 1.0 - confidence
    n = 4
    while 2.0 / math.factorial(n) >= alpha:
        n += 1
    return n


@dataclass
class TaskTrend:
    task_id: str
    trend_score: int
    passes: int
    runs: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "trend_score": self.trend_score,
            "passes": self.passes,
            "runs": self.runs,
        }


@dataclass
class TrendSummary:
    runs: int
    tasks: int
    agents: list[str]
    pass_rates: list[float]
    pass_rate_cis: list[tuple[float, float]]
    mean_scores: list[float]
    slope_per_run: float
    linear_slope_per_run: float
    mean_score_slope_per_run: float
    permutation_p: float
    largest_step_delta: float
    largest_step_from_run: int
    declining_tasks: list[TaskTrend] = field(default_factory=list)
    improving_tasks: list[TaskTrend] = field(default_factory=list)
    confidence: float = 0.95
    permutations: int = 2000
    seed: int = 0

    @property
    def first_pass_rate(self) -> float:
        return self.pass_rates[0]

    @property
    def last_pass_rate(self) -> float:
        return self.pass_rates[-1]

    @property
    def change_first_to_last(self) -> float:
        return self.last_pass_rate - self.first_pass_rate

    @property
    def projected_change(self) -> float:
        """Robust slope times the observed window, in pass rate points.

        This is the change the slope implies across the runs that
        were actually observed. It is not a forecast past the last
        run, and it is not extrapolated anywhere here.
        """
        return self.slope_per_run * (self.runs - 1)

    @property
    def estimators_agree(self) -> bool:
        if self.slope_per_run == 0.0 or self.linear_slope_per_run == 0.0:
            return False
        return (self.slope_per_run > 0.0) == (self.linear_slope_per_run > 0.0)

    @property
    def verdict(self) -> str:
        """Declining or improving only on both pieces of evidence.

        The permutation p-value says the ordering is unlikely to be
        shuffling. The Theil-Sen slope agreeing in sign says the
        movement is spread across the window rather than carried by
        one run at an end, which is a step or an outlier, not a
        drift.
        """
        if self.permutation_p < 1.0 - self.confidence and self.estimators_agree:
            if self.slope_per_run < 0.0:
                return "declining"
            return "improving"
        return "no_clear_trend"

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "tasks": self.tasks,
            "agents": self.agents,
            "pass_rates": [round(r, 6) for r in self.pass_rates],
            "pass_rate_cis": [[round(lo, 6), round(hi, 6)]
                              for lo, hi in self.pass_rate_cis],
            "mean_scores": [round(s, 6) for s in self.mean_scores],
            "slope_per_run": round(self.slope_per_run, 6),
            "linear_slope_per_run": round(self.linear_slope_per_run, 6),
            "mean_score_slope_per_run": round(
                self.mean_score_slope_per_run, 6),
            "projected_change": round(self.projected_change, 6),
            "change_first_to_last": round(self.change_first_to_last, 6),
            "permutation_p": round(self.permutation_p, 6),
            "largest_step_delta": round(self.largest_step_delta, 6),
            "largest_step_from_run": self.largest_step_from_run,
            "declining_tasks": [t.to_dict() for t in self.declining_tasks],
            "improving_tasks": [t.to_dict() for t in self.improving_tasks],
            "confidence": self.confidence,
            "permutations": self.permutations,
            "seed": self.seed,
            "verdict": self.verdict,
        }

    def summary(self) -> str:
        pct = f"{self.confidence:.0%}"
        lines = [
            f"trend ({self.runs} runs, oldest first, {self.tasks} tasks, "
            f"{pct} level, {self.permutations} permutations, "
            f"seed {self.seed}):",
            "  pass rates: " + " ".join(
                f"{r:.3f}" for r in self.pass_rates),
            f"  Theil-Sen slope {self.slope_per_run:+.4f} pass rate "
            f"points per run ({self.projected_change:+.3f} across the "
            f"observed window), linear slope "
            f"{self.linear_slope_per_run:+.4f}, "
            f"permutation p = {self.permutation_p:.4f}",
            f"  first to last {self.change_first_to_last:+.3f}; "
            f"largest single step {self.largest_step_delta:+.3f} "
            f"from run {self.largest_step_from_run} to run "
            f"{self.largest_step_from_run + 1}",
            f"  verdict: {self.verdict}",
        ]
        if self.declining_tasks:
            worst = [t.task_id for t in self.declining_tasks[:10]]
            lines.append(
                f"  declining tasks ({len(self.declining_tasks)}): {worst}")
        if self.improving_tasks:
            best = [t.task_id for t in self.improving_tasks[:10]]
            lines.append(
                f"  improving tasks ({len(self.improving_tasks)}): {best}")
        return "\n".join(lines)


def _theil_sen(values: list[float]) -> float:
    slopes = [(values[j] - values[i]) / (j - i)
              for i in range(len(values))
              for j in range(i + 1, len(values))]
    return statistics.median(slopes)


def _linear_slope(values: list[float]) -> float:
    n = len(values)
    mean_x = (n - 1) / 2.0
    denom = sum((j - mean_x) ** 2 for j in range(n))
    return sum((j - mean_x) * v for j, v in enumerate(values)) / denom


def _permutation_p(pass_counts: list[int], permutations: int,
                   seed: int) -> float:
    """Two-sided permutation p-value for the linear trend contrast.

    The contrast weights run j by (2j - n + 1), which is twice the
    centred run index, so it is a rescaling of the linear slope and
    ranks orderings the same way. Shuffling the pass counts among
    run positions gives the null distribution. The observed
    ordering counts as one of the permutations, so the p-value
    never reports zero: its floor is 1 / (permutations + 1).
    """
    n = len(pass_counts)
    weights = [2 * j - n + 1 for j in range(n)]
    observed = abs(sum(w * c for w, c in zip(weights, pass_counts)))
    rng = random.Random(seed)
    shuffled = list(pass_counts)
    extreme = 0
    for _ in range(permutations):
        rng.shuffle(shuffled)
        if abs(sum(w * c for w, c in zip(weights, shuffled))) >= observed:
            extreme += 1
    return (1 + extreme) / (1 + permutations)


def _task_trends(reports: list[RunReport]) -> list[TaskTrend]:
    """Per task trend score: sum over run pairs of the pass change.

    For a binary outcome the sign of each pair change is the change
    itself, so the score is negative when later runs pass less than
    earlier ones. It ranks tasks for inspection; no per task
    p-value is computed, because testing every task would need the
    same family correction the slice comparison applies to tags.
    """
    trends: list[TaskTrend] = []
    for outcome in reports[0].outcomes:
        seen = [r.outcome(outcome.task_id) for r in reports]
        values = [1 if o is not None and o.passed else 0 for o in seen]
        score = 0
        passes_before = 0
        for j, value in enumerate(values):
            score += j * value - passes_before
            passes_before += value
        trends.append(TaskTrend(
            task_id=outcome.task_id, trend_score=score,
            passes=sum(values), runs=len(reports)))
    return trends


def summarise_trend(
    reports: list[RunReport],
    confidence: float = 0.95,
    permutations: int = 2000,
    seed: int = 0,
) -> TrendSummary:
    """Trend over saved runs of one suite, oldest first.

    Every run must be the same suite name, version, and task set;
    the agent name may differ, since successive agent versions are
    the usual input. The number of runs must be enough that a
    verdict is arithmetically possible at the chosen level, and the
    permutation count must resolve p-values below that level.
    """
    _check_confidence(confidence)
    if permutations < 100:
        raise ValueError(
            "permutations must be at least 100 for a usable p-value")
    if 1.0 / (permutations + 1) >= 1.0 - confidence:
        raise ValueError(
            f"{permutations} permutations cannot resolve a p-value "
            f"below {1.0 - confidence:.4f}; raise --permutations")
    needed = _min_runs(confidence)
    if len(reports) < needed:
        raise ValueError(
            f"trend needs at least {needed} runs at "
            f"{confidence:.0%} confidence: with fewer, even a perfect "
            f"monotone move cannot reach the level (smallest "
            f"two-sided permutation p is 2/n!). Got {len(reports)}.")
    stamps = [r.created_at for r in reports]
    if all(stamps) and stamps != sorted(stamps):
        raise ValueError(
            "reports are not in timestamp order; pass them oldest "
            "first, or the trend points the wrong way")
    first = reports[0]
    for other in reports[1:]:
        _paired(first, other)

    pass_rates = [r.pass_rate for r in reports]
    mean_scores = [r.mean_score for r in reports]
    steps = [pass_rates[j + 1] - pass_rates[j]
             for j in range(len(pass_rates) - 1)]
    # Earliest step wins ties, with rounding so float noise in
    # equal steps cannot move the reported position.
    largest = max(range(len(steps)),
                  key=lambda j: round(abs(steps[j]), 12))
    task_trends = _task_trends(reports)
    declining = sorted(
        (t for t in task_trends if t.trend_score < 0),
        key=lambda t: (t.trend_score, t.task_id))
    improving = sorted(
        (t for t in task_trends if t.trend_score > 0),
        key=lambda t: (-t.trend_score, t.task_id))
    return TrendSummary(
        runs=len(reports),
        tasks=first.total,
        agents=[r.agent_name for r in reports],
        pass_rates=pass_rates,
        pass_rate_cis=[wilson_interval(r.passed, r.total, confidence)
                       for r in reports],
        mean_scores=mean_scores,
        slope_per_run=_theil_sen(pass_rates),
        linear_slope_per_run=_linear_slope(pass_rates),
        mean_score_slope_per_run=_theil_sen(mean_scores),
        permutation_p=_permutation_p(
            [r.passed for r in reports], permutations, seed),
        largest_step_delta=steps[largest],
        largest_step_from_run=largest + 1,
        declining_tasks=declining,
        improving_tasks=improving,
        confidence=confidence,
        permutations=permutations,
        seed=seed,
    )


def trend_markdown(summary: TrendSummary) -> str:
    """A pull-request-ready table of the run sequence and verdict."""
    lines = [
        f"Trend over {summary.runs} runs (oldest first): verdict "
        f"**{summary.verdict}**. Theil-Sen slope "
        f"{summary.slope_per_run:+.4f} pass rate points per run, "
        f"permutation p = {summary.permutation_p:.4f} "
        f"({summary.permutations} permutations, seed {summary.seed}). "
        f"Largest single step {summary.largest_step_delta:+.3f} from "
        f"run {summary.largest_step_from_run} to run "
        f"{summary.largest_step_from_run + 1}.",
        "",
        "| Run | Agent | Pass rate | Wilson interval | Mean score |",
        "|---|---|---|---|---|",
    ]
    for j, rate in enumerate(summary.pass_rates):
        lo, hi = summary.pass_rate_cis[j]
        lines.append(
            f"| {j + 1} | {summary.agents[j]} | {rate:.3f} | "
            f"{lo:.3f} to {hi:.3f} | {summary.mean_scores[j]:.3f} |")
    if summary.declining_tasks:
        worst = ", ".join(t.task_id for t in summary.declining_tasks[:10])
        lines += ["", f"Declining tasks (worst first): {worst}."]
    return "\n".join(lines) + "\n"
