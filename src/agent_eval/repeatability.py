"""Repeatability: how much of a score is the agent, and how much is noise?

``stability`` names the flaky tasks across repeated runs. This module
answers the measurement question behind it: if the same agent runs the
same suite again, how far does the headline move, how often do task
outcomes flip, and how many runs would pin the mean pass rate down to
a stated width? A gate threshold smaller than the run to run noise
is not a gate, it is a coin toss with a changelog.

Five pieces, each answering a different question:

- Flip rate: the share of adjacent run pairs where a task outcome
  changes, plus pairwise discordance over all run pairs. The headline
  can sit perfectly still while the tasks underneath churn, half
  flipping one way and half the other, and only the flip rate sees it.
- Fleiss' kappa over the runs, treating each run as a rater labelling
  every task pass or fail. Agreement beyond what the overall pass
  rate predicts. An agent that passes each task half the time at
  random agrees with itself at chance level and scores near or below
  zero, however stable its average looks.
- Between-run spread of the pass rate itself: mean, sample standard
  deviation, range, and a normal approximation interval for the mean.
  Next to it, a noise floor: the single-run pass rate standard
  deviation predicted if tasks flip independently at their observed
  rates. Observed spread far above the floor means runs differ by
  more than independent task flips explain, for example a shared
  outage or a configuration change between runs.
- Variance components for scores, from a one-way analysis of
  variance with tasks as groups and runs as replicates. Within-task
  variance is the measurement noise, between-task variance is real
  differences in task difficulty, and their ratio is the intraclass
  correlation. The repeatability coefficient, the smallest score
  change between two runs of one task that clears the noise, comes
  from the within-task part alone.
- Runs needed: how many repeated runs the observed spread implies
  for a target interval half width on the mean pass rate. This is
  the number that turns "run it a few times" into a budget.

The verdict is coarse on purpose, like the others here. ``repeatable``
needs every documented threshold to clear; below the minimum runs or
tasks the verdict is ``inconclusive_small_sample`` however clean the
runs look, because two identical runs are also what a coin that
landed the same way twice looks like. A single observed outcome
class (every task passed in every run, say) caps the verdict at
``use_with_caution``: repeatability of the other outcome was never
measured. Thresholds live in ``RepeatabilityThresholds``.

Limits, stated plainly. Runs are treated as independent repeats of
the same system. If the agent, the prompts, or the infrastructure
changed between runs, the spread mixes that change with noise, and
differing agent names across the reports earn a warning for exactly
that reason. The noise floor assumes tasks flip independently, so
correlated failures make it optimistic. The runs-needed estimate
assumes future runs spread like the observed ones, which a small
run count estimates badly; it is a planning number, not a promise.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Sequence

from .runner import RunReport
from .stats import _check_confidence, _paired


@dataclass(frozen=True)
class RepeatabilityThresholds:
    """Thresholds repeated runs must clear to be called repeatable.

    ``min_runs`` and ``min_tasks`` are the smallest evidence base
    that can earn a verdict at all. The rest bound the noise itself:
    at most ``max_flip_rate`` of adjacent task outcomes may change,
    Fleiss' kappa across runs must reach ``min_kappa``, and the
    between-run standard deviation of the pass rate must stay under
    ``max_pass_rate_std``, because a gate threshold has to clear
    that spread to mean anything. The caution band is for a system
    that is noisy but usable with repeated runs averaged, rather
    than a single run gated on.
    """

    min_runs: int = 3
    min_tasks: int = 10
    max_flip_rate: float = 0.05
    min_kappa: float = 0.80
    max_pass_rate_std: float = 0.02
    caution_max_flip_rate: float = 0.15
    caution_min_kappa: float = 0.60
    caution_max_pass_rate_std: float = 0.05

    def validate(self) -> None:
        if self.min_runs < 2:
            raise ValueError("min_runs must be at least 2")
        if self.min_tasks < 1:
            raise ValueError("min_tasks must be at least 1")
        for name in ("max_flip_rate", "min_kappa", "max_pass_rate_std",
                     "caution_max_flip_rate", "caution_min_kappa",
                     "caution_max_pass_rate_std"):
            value = getattr(self, name)
            if not -1.0 <= value <= 1.0 or math.isnan(value):
                raise ValueError(
                    f"{name} must be between -1 and 1, got {value}")


def fleiss_kappa(counts: Sequence[Sequence[int]]) -> float:
    """Fleiss' kappa for items rated into categories by several raters.

    ``counts`` holds one row per item, with the number of raters who
    chose each category. Every row must sum to the same rater count,
    at least two. Kappa is observed agreement corrected for the
    agreement the category frequencies predict by chance. When every
    rating lands in one category, agreement and chance agreement are
    both total and kappa is 1 by convention; it carries no
    information there, and callers should say so.
    """
    rows = [list(row) for row in counts]
    if not rows:
        raise ValueError("fleiss_kappa needs at least one item")
    width = len(rows[0])
    if width < 2:
        raise ValueError("fleiss_kappa needs at least two categories")
    raters = None
    for row in rows:
        if len(row) != width:
            raise ValueError("every item must have the same categories")
        if any(isinstance(c, bool) or not isinstance(c, int) or c < 0
               for c in row):
            raise ValueError(f"counts must be non-negative integers, got {row}")
        if raters is None:
            raters = sum(row)
            if raters < 2:
                raise ValueError("fleiss_kappa needs at least two raters")
        elif sum(row) != raters:
            raise ValueError(
                "every item must have the same number of raters")
    assert raters is not None
    items = len(rows)
    # Per item agreement: share of rater pairs that agree.
    p_bar = statistics.fmean(
        sum(c * (c - 1) for c in row) / (raters * (raters - 1))
        for row in rows)
    totals = [sum(row[j] for row in rows) for j in range(width)]
    p_chance = sum((total / (items * raters)) ** 2 for total in totals)
    if p_chance >= 1.0:
        return 1.0 if p_bar >= 1.0 else 0.0
    return (p_bar - p_chance) / (1.0 - p_chance)


def runs_needed(std: float, half_width: float,
                confidence: float = 0.95) -> int:
    """Runs for a mean interval of ``half_width`` at the given spread.

    The normal approximation, ``(z * std / half_width) ** 2`` rounded
    up, at least one run. A spread of zero returns one: no observed
    noise needs no averaging, on the evidence supplied. Whether that
    evidence is enough is the caller's verdict to make, not this
    function's.
    """
    _check_confidence(confidence)
    if math.isnan(std) or std < 0:
        raise ValueError(f"std must be non-negative, got {std}")
    if math.isnan(half_width) or half_width <= 0:
        raise ValueError(f"half_width must be positive, got {half_width}")
    if std == 0:
        return 1
    z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0)
    return max(1, math.ceil((z * std / half_width) ** 2))


@dataclass
class TaskRepeatability:
    task_id: str
    runs: int
    passes: int
    flips: int
    mean_score: float
    score_std: float
    score_range: float

    @property
    def pass_rate(self) -> float:
        return self.passes / self.runs if self.runs else 0.0

    @property
    def flip_rate(self) -> float:
        """Share of adjacent run pairs where the outcome changed."""
        return self.flips / (self.runs - 1) if self.runs > 1 else 0.0

    @property
    def pairwise_discordance(self) -> float:
        """Share of all run pairs that disagree on this task."""
        if self.runs < 2:
            return 0.0
        pairs = self.runs * (self.runs - 1) / 2
        return self.passes * (self.runs - self.passes) / pairs

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "runs": self.runs,
            "passes": self.passes,
            "pass_rate": round(self.pass_rate, 6),
            "flips": self.flips,
            "flip_rate": round(self.flip_rate, 6),
            "pairwise_discordance": round(self.pairwise_discordance, 6),
            "mean_score": round(self.mean_score, 6),
            "score_std": round(self.score_std, 6),
            "score_range": round(self.score_range, 6),
        }


@dataclass
class RepeatabilitySummary:
    runs: int
    tasks: list[TaskRepeatability]
    pass_rates: list[float]
    mean_pass_rate: float
    pass_rate_std: float
    mean_pass_rate_ci: tuple[float, float]
    weighted_score_std: float
    flip_rate: float
    pairwise_discordance: float
    kappa: float
    within_task_variance: float
    between_task_variance: float
    icc: float | None
    repeatability_coefficient: float
    noise_floor_std: float
    target_half_width: float
    runs_needed: int
    verdict: str
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    confidence: float = 0.95

    @property
    def flaky_tasks(self) -> list[str]:
        return [t.task_id for t in self.tasks if 0 < t.passes < t.runs]

    @property
    def repeatable(self) -> bool:
        return self.verdict == "repeatable"

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "tasks": len(self.tasks),
            "confidence": self.confidence,
            "pass_rates": [round(r, 6) for r in self.pass_rates],
            "mean_pass_rate": round(self.mean_pass_rate, 6),
            "pass_rate_std": round(self.pass_rate_std, 6),
            "mean_pass_rate_ci": [round(self.mean_pass_rate_ci[0], 6),
                                  round(self.mean_pass_rate_ci[1], 6)],
            "weighted_score_std": round(self.weighted_score_std, 6),
            "flip_rate": round(self.flip_rate, 6),
            "pairwise_discordance": round(self.pairwise_discordance, 6),
            "fleiss_kappa": round(self.kappa, 6),
            "flaky_tasks": self.flaky_tasks,
            "within_task_variance": round(self.within_task_variance, 6),
            "between_task_variance": round(self.between_task_variance, 6),
            "icc": None if self.icc is None else round(self.icc, 6),
            "repeatability_coefficient": round(
                self.repeatability_coefficient, 6),
            "noise_floor_std": round(self.noise_floor_std, 6),
            "target_half_width": self.target_half_width,
            "runs_needed": self.runs_needed,
            "verdict": self.verdict,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "task_details": [t.to_dict() for t in self.tasks],
        }

    def summary(self) -> str:
        pct = f"{self.confidence:.0%}"
        icc = "undefined" if self.icc is None else f"{self.icc:.3f}"
        lines = [
            f"repeatability ({self.runs} runs, {len(self.tasks)} tasks, "
            f"{pct} intervals):",
            f"  pass rates: "
            + " ".join(f"{r:.3f}" for r in self.pass_rates),
            f"  mean pass rate {self.mean_pass_rate:.3f} "
            f"(between-run std {self.pass_rate_std:.3f}, "
            f"mean interval {self.mean_pass_rate_ci[0]:.3f} to "
            f"{self.mean_pass_rate_ci[1]:.3f}, normal approximation)",
            f"  flip rate {self.flip_rate:.3f} of adjacent task "
            f"outcomes, pairwise discordance "
            f"{self.pairwise_discordance:.3f}, "
            f"Fleiss kappa {self.kappa:.3f}",
            f"  flaky tasks: {len(self.flaky_tasks)} of "
            f"{len(self.tasks)}"
            + (f" ({', '.join(self.flaky_tasks)})"
               if self.flaky_tasks else ""),
            f"  score variance within tasks "
            f"{self.within_task_variance:.4f}, between tasks "
            f"{self.between_task_variance:.4f}, ICC {icc}",
            f"  repeatability coefficient "
            f"{self.repeatability_coefficient:.3f} (smallest score "
            f"change between two runs of one task that clears noise)",
            f"  noise floor std {self.noise_floor_std:.3f} predicted "
            f"from independent task flips, observed "
            f"{self.pass_rate_std:.3f}",
            f"  runs needed for a {pct} mean interval of half width "
            f"{self.target_half_width:.3f}: {self.runs_needed}",
            f"  verdict: {self.verdict}",
        ]
        lines.extend(f"    {reason}" for reason in self.reasons)
        lines.extend(f"  warning: {warning}" for warning in self.warnings)
        return "\n".join(lines)


def summarise_repeatability(
    reports: list[RunReport],
    confidence: float = 0.95,
    target_half_width: float = 0.02,
    thresholds: RepeatabilityThresholds | None = None,
) -> RepeatabilitySummary:
    """Repeatability of repeated runs of one suite by one system.

    Reports must share suite name, version, task set, and task
    weights; a mismatch is an error, never a silent partial summary.
    Differing agent names earn a warning, because then the spread
    mixes system differences with run to run noise.
    """
    _check_confidence(confidence)
    if math.isnan(target_half_width) or target_half_width <= 0:
        raise ValueError(
            f"target_half_width must be positive, got {target_half_width}")
    limits = thresholds or RepeatabilityThresholds()
    limits.validate()
    if len(reports) < 2:
        raise ValueError("repeatability needs at least two runs")
    first = reports[0]
    for other in reports[1:]:
        _paired(first, other)
    if not first.outcomes:
        raise ValueError("no tasks to summarise")

    warnings: list[str] = []
    agent_names = sorted({r.agent_name for r in reports})
    if len(agent_names) > 1:
        warnings.append(
            f"agent names differ across runs ({', '.join(agent_names)}); "
            f"the spread then mixes system differences with run to "
            f"run noise")

    runs = len(reports)
    tasks: list[TaskRepeatability] = []
    score_rows: list[list[float]] = []
    for outcome in first.outcomes:
        seen = [r.outcome(outcome.task_id) for r in reports]
        assert all(o is not None for o in seen)
        weights = {o.weight for o in seen if o is not None}
        if len(weights) > 1:
            raise ValueError(
                f"task {outcome.task_id!r} has different weights "
                f"across runs {sorted(weights)}; that is a different "
                f"measurement, bump the suite version")
        passed = [bool(o.passed) for o in seen if o is not None]
        scores = [o.score for o in seen if o is not None]
        score_rows.append(scores)
        tasks.append(TaskRepeatability(
            task_id=outcome.task_id,
            runs=runs,
            passes=sum(passed),
            flips=sum(1 for a, b in zip(passed, passed[1:]) if a != b),
            mean_score=statistics.fmean(scores),
            score_std=statistics.stdev(scores) if runs > 1 else 0.0,
            score_range=max(scores) - min(scores),
        ))
    task_count = len(tasks)

    pass_rates = [r.pass_rate for r in reports]
    mean_rate = statistics.fmean(pass_rates)
    rate_std = statistics.stdev(pass_rates)
    z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0)
    half = z * rate_std / math.sqrt(runs)
    mean_ci = (max(0.0, mean_rate - half), min(1.0, mean_rate + half))
    weighted = [r.weighted_score for r in reports]

    flip_rate = statistics.fmean(t.flip_rate for t in tasks)
    discordance = statistics.fmean(
        t.pairwise_discordance for t in tasks)
    kappa = fleiss_kappa(
        [[t.passes, t.runs - t.passes] for t in tasks])

    # One-way variance components: tasks are groups, runs replicates.
    grand = statistics.fmean(s for row in score_rows for s in row)
    within_ss = sum((s - statistics.fmean(row)) ** 2
                    for row in score_rows for s in row)
    within_var = within_ss / (task_count * (runs - 1))
    if task_count > 1:
        between_ss = runs * sum(
            (statistics.fmean(row) - grand) ** 2 for row in score_rows)
        mean_square_between = between_ss / (task_count - 1)
        between_var = max(
            0.0, (mean_square_between - within_var) / runs)
    else:
        between_var = 0.0
        warnings.append(
            "a single task cannot separate between-task variance "
            "from noise; ICC is undefined")
    if task_count > 1 and between_var + within_var > 0:
        icc: float | None = between_var / (between_var + within_var)
    else:
        icc = None
        if task_count > 1:
            warnings.append(
                "every score is identical, so ICC is undefined; "
                "there is no variance to split")
    coefficient = z * math.sqrt(2.0 * within_var)

    # Noise floor. For a task passing c of R runs, c(R-c)/(R(R-1)) is
    # an unbiased estimate of p(1-p); the plug-in rate understates it
    # at small run counts. Independent tasks then give the variance
    # of one run's pass rate directly.
    noise_floor = math.sqrt(sum(
        t.passes * (runs - t.passes) / (runs * (runs - 1))
        for t in tasks)) / task_count
    planning_std = max(rate_std, noise_floor)
    needed = runs_needed(planning_std, target_half_width, confidence)
    if planning_std == 0:
        warnings.append(
            "no run to run spread was observed, so the runs-needed "
            "estimate rests on that absence; more runs may find noise "
            "these runs did not")

    total_passes = sum(t.passes for t in tasks)
    single_class = total_passes in (0, task_count * runs)
    if single_class:
        outcome_name = "passed" if total_passes else "failed"
        warnings.append(
            f"every task {outcome_name} in every run; repeatability "
            f"of the other outcome was never measured, and kappa is "
            f"1 by convention here")

    checks: list[tuple[bool, str]] = [
        (runs >= limits.min_runs,
         f"runs {runs} against minimum {limits.min_runs}"),
        (task_count >= limits.min_tasks,
         f"tasks {task_count} against minimum {limits.min_tasks}"),
        (flip_rate <= limits.max_flip_rate,
         f"flip rate {flip_rate:.3f} against maximum "
         f"{limits.max_flip_rate:.3f}"),
        (kappa >= limits.min_kappa,
         f"Fleiss kappa {kappa:.3f} against minimum "
         f"{limits.min_kappa:.3f}"),
        (rate_std <= limits.max_pass_rate_std,
         f"pass rate std {rate_std:.3f} against maximum "
         f"{limits.max_pass_rate_std:.3f}"),
    ]
    if runs < limits.min_runs or task_count < limits.min_tasks:
        verdict = "inconclusive_small_sample"
        reasons = [
            "too few runs or tasks to earn a verdict, however clean "
            "the runs look; the checks below are reported for "
            "context, not as a pass",
        ] + [f"{'pass' if ok else 'fail'}: {text}"
             for ok, text in checks]
    elif all(ok for ok, _ in checks) and not single_class:
        verdict = "repeatable"
        reasons = ["pass: " + text for _, text in checks]
    elif (flip_rate <= limits.caution_max_flip_rate
          and kappa >= limits.caution_min_kappa
          and rate_std <= limits.caution_max_pass_rate_std):
        verdict = "use_with_caution"
        reasons = [
            "noisy but usable when runs are averaged; a single run "
            "should not gate on its own",
        ] + [f"{'pass' if ok else 'fail'}: {text}"
             for ok, text in checks]
        if single_class:
            reasons.append(
                "fail: only one outcome class observed, so the "
                "verdict is capped below repeatable")
    else:
        verdict = "not_repeatable"
        reasons = [f"{'pass' if ok else 'fail'}: {text}"
                   for ok, text in checks]

    return RepeatabilitySummary(
        runs=runs,
        tasks=tasks,
        pass_rates=pass_rates,
        mean_pass_rate=mean_rate,
        pass_rate_std=rate_std,
        mean_pass_rate_ci=mean_ci,
        weighted_score_std=statistics.stdev(weighted),
        flip_rate=flip_rate,
        pairwise_discordance=discordance,
        kappa=kappa,
        within_task_variance=within_var,
        between_task_variance=between_var,
        icc=icc,
        repeatability_coefficient=coefficient,
        noise_floor_std=noise_floor,
        target_half_width=target_half_width,
        runs_needed=needed,
        verdict=verdict,
        reasons=reasons,
        warnings=warnings,
        confidence=confidence,
    )


def repeatability_markdown(summary: RepeatabilitySummary) -> str:
    """A pull-request-ready repeatability table, flakiest task first."""
    icc = "undefined" if summary.icc is None else f"{summary.icc:.3f}"
    lines = [
        f"Repeatability over {summary.runs} runs of "
        f"{len(summary.tasks)} tasks: mean pass rate "
        f"{summary.mean_pass_rate:.3f} (between-run std "
        f"{summary.pass_rate_std:.3f}), flip rate "
        f"{summary.flip_rate:.3f}, Fleiss kappa {summary.kappa:.3f}, "
        f"ICC {icc}, verdict {summary.verdict}.",
        "",
        "| Task | Passes | Flip rate | Discordance | Mean score | "
        "Score std |",
        "|---|---|---|---|---|---|",
    ]
    for task in sorted(summary.tasks,
                       key=lambda t: (-t.flip_rate, t.task_id)):
        lines.append(
            f"| {task.task_id} | {task.passes}/{task.runs} | "
            f"{task.flip_rate:.3f} | {task.pairwise_discordance:.3f} | "
            f"{task.mean_score:.3f} | {task.score_std:.3f} |")
    for warning in summary.warnings:
        lines += ["", f"Warning: {warning}."]
    return "\n".join(lines) + "\n"
