"""Sequential testing: stop the comparison when the answer is in.

Fixed-sample statistics assume the sample size was chosen before the
data arrived. Eval comparisons rarely work that way. Tasks are
expensive, so the natural move is to watch results arrive and stop
as soon as the candidate looks clearly better or clearly worse.
Checking a fixed-sample p-value after every task and stopping at the
first p under 0.05 breaks the 0.05: with enough peeks, noise alone
crosses the line far more often than one time in twenty. The other
failure is quieter. Running every task of a large suite to confirm a
difference that was obvious halfway through burns budget that could
have measured something else.

The sequential probability ratio test (SPRT) is built for exactly
this. It watches a log likelihood ratio as evidence arrives and
stops when the ratio crosses a boundary set in advance from the two
error rates the caller is willing to accept. Peeking after every
task is not a violation here; it is the design, and the error rates
survive it.

The paired form fits eval comparisons. Baseline and candidate run
the same tasks, so each task falls into one of three kinds. Both
pass or both fail: concordant, and silent about direction, exactly
as in the McNemar test. Or the task flips: candidate passes where
baseline failed, or the reverse. Only flips carry directional
evidence, so the test runs on flips. Let theta be the probability
that a flipped task flips in the direction of interest (candidate
better, or candidate worse for a regression hunt). The hypotheses
are simple against simple:

    H0: theta = 0.5      flips are a fair coin; no directional effect
    H1: theta = theta1   flips favour the direction of interest

Each flip in the H1 direction adds log(theta1 / 0.5) to the log
likelihood ratio, each flip against it adds log((1 - theta1) /
0.5), and concordant tasks add nothing. The test accepts H1 when
the ratio reaches log((1 - beta) / alpha) and accepts H0 when it
falls to log(beta / (1 - alpha)), where alpha is the probability
of accepting H1 under H0 and beta is the probability of accepting
H0 under H1. Those boundaries are Wald's; because the ratio
overshoots a boundary rather than landing on it, the realised
error rates are at or slightly inside the nominal ones, which the
seeded simulations in the test suite check.

Three guardrails matter more than the arithmetic. First, direction,
theta1, alpha, and beta are chosen before looking at outcomes.
Picking the direction after seeing which way the flips lean is
peeking with extra steps and voids alpha. Second, theta1 is an
effect worth detecting, stated in flip terms. A theta1 of 0.65
means 65 percent of flipped tasks flip the H1 way; what that means
in pass rate points depends on how often tasks flip at all, since
the pass rate delta is the discordance rate times (2 * theta - 1).
``plan_sprt`` converts between the two and estimates how many
flipped tasks, and at a stated discordance rate how many tasks,
the test needs on average under each hypothesis. Third, accepting
H0 is not proof of no effect. It is evidence against an effect as
large as theta1 at the stated error rates; a smaller real effect
sits between the hypotheses and the test will usually, and
correctly by its contract, call it H0 or take a long time.

Order matters in one specific way. The error rates hold for the
flip stream as it arrives, but a suite ordered by tag or difficulty
front-loads one kind of task, so an early stop measures the prefix,
not the suite. Shuffle task order, or interleave tags, before
trusting an early stop as a suite-level claim. Truncation matters
too: capping the tasks examined (``max_tasks``) is sometimes the
only practical choice, but a truncated test that hits its cap
without crossing a boundary is inconclusive, and its nominal error
rates are then approximations rather than guarantees. The result
says so instead of dressing the cap up as a verdict.

Weights are not used. The test counts flips, so a weighted suite
gets an unweighted directional verdict; the result warns when task
weights are not uniform, and the weighted score comparison belongs
to ``compare_statistically``.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any

from .runner import RunReport

DIRECTIONS = ("improvement", "regression")


def _validate(theta1: float, alpha: float, beta: float,
              direction: str, max_tasks: int | None) -> None:
    if direction not in DIRECTIONS:
        raise ValueError(
            f"direction must be one of {DIRECTIONS}, got {direction!r}")
    for name, value in (("theta1", theta1), ("alpha", alpha),
                        ("beta", beta)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
    if not 0.5 < theta1 < 1.0:
        raise ValueError(
            "theta1 is the probability a flipped task flips in the "
            f"H1 direction and must be between 0.5 and 1, got {theta1}")
    if not 0.0 < alpha < 0.5:
        raise ValueError(f"alpha must be between 0 and 0.5, got {alpha}")
    if not 0.0 < beta < 0.5:
        raise ValueError(f"beta must be between 0 and 0.5, got {beta}")
    if max_tasks is not None and (
            isinstance(max_tasks, bool)
            or not isinstance(max_tasks, int) or max_tasks < 1):
        raise ValueError(
            f"max_tasks must be a positive integer or None, "
            f"got {max_tasks!r}")


def _validate_discordance(discordance_rate: float) -> None:
    if isinstance(discordance_rate, bool) \
            or not isinstance(discordance_rate, (int, float)) \
            or not math.isfinite(discordance_rate) \
            or not 0.0 < discordance_rate <= 1.0:
        raise ValueError(
            "discordance_rate must be between 0 and 1, got "
            f"{discordance_rate!r}")


def theta1_for_delta(delta: float, discordance_rate: float) -> float:
    """Theta1 implied by a pass rate delta at a discordance rate.

    The pass rate delta in the H1 direction is the discordance rate
    times (2 * theta - 1), so a delta of 0.06 with tasks flipping
    20 percent of the time needs theta1 = 0.65. A delta at or above
    the discordance rate is impossible: even every flip going one
    way only moves the pass rate by the discordance rate.
    """
    _validate_discordance(discordance_rate)
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) \
            or not math.isfinite(delta) or delta <= 0:
        raise ValueError(f"delta must be a positive number, got {delta!r}")
    if delta >= discordance_rate:
        raise ValueError(
            f"delta {delta} cannot be reached at discordance rate "
            f"{discordance_rate}: every flip going one way moves the "
            "pass rate by at most the discordance rate")
    return 0.5 + delta / (2.0 * discordance_rate)


@dataclass
class SPRTPlan:
    """Boundaries and expected sample sizes, before any data."""

    theta1: float
    alpha: float
    beta: float
    direction: str
    log_upper: float
    log_lower: float
    win_increment: float
    loss_increment: float
    wins_to_accept_h1_alone: int
    losses_to_accept_h0_alone: int
    expected_discordant_under_h0: float
    expected_discordant_under_h1: float
    fixed_sample_discordant: int
    discordance_rate: float | None = None
    expected_tasks_under_h0: float | None = None
    expected_tasks_under_h1: float | None = None
    implied_pass_rate_delta: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "theta1": self.theta1,
            "alpha": self.alpha,
            "beta": self.beta,
            "direction": self.direction,
            "log_upper": round(self.log_upper, 6),
            "log_lower": round(self.log_lower, 6),
            "win_increment": round(self.win_increment, 6),
            "loss_increment": round(self.loss_increment, 6),
            "wins_to_accept_h1_alone": self.wins_to_accept_h1_alone,
            "losses_to_accept_h0_alone": self.losses_to_accept_h0_alone,
            "expected_discordant_under_h0":
                round(self.expected_discordant_under_h0, 3),
            "expected_discordant_under_h1":
                round(self.expected_discordant_under_h1, 3),
            "fixed_sample_discordant": self.fixed_sample_discordant,
            "discordance_rate": self.discordance_rate,
            "expected_tasks_under_h0":
                None if self.expected_tasks_under_h0 is None
                else round(self.expected_tasks_under_h0, 3),
            "expected_tasks_under_h1":
                None if self.expected_tasks_under_h1 is None
                else round(self.expected_tasks_under_h1, 3),
            "implied_pass_rate_delta":
                None if self.implied_pass_rate_delta is None
                else round(self.implied_pass_rate_delta, 6),
        }

    def summary(self) -> str:
        lines = [
            f"SPRT plan ({self.direction}, theta1 {self.theta1:.3f}, "
            f"alpha {self.alpha:.3f}, beta {self.beta:.3f}):",
            f"  accept H1 at log likelihood ratio >= "
            f"{self.log_upper:+.3f}, accept H0 at <= "
            f"{self.log_lower:+.3f}",
            f"  each flip for H1 adds {self.win_increment:+.3f}, "
            f"each flip against adds {self.loss_increment:+.3f}, "
            "concordant tasks add nothing",
            f"  a pure streak decides alone at "
            f"{self.wins_to_accept_h1_alone} flips for H1 or "
            f"{self.losses_to_accept_h0_alone} against",
            f"  expected flipped tasks to a decision: "
            f"{self.expected_discordant_under_h0:.1f} under H0, "
            f"{self.expected_discordant_under_h1:.1f} under H1 "
            f"(Wald approximation; a fixed-sample test at the same "
            f"error rates needs about "
            f"{self.fixed_sample_discordant})",
        ]
        if self.discordance_rate is not None:
            lines.append(
                f"  at discordance rate {self.discordance_rate:.3f} "
                f"that is about {self.expected_tasks_under_h0:.0f} "
                f"tasks under H0 and "
                f"{self.expected_tasks_under_h1:.0f} under H1, and "
                f"theta1 implies a pass rate delta of "
                f"{self.implied_pass_rate_delta:+.3f} in the "
                f"{self.direction} direction")
        return "\n".join(lines)


def plan_sprt(theta1: float = 0.65, alpha: float = 0.05,
              beta: float = 0.20, direction: str = "improvement",
              discordance_rate: float | None = None) -> SPRTPlan:
    """Plan a paired SPRT: boundaries and expected sample sizes.

    Expected flipped-task counts are Wald's approximation, which
    ignores overshoot past a boundary and so reads slightly low.
    The fixed-sample count is the normal approximation for a
    one-sided test on flips at the same alpha and beta, included so
    the saving from sequential stopping is stated against something.
    """
    _validate(theta1, alpha, beta, direction, None)
    if discordance_rate is not None:
        _validate_discordance(discordance_rate)
    log_upper = math.log((1.0 - beta) / alpha)
    log_lower = math.log(beta / (1.0 - alpha))
    win = math.log(theta1 / 0.5)
    loss = math.log((1.0 - theta1) / 0.5)
    # Wald average sample number: expected final log ratio over the
    # expected increment per flipped task, under each hypothesis.
    ez_h0 = 0.5 * win + 0.5 * loss
    ez_h1 = theta1 * win + (1.0 - theta1) * loss
    asn_h0 = (alpha * log_upper + (1.0 - alpha) * log_lower) / ez_h0
    asn_h1 = ((1.0 - beta) * log_upper + beta * log_lower) / ez_h1
    z_alpha = statistics.NormalDist().inv_cdf(1.0 - alpha)
    z_beta = statistics.NormalDist().inv_cdf(1.0 - beta)
    fixed = math.ceil(
        (z_alpha * 0.5
         + z_beta * math.sqrt(theta1 * (1.0 - theta1))) ** 2
        / (theta1 - 0.5) ** 2)
    return SPRTPlan(
        theta1=theta1, alpha=alpha, beta=beta, direction=direction,
        log_upper=log_upper, log_lower=log_lower,
        win_increment=win, loss_increment=loss,
        wins_to_accept_h1_alone=math.ceil(log_upper / win),
        losses_to_accept_h0_alone=math.ceil(log_lower / loss),
        expected_discordant_under_h0=asn_h0,
        expected_discordant_under_h1=asn_h1,
        fixed_sample_discordant=fixed,
        discordance_rate=discordance_rate,
        expected_tasks_under_h0=(
            None if discordance_rate is None
            else asn_h0 / discordance_rate),
        expected_tasks_under_h1=(
            None if discordance_rate is None
            else asn_h1 / discordance_rate),
        implied_pass_rate_delta=(
            None if discordance_rate is None
            else discordance_rate * (2.0 * theta1 - 1.0)),
    )


@dataclass
class SPRTResult:
    decision: str  # accept_h1, accept_h0, or continue
    direction: str
    theta1: float
    alpha: float
    beta: float
    tasks_examined: int
    discordant: int
    wins: int  # flips in the H1 direction
    losses: int  # flips against H1
    concordant: int
    log_likelihood_ratio: float
    log_upper: float
    log_lower: float
    tasks_total: int | None = None
    truncated: bool = False
    baseline_name: str = ""
    candidate_name: str = ""
    suite_name: str = ""
    suite_version: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if self.decision == "accept_h1":
            return f"{self.direction}_detected"
        if self.decision == "accept_h0":
            return "effect_not_detected"
        return "inconclusive"

    @property
    def stopped_early(self) -> bool:
        return (self.decision != "continue"
                and self.tasks_total is not None
                and self.tasks_examined < self.tasks_total)

    @property
    def tasks_saved(self) -> int | None:
        if self.tasks_total is None:
            return None
        return self.tasks_total - self.tasks_examined

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "verdict": self.verdict,
            "direction": self.direction,
            "theta1": self.theta1,
            "alpha": self.alpha,
            "beta": self.beta,
            "tasks_examined": self.tasks_examined,
            "tasks_total": self.tasks_total,
            "tasks_saved": self.tasks_saved,
            "stopped_early": self.stopped_early,
            "truncated": self.truncated,
            "discordant": self.discordant,
            "wins": self.wins,
            "losses": self.losses,
            "concordant": self.concordant,
            "log_likelihood_ratio":
                round(self.log_likelihood_ratio, 6),
            "log_upper": round(self.log_upper, 6),
            "log_lower": round(self.log_lower, 6),
            "baseline_name": self.baseline_name,
            "candidate_name": self.candidate_name,
            "suite_name": self.suite_name,
            "suite_version": self.suite_version,
            "warnings": self.warnings,
        }

    def summary(self) -> str:
        flip_word = ("candidate-only passes" if self.direction
                      == "improvement" else "baseline-only passes")
        against_word = ("baseline-only passes" if self.direction
                        == "improvement" else "candidate-only passes")
        where = f" of {self.tasks_total}" if self.tasks_total else ""
        lines = [
            f"sequential test ({self.direction}, theta1 "
            f"{self.theta1:.3f}, alpha {self.alpha:.3f}, beta "
            f"{self.beta:.3f}): examined {self.tasks_examined}"
            f"{where} tasks in order",
            f"  flips: {self.wins} {flip_word}, {self.losses} "
            f"{against_word}, {self.concordant} concordant "
            f"(concordant tasks carry no directional evidence)",
            f"  log likelihood ratio "
            f"{self.log_likelihood_ratio:+.3f}, boundaries "
            f"{self.log_lower:+.3f} to {self.log_upper:+.3f}",
        ]
        if self.decision == "accept_h1":
            lines.append(
                f"  decision: accept H1, {self.direction} detected "
                f"(flips favour the {self.direction} direction at "
                f"theta1 {self.theta1:.3f} over a fair coin, alpha "
                f"{self.alpha:.3f})")
        elif self.decision == "accept_h0":
            lines.append(
                f"  decision: accept H0, no {self.direction} of "
                f"theta1 {self.theta1:.3f} size detected (this is "
                "evidence against an effect that large, not proof "
                "of no effect)")
        elif self.truncated:
            lines.append(
                "  decision: inconclusive, task cap reached without "
                "crossing a boundary; nominal error rates are "
                "approximations once a test is truncated")
        else:
            lines.append(
                "  decision: inconclusive, tasks ran out without "
                "crossing a boundary; more flipped tasks are the "
                "only cure, not a looser boundary chosen afterwards")
        if self.stopped_early:
            lines.append(
                f"  stopped early: {self.tasks_saved} tasks not "
                "examined; run live in this order, they need not "
                "run at all")
        for warning in self.warnings:
            lines.append(f"  warning: {warning}")
        return "\n".join(lines)


class PairedSPRT:
    """Streaming paired SPRT, fed one task outcome pair at a time.

    Feed tasks in the order they run, ideally shuffled or
    interleaved by tag so an early prefix represents the suite.
    ``update`` returns the decision after each task: ``continue``
    while the log likelihood ratio sits between the boundaries,
    then ``accept_h1`` or ``accept_h0``. Once decided, further
    updates are an error: a sequential test that keeps going after
    its boundary is just peeking again. ``max_tasks`` truncates the
    test; hitting the cap undecided leaves the decision at
    ``continue`` with ``truncated`` set on the result.
    """

    def __init__(self, theta1: float = 0.65, alpha: float = 0.05,
                 beta: float = 0.20, direction: str = "improvement",
                 max_tasks: int | None = None) -> None:
        _validate(theta1, alpha, beta, direction, max_tasks)
        self.theta1 = theta1
        self.alpha = alpha
        self.beta = beta
        self.direction = direction
        self.max_tasks = max_tasks
        plan = plan_sprt(theta1, alpha, beta, direction)
        self.log_upper = plan.log_upper
        self.log_lower = plan.log_lower
        self._win = plan.win_increment
        self._loss = plan.loss_increment
        self.tasks_examined = 0
        self.wins = 0
        self.losses = 0
        self.concordant = 0
        self.log_likelihood_ratio = 0.0
        self.decision = "continue"

    @property
    def discordant(self) -> int:
        return self.wins + self.losses

    @property
    def truncated(self) -> bool:
        return (self.decision == "continue"
                and self.max_tasks is not None
                and self.tasks_examined >= self.max_tasks)

    @property
    def finished(self) -> bool:
        return self.decision != "continue" or self.truncated

    def update(self, baseline_passed: bool,
               candidate_passed: bool) -> str:
        if self.finished:
            raise ValueError(
                "sequential test already finished with decision "
                f"{self.decision!r} after {self.tasks_examined} "
                "tasks; feeding more outcomes after a boundary "
                "crossing voids the error rates")
        for name, value in (("baseline_passed", baseline_passed),
                            ("candidate_passed", candidate_passed)):
            if not isinstance(value, bool):
                raise ValueError(
                    f"{name} must be a bool, got {value!r}")
        self.tasks_examined += 1
        if baseline_passed == candidate_passed:
            self.concordant += 1
        else:
            candidate_better = candidate_passed and not baseline_passed
            in_h1_direction = candidate_better == (
                self.direction == "improvement")
            if in_h1_direction:
                self.wins += 1
                self.log_likelihood_ratio += self._win
            else:
                self.losses += 1
                self.log_likelihood_ratio += self._loss
        if self.log_likelihood_ratio >= self.log_upper:
            self.decision = "accept_h1"
        elif self.log_likelihood_ratio <= self.log_lower:
            self.decision = "accept_h0"
        return self.decision

    def result(self, tasks_total: int | None = None,
               baseline_name: str = "", candidate_name: str = "",
               suite_name: str = "", suite_version: str = "",
               warnings: list[str] | None = None) -> SPRTResult:
        return SPRTResult(
            decision=self.decision,
            direction=self.direction,
            theta1=self.theta1, alpha=self.alpha, beta=self.beta,
            tasks_examined=self.tasks_examined,
            discordant=self.discordant,
            wins=self.wins, losses=self.losses,
            concordant=self.concordant,
            log_likelihood_ratio=self.log_likelihood_ratio,
            log_upper=self.log_upper, log_lower=self.log_lower,
            tasks_total=tasks_total,
            truncated=self.truncated,
            baseline_name=baseline_name,
            candidate_name=candidate_name,
            suite_name=suite_name, suite_version=suite_version,
            warnings=list(warnings or []),
        )


def sprt_paired(baseline: RunReport, candidate: RunReport,
                theta1: float = 0.65, alpha: float = 0.05,
                beta: float = 0.20, direction: str = "improvement",
                max_tasks: int | None = None) -> SPRTResult:
    """Replay a paired SPRT over two saved runs, in task order.

    Tasks are examined in baseline order and examination stops at
    the boundary crossing, so ``tasks_saved`` is what a live run in
    this order would not have needed. Outcomes past the stop are
    not read into the result. Suite name, version, task set, and
    task weights must match; the verdict itself is unweighted, and
    non-uniform weights earn a warning.
    """
    test = PairedSPRT(theta1=theta1, alpha=alpha, beta=beta,
                      direction=direction, max_tasks=max_tasks)
    if baseline.suite_name != candidate.suite_name:
        raise ValueError(
            f"suite mismatch: {baseline.suite_name!r} vs "
            f"{candidate.suite_name!r}")
    if baseline.suite_version != candidate.suite_version:
        raise ValueError(
            f"suite version mismatch: v{baseline.suite_version} "
            f"vs v{candidate.suite_version}")
    base_ids = [o.task_id for o in baseline.outcomes]
    cand_by_id = {o.task_id: o for o in candidate.outcomes}
    if len(set(base_ids)) != len(base_ids) \
            or len(cand_by_id) != len(candidate.outcomes):
        raise ValueError("duplicate task ids in a run report")
    if set(base_ids) != set(cand_by_id):
        only_base = sorted(set(base_ids) - set(cand_by_id))
        only_cand = sorted(set(cand_by_id) - set(base_ids))
        raise ValueError(
            f"task sets differ: only in baseline {only_base}, "
            f"only in candidate {only_cand}")
    if not base_ids:
        raise ValueError("no tasks to compare")
    for outcome in baseline.outcomes:
        if outcome.weight != cand_by_id[outcome.task_id].weight:
            raise ValueError(
                f"task weight mismatch on {outcome.task_id!r}: "
                f"{outcome.weight} vs "
                f"{cand_by_id[outcome.task_id].weight}; a retagged "
                "or reweighted suite is a different measurement, "
                "bump the suite version")
    warnings = []
    weights = {o.weight for o in baseline.outcomes}
    if len(weights) > 1:
        warnings.append(
            "task weights are not uniform and the sequential test "
            "counts flips unweighted; the verdict is about flip "
            "direction, not the weighted score")
    for outcome in baseline.outcomes:
        if test.finished:
            break
        test.update(outcome.passed,
                    cand_by_id[outcome.task_id].passed)
    return test.result(
        tasks_total=len(base_ids),
        baseline_name=baseline.agent_name,
        candidate_name=candidate.agent_name,
        suite_name=baseline.suite_name,
        suite_version=baseline.suite_version,
        warnings=warnings)


def sprt_markdown(result: SPRTResult) -> str:
    """Pull-request form of a sequential test result."""
    lines = [
        f"# Sequential test: {result.direction} "
        f"({result.suite_name} v{result.suite_version})"
        if result.suite_name else
        f"# Sequential test: {result.direction}",
        "",
        f"Decision **{result.decision}** "
        f"({result.verdict.replace('_', ' ')}), theta1 "
        f"{result.theta1:.3f}, alpha {result.alpha:.3f}, beta "
        f"{result.beta:.3f}.",
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| Tasks examined | {result.tasks_examined}"
        + (f" of {result.tasks_total}" if result.tasks_total else "")
        + " |",
        f"| Flips for H1 / against / concordant | {result.wins} / "
        f"{result.losses} / {result.concordant} |",
        f"| Log likelihood ratio | "
        f"{result.log_likelihood_ratio:+.3f} |",
        f"| Boundaries | {result.log_lower:+.3f} to "
        f"{result.log_upper:+.3f} |",
    ]
    if result.tasks_saved:
        lines.append(
            f"| Tasks not examined | {result.tasks_saved} |")
    if result.truncated:
        lines.append(
            "| Truncated | yes, nominal error rates approximate |")
    for warning in result.warnings:
        lines.append(f"\nWarning: {warning}.")
    lines.append(
        "\nDirection and theta1 must be fixed before outcomes are "
        "seen, and task order should represent the suite for an "
        "early stop to speak for the whole suite.")
    return "\n".join(lines) + "\n"
