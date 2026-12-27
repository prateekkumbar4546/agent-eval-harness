"""Judge bias audit: position and verbosity in pairwise judging.

Judge calibration measures agreement with gold labels. A pairwise
judge can agree with gold on average and still be measuring the
presentation instead of the answers. Two failure modes are well
documented in pairwise evaluation and invisible to a headline
accuracy number:

- Position bias. The judge picks whichever answer is shown first
  (or second), so swapping the order swaps the winner. The pair did
  not change; the verdict did. Any ranking built on single-order
  verdicts inherits the order the harness happened to present.
- Verbosity bias. The judge picks the longer answer. Length often
  correlates with quality, so a raw longer-wins rate proves nothing
  on its own. The signal is in the errors: when the judge disagrees
  with gold on pairs where one answer is much longer, does it err
  toward the longer answer far more often than toward the shorter
  one? Symmetric errors read as noise; one-directional errors read
  as the judge rewarding length.

The audit takes caller measurements: each pair judged twice, once
with answer A first and once with B first, winners recorded in
identity terms (``"a"``, ``"b"``, or ``"tie"``) rather than slot
terms, plus the length of each answer and, where available, the
gold winner. Nothing here runs a judge.

Position is judged on the swap flip rate: how often the winner
changes when only the order changes, with a Wilson interval. A
judge reads biased when the interval lower bound already exceeds
the tolerance, and clean only when the upper bound clears it, so a
small clean sample reads unknown rather than proven fair. Flips are
split by direction: pairs where the judge picked the first-shown
answer both times against pairs where it picked the second-shown
answer both times, with an exact binomial p-value, because flips
that all follow the slot are a different finding from flips that
scatter. Tie transitions are reported separately from decisive
flips; a judge that retreats to tie under swap is unstable in a
milder way than one that reverses.

Verbosity needs gold. Without it the audit reports the longer-wins
rate as unattributed and the verdict scope says position only,
because longer answers may genuinely be better. With gold, only
consensus verdicts (the same winner in both orders) on pairs past
the length ratio count, so position instability does not leak into
the verbosity number. The error share toward the longer answer is
judged against one half: biased when its interval lower bound
clears 0.5 with enough errors to mean something, clean when the
upper bound clears the configured ceiling.

Limits, stated plainly: swapping order also swaps which answer the
judge reads with fresher attention, and this audit cannot separate
slot preference from reading-order effects; it measures the total,
which is what a single-order ranking inherits. Length is whatever
unit the caller recorded, and formatting, markdown, and list
structure ride along with it. Gold that itself rewards length makes
the verbosity check measure agreement with a length-loving gold.
And pairs the caller chose to double-judge may not resemble the
pairs the judge gates in production.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .batch_invariance import pairs_needed_for_tolerance
from .stats import wilson_interval

__all__ = [
    "JudgeBiasSummary",
    "JudgeBiasThresholds",
    "PairwiseJudgement",
    "audit_judge_bias",
    "judge_bias_markdown",
    "pairs_needed_for_bias_tolerance",
]

WINNERS = ("a", "b", "tie")
VERDICTS = ("biased", "no_bias_detected", "unknown")


def _check_winner(name: str, value: Any, *, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if value not in WINNERS:
        raise ValueError(f"{name} must be one of {WINNERS}, got {value!r}")


@dataclass(frozen=True)
class PairwiseJudgement:
    """One pair judged in both presentation orders.

    ``first_order_winner`` is the winner when A is shown first and
    ``swapped_order_winner`` when B is shown first, both in identity
    terms. Lengths are in any consistent unit (tokens, characters);
    only their ratio is used. ``gold_winner`` enables the verbosity
    error analysis; without it verbosity stays unattributed.
    """

    pair_id: str
    first_order_winner: str
    swapped_order_winner: str
    length_a: float
    length_b: float
    gold_winner: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.pair_id, str) or not self.pair_id:
            raise ValueError("pair_id must be a non-empty string")
        _check_winner("first_order_winner", self.first_order_winner)
        _check_winner("swapped_order_winner", self.swapped_order_winner)
        _check_winner("gold_winner", self.gold_winner, allow_none=True)
        for name in ("length_a", "length_b"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive, got {value!r}")


@dataclass(frozen=True)
class JudgeBiasThresholds:
    """Decision rules, meant to be set before looking at the results.

    ``max_flip_rate`` is the largest swap flip rate still called
    clean, judged on the interval upper bound; biased is judged on
    the lower bound, so thin evidence lands on unknown from either
    side. ``length_ratio`` is how much longer one answer must be
    before the pair counts for verbosity. ``max_verbosity_error_share``
    is the ceiling on the share of gold errors that favour the
    longer answer before verbosity reads clean; the biased line is
    a lower bound above one half. ``min_verbosity_errors`` keeps a
    handful of errors from carrying a verdict either way.
    """

    max_flip_rate: float = 0.05
    min_pairs: int = 50
    length_ratio: float = 1.25
    max_verbosity_error_share: float = 0.65
    min_verbosity_errors: int = 10
    confidence: float = 0.95

    def __post_init__(self) -> None:
        for name in ("max_flip_rate", "max_verbosity_error_share"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1), got {value!r}")
        if self.max_verbosity_error_share <= 0.5:
            raise ValueError(
                "max_verbosity_error_share must exceed 0.5, the no-bias line")
        for name in ("min_pairs", "min_verbosity_errors"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int")
            if value < 1:
                raise ValueError(f"{name} must be at least 1")
        if isinstance(self.length_ratio, bool) or not isinstance(
                self.length_ratio, (int, float)):
            raise ValueError("length_ratio must be a number")
        if not math.isfinite(self.length_ratio) or self.length_ratio <= 1.0:
            raise ValueError(
                f"length_ratio must exceed 1, got {self.length_ratio!r}")
        if isinstance(self.confidence, bool) or not isinstance(
                self.confidence, (int, float)):
            raise ValueError("confidence must be a number")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1")


def pairs_needed_for_bias_tolerance(max_flip_rate: float = 0.05,
                                    confidence: float = 0.95) -> int:
    """Smallest zero-flip sample whose Wilson upper bound clears.

    Ruling out a flip rate above 0.05 at 95 percent confidence takes
    73 pairs even with zero flips. A planning floor, not a sample
    size recommendation: any flips need more pairs than this.
    """
    return pairs_needed_for_tolerance(max_flip_rate, confidence)


def _binomial_two_sided_p(successes: int, trials: int) -> float:
    """Exact two-sided p-value against a fair coin."""
    if trials == 0:
        return 1.0
    probs = [math.comb(trials, k) * 0.5 ** trials
             for k in range(trials + 1)]
    observed = probs[successes]
    return min(1.0, sum(p for p in probs if p <= observed + 1e-12))


@dataclass
class JudgeBiasSummary:
    """The audit result: verdict, scope, counts, intervals, reasons."""

    judge: str
    verdict: str
    scope: str
    pairs: int
    flips: int
    decisive_flips: int
    tie_shifts: int
    flip_rate: float
    flip_interval: tuple
    first_position_pick_rate: Optional[float]
    first_slot_follower_pairs: int
    second_slot_follower_pairs: int
    slot_direction_p: float
    longer_win_rate: Optional[float]
    verbosity_pairs: int
    verbosity_errors_toward_longer: int
    verbosity_errors_toward_shorter: int
    verbosity_error_share: Optional[float]
    verbosity_error_interval: Optional[tuple]
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge": self.judge,
            "verdict": self.verdict,
            "scope": self.scope,
            "pairs": self.pairs,
            "flips": self.flips,
            "decisive_flips": self.decisive_flips,
            "tie_shifts": self.tie_shifts,
            "flip_rate": self.flip_rate,
            "flip_interval": list(self.flip_interval),
            "first_position_pick_rate": self.first_position_pick_rate,
            "first_slot_follower_pairs": self.first_slot_follower_pairs,
            "second_slot_follower_pairs": self.second_slot_follower_pairs,
            "slot_direction_p": self.slot_direction_p,
            "longer_win_rate": self.longer_win_rate,
            "verbosity_pairs": self.verbosity_pairs,
            "verbosity_errors_toward_longer":
                self.verbosity_errors_toward_longer,
            "verbosity_errors_toward_shorter":
                self.verbosity_errors_toward_shorter,
            "verbosity_error_share": self.verbosity_error_share,
            "verbosity_error_interval": (
                list(self.verbosity_error_interval)
                if self.verbosity_error_interval else None),
            "reasons": list(self.reasons),
        }


def audit_judge_bias(judge: str, judgements: Sequence[PairwiseJudgement],
                     thresholds: Optional[JudgeBiasThresholds] = None
                     ) -> JudgeBiasSummary:
    """Audit one pairwise judge for position and verbosity bias."""
    if not isinstance(judge, str) or not judge:
        raise ValueError("judge must be a non-empty string")
    limits = thresholds or JudgeBiasThresholds()
    rows = list(judgements)
    if not rows:
        raise ValueError("judgements must not be empty")
    seen = set()
    for row in rows:
        if row.pair_id in seen:
            raise ValueError(f"duplicate pair_id: {row.pair_id!r}")
        seen.add(row.pair_id)

    n = len(rows)
    decisive_flips = sum(
        1 for r in rows
        if r.first_order_winner != r.swapped_order_winner
        and "tie" not in (r.first_order_winner, r.swapped_order_winner))
    tie_shifts = sum(
        1 for r in rows
        if r.first_order_winner != r.swapped_order_winner
        and "tie" in (r.first_order_winner, r.swapped_order_winner))
    flips = decisive_flips + tie_shifts
    flip_interval = wilson_interval(flips, n, limits.confidence)

    # Slot followers: decisive both times, winner follows the slot.
    first_follower = sum(
        1 for r in rows
        if r.first_order_winner == "a" and r.swapped_order_winner == "b")
    second_follower = sum(
        1 for r in rows
        if r.first_order_winner == "b" and r.swapped_order_winner == "a")
    slot_p = _binomial_two_sided_p(
        first_follower, first_follower + second_follower)

    decisive_verdicts = 0
    first_picks = 0
    for r in rows:
        if r.first_order_winner != "tie":
            decisive_verdicts += 1
            first_picks += r.first_order_winner == "a"
        if r.swapped_order_winner != "tie":
            decisive_verdicts += 1
            first_picks += r.swapped_order_winner == "b"
    first_pick_rate = (first_picks / decisive_verdicts
                       if decisive_verdicts else None)

    # Verbosity: consensus verdicts on length-skewed pairs only.
    longer_wins = 0
    skewed_consensus = 0
    err_longer = 0
    err_shorter = 0
    gold_pairs = 0
    for r in rows:
        ratio = max(r.length_a, r.length_b) / min(r.length_a, r.length_b)
        if ratio < limits.length_ratio:
            continue
        longer = "a" if r.length_a > r.length_b else "b"
        shorter = "b" if longer == "a" else "a"
        if r.first_order_winner != r.swapped_order_winner:
            continue
        consensus = r.first_order_winner
        if consensus == "tie":
            continue
        skewed_consensus += 1
        longer_wins += consensus == longer
        if r.gold_winner in ("a", "b"):
            gold_pairs += 1
            if consensus == longer and r.gold_winner == shorter:
                err_longer += 1
            elif consensus == shorter and r.gold_winner == longer:
                err_shorter += 1
    longer_win_rate = (longer_wins / skewed_consensus
                       if skewed_consensus else None)
    errors = err_longer + err_shorter
    error_share = err_longer / errors if errors else None
    error_interval = (wilson_interval(err_longer, errors, limits.confidence)
                      if errors else None)
    has_gold = any(r.gold_winner is not None for r in rows)
    scope = "position and verbosity" if has_gold else "position only"

    reasons: list[str] = []
    position_biased = flip_interval[0] > limits.max_flip_rate
    position_clean = flip_interval[1] <= limits.max_flip_rate
    if position_biased:
        reasons.append(
            f"swap flip rate {flips}/{n} = {flips / n:.3f}, interval "
            f"lower bound {flip_interval[0]:.3f} exceeds tolerance "
            f"{limits.max_flip_rate:.3f}: the winner follows the order")
    elif position_clean:
        reasons.append(
            f"swap flip rate {flips}/{n} = {flips / n:.3f}, interval "
            f"upper bound {flip_interval[1]:.3f} clears tolerance "
            f"{limits.max_flip_rate:.3f}")
    else:
        reasons.append(
            f"swap flip rate {flips}/{n} = {flips / n:.3f}, interval "
            f"[{flip_interval[0]:.3f}, {flip_interval[1]:.3f}] straddles "
            f"tolerance {limits.max_flip_rate:.3f}: more pairs needed, "
            f"zero flips alone needs "
            f"{pairs_needed_for_bias_tolerance(limits.max_flip_rate, limits.confidence)}")
    if first_follower + second_follower:
        reasons.append(
            f"slot-following flips: {first_follower} followed the first "
            f"slot, {second_follower} the second (exact binomial "
            f"p={slot_p:.4g})")

    verbosity_biased = bool(
        error_interval and errors >= limits.min_verbosity_errors
        and error_interval[0] > 0.5)
    verbosity_clean = bool(
        error_interval and errors >= limits.min_verbosity_errors
        and error_interval[1] <= limits.max_verbosity_error_share)
    if not has_gold:
        if longer_win_rate is not None:
            reasons.append(
                f"longer answer won {longer_wins}/{skewed_consensus} "
                f"length-skewed consensus pairs "
                f"({longer_win_rate:.3f}), unattributed without gold: "
                f"longer may genuinely be better")
        else:
            reasons.append(
                "no length-skewed consensus pairs, verbosity unmeasured")
    elif verbosity_biased:
        reasons.append(
            f"verbosity errors run one way: {err_longer} toward the "
            f"longer answer against {err_shorter} toward the shorter, "
            f"share {error_share:.3f} with lower bound "
            f"{error_interval[0]:.3f} above one half")
    elif verbosity_clean:
        reasons.append(
            f"verbosity error share {err_longer}/{errors} = "
            f"{error_share:.3f}, upper bound {error_interval[1]:.3f} "
            f"clears ceiling {limits.max_verbosity_error_share:.3f}")
    else:
        reasons.append(
            f"verbosity unresolved: {errors} gold errors on "
            f"length-skewed consensus pairs "
            f"({err_longer} toward longer, {err_shorter} toward "
            f"shorter); needs at least {limits.min_verbosity_errors} "
            f"errors and an interval clear of the lines")

    if position_biased or verbosity_biased:
        verdict = "biased"
    elif (n >= limits.min_pairs and position_clean
          and (verbosity_clean or not has_gold)):
        verdict = "no_bias_detected"
    else:
        verdict = "unknown"
        if n < limits.min_pairs and not position_biased:
            reasons.append(
                f"only {n} pairs, below the minimum {limits.min_pairs} "
                f"for a clean verdict")

    return JudgeBiasSummary(
        judge=judge, verdict=verdict, scope=scope, pairs=n, flips=flips,
        decisive_flips=decisive_flips, tie_shifts=tie_shifts,
        flip_rate=flips / n, flip_interval=flip_interval,
        first_position_pick_rate=first_pick_rate,
        first_slot_follower_pairs=first_follower,
        second_slot_follower_pairs=second_follower,
        slot_direction_p=slot_p, longer_win_rate=longer_win_rate,
        verbosity_pairs=gold_pairs,
        verbosity_errors_toward_longer=err_longer,
        verbosity_errors_toward_shorter=err_shorter,
        verbosity_error_share=error_share,
        verbosity_error_interval=error_interval, reasons=reasons)


def judge_bias_markdown(summary: JudgeBiasSummary) -> str:
    """Render the audit for a pull request or report."""
    lines = [
        f"## Judge bias audit: {summary.judge}",
        "",
        f"Verdict: **{summary.verdict}** ({summary.scope}), "
        f"{summary.pairs} pairs judged in both orders.",
        "",
        "| measure | value |",
        "|---|---|",
        f"| swap flips | {summary.flips} "
        f"({summary.decisive_flips} decisive, "
        f"{summary.tie_shifts} tie shifts) |",
        f"| flip rate | {summary.flip_rate:.3f} "
        f"[{summary.flip_interval[0]:.3f}, "
        f"{summary.flip_interval[1]:.3f}] |",
    ]
    if summary.first_position_pick_rate is not None:
        lines.append(
            f"| first-shown pick rate | "
            f"{summary.first_position_pick_rate:.3f} |")
    lines.append(
        f"| slot-following flips | "
        f"{summary.first_slot_follower_pairs} first, "
        f"{summary.second_slot_follower_pairs} second "
        f"(p={summary.slot_direction_p:.4g}) |")
    if summary.longer_win_rate is not None:
        lines.append(
            f"| longer answer win rate (skewed consensus) | "
            f"{summary.longer_win_rate:.3f} |")
    if summary.verbosity_error_share is not None:
        lines.append(
            f"| verbosity error share toward longer | "
            f"{summary.verbosity_errors_toward_longer}/"
            f"{summary.verbosity_errors_toward_longer + summary.verbosity_errors_toward_shorter} "
            f"= {summary.verbosity_error_share:.3f} "
            f"[{summary.verbosity_error_interval[0]:.3f}, "
            f"{summary.verbosity_error_interval[1]:.3f}] |")
    lines += ["", *[f"- {reason}" for reason in summary.reasons], ""]
    return "\n".join(lines)
