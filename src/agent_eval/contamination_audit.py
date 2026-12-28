"""Contamination audit: verbatim score against perturbed score.

A benchmark score means one thing if the model can solve the
problem and another if it has seen the problem. Training data
overlap checks need the training corpus, which an outside evaluator
rarely has. Behaviour leaves a cheaper trace: take each item, keep
the underlying problem, and change the surface. Paraphrase the
wording, swap the named entities, change the numbers, reorder the
options. A model that learned the task should survive the change.
A model that memorised the item often does not, because the answer
was attached to the surface it saw.

The audit takes caller measurements: each item run once as written
and once perturbed, pass or fail on both, plus which perturbation
was applied. Nothing here perturbs an item or runs a model.

The headline is the paired gap, original pass rate minus perturbed
pass rate, with a Newcombe interval for a paired difference built
from the Wilson intervals of the two margins and their correlation.
Pairing matters: the same item appears on both sides, so an
unpaired interval overstates the uncertainty and can hide a real
gap. Discordant items split by direction, original only against
perturbed only, with an exact McNemar p-value, because a gap built
from one-directional losses is a different finding from churn that
happens to net out.

Verdicts are deliberately weaker than the word contamination. The
audit returns ``memorization_signal`` when the gap interval lower
bound already exceeds the tolerance, ``no_signal_detected`` only
when the upper bound clears the tolerance on enough items spread
over enough perturbation types, and ``unknown`` in between. A small
clean sample reads unknown rather than proven clean, and a single
perturbation type cannot carry a clean verdict, because one badly
built paraphrase set can manufacture or mask a gap on its own.
Per-type gaps ship next to the headline so a gap concentrated in
one perturbation reads as what it is.

Limits, stated plainly: a gap is evidence, not proof. Perturbations
can make an item genuinely harder, and a careful paraphrase set is
the caller's burden; the per-type breakdown only shows where the
loss sits. The reverse also holds. Contamination that taught the
model the underlying skill, or memorisation robust to surface
change, leaves no gap for this audit to find, so no signal detected
never reads as proof of a clean training set. Items near the floor
or ceiling compress the gap either way. And the audit says nothing
about which items leaked, only whether the verbatim score is
carrying weight the perturbed score cannot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .stats import mcnemar_exact_p, wilson_interval

__all__ = [
    "ContaminationSummary",
    "ContaminationThresholds",
    "PerturbationSummary",
    "PerturbedProbe",
    "audit_contamination",
    "contamination_markdown",
    "pairs_needed_for_gap_tolerance",
]

VERDICTS = ("memorization_signal", "no_signal_detected", "unknown")


@dataclass(frozen=True)
class PerturbedProbe:
    """One item run as written and once under a surface change.

    ``perturbation`` names the change applied, for example
    ``"paraphrase"``, ``"entity_swap"``, ``"number_change"``, or
    ``"option_reorder"``. Any non-empty label works; the audit
    groups by it. The perturbed item must keep the underlying
    problem and its correct answer reachable, or the gap measures
    the perturbation instead of the model.
    """

    item_id: str
    original_passed: bool
    perturbed_passed: bool
    perturbation: str

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id:
            raise ValueError("item_id must be a non-empty string")
        for name in ("original_passed", "perturbed_passed"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        if not isinstance(self.perturbation, str) or not self.perturbation:
            raise ValueError("perturbation must be a non-empty string")


@dataclass(frozen=True)
class ContaminationThresholds:
    """Decision rules, meant to be set before looking at the results.

    ``max_gap`` is the largest original-minus-perturbed pass rate
    gap still called clean, judged on the interval upper bound; a
    signal is judged on the lower bound, so thin evidence lands on
    unknown from either side. ``min_pairs`` and
    ``min_perturbation_types`` gate the clean verdict only: a large
    gap on few items can still raise a signal, but few items or one
    perturbation type can never clear a model.
    """

    max_gap: float = 0.05
    min_pairs: int = 100
    min_perturbation_types: int = 2
    confidence: float = 0.95

    def __post_init__(self) -> None:
        if isinstance(self.max_gap, bool) or not isinstance(
                self.max_gap, (int, float)):
            raise ValueError("max_gap must be a number")
        if not 0.0 < self.max_gap < 1.0:
            raise ValueError(f"max_gap must be in (0, 1), got {self.max_gap!r}")
        for name in ("min_pairs", "min_perturbation_types"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int")
            if value < 1:
                raise ValueError(f"{name} must be at least 1")
        if isinstance(self.confidence, bool) or not isinstance(
                self.confidence, (int, float)):
            raise ValueError("confidence must be a number")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1")


def _paired_gap_interval(both_pass: int, original_only: int,
                         perturbed_only: int, both_fail: int,
                         confidence: float) -> tuple:
    """Newcombe interval for a paired difference of proportions.

    Combines the Wilson intervals of the two margins with the phi
    correlation between them, so concordant items narrow the
    interval instead of being counted as independent evidence.
    """
    n = both_pass + original_only + perturbed_only + both_fail
    p_original = (both_pass + original_only) / n
    p_perturbed = (both_pass + perturbed_only) / n
    gap = p_original - p_perturbed
    lo_o, hi_o = wilson_interval(both_pass + original_only, n, confidence)
    lo_p, hi_p = wilson_interval(both_pass + perturbed_only, n, confidence)
    denom = math.sqrt(
        (both_pass + original_only) * (perturbed_only + both_fail)
        * (both_pass + perturbed_only) * (original_only + both_fail))
    phi = ((both_pass * both_fail - original_only * perturbed_only) / denom
           if denom else 0.0)
    lower_sq = ((p_original - lo_o) ** 2 + (hi_p - p_perturbed) ** 2
                - 2 * phi * (p_original - lo_o) * (hi_p - p_perturbed))
    upper_sq = ((hi_o - p_original) ** 2 + (p_perturbed - lo_p) ** 2
                - 2 * phi * (hi_o - p_original) * (p_perturbed - lo_p))
    lower = gap - math.sqrt(max(0.0, lower_sq))
    upper = gap + math.sqrt(max(0.0, upper_sq))
    return (max(-1.0, lower), min(1.0, upper))


def pairs_needed_for_gap_tolerance(max_gap: float = 0.05,
                                   confidence: float = 0.95) -> int:
    """Smallest all-concordant sample whose gap interval clears.

    With every item passing both ways the gap is zero, and ruling
    out a gap above 0.05 at 95 percent confidence still takes 73
    items. A planning floor, not a sample size recommendation: any
    discordant items, or a pass rate away from the ceiling, need
    more items than this.
    """
    if isinstance(max_gap, bool) or not isinstance(max_gap, (int, float)):
        raise ValueError("max_gap must be a number")
    if not 0.0 < max_gap < 1.0:
        raise ValueError(f"max_gap must be in (0, 1), got {max_gap!r}")
    n = 1
    while _paired_gap_interval(n, 0, 0, 0, confidence)[1] > max_gap:
        n += 1
    return n


@dataclass
class PerturbationSummary:
    """The gap inside one perturbation type."""

    perturbation: str
    pairs: int
    original_pass_rate: float
    perturbed_pass_rate: float
    gap: float
    gap_interval: tuple
    original_only: int
    perturbed_only: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "perturbation": self.perturbation,
            "pairs": self.pairs,
            "original_pass_rate": self.original_pass_rate,
            "perturbed_pass_rate": self.perturbed_pass_rate,
            "gap": self.gap,
            "gap_interval": list(self.gap_interval),
            "original_only": self.original_only,
            "perturbed_only": self.perturbed_only,
        }


@dataclass
class ContaminationSummary:
    """The audit result: verdict, gap, counts, breakdown, reasons."""

    model: str
    verdict: str
    pairs: int
    original_pass_rate: float
    perturbed_pass_rate: float
    gap: float
    gap_interval: tuple
    both_pass: int
    original_only: int
    perturbed_only: int
    both_fail: int
    discordant_p: float
    by_perturbation: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "verdict": self.verdict,
            "pairs": self.pairs,
            "original_pass_rate": self.original_pass_rate,
            "perturbed_pass_rate": self.perturbed_pass_rate,
            "gap": self.gap,
            "gap_interval": list(self.gap_interval),
            "both_pass": self.both_pass,
            "original_only": self.original_only,
            "perturbed_only": self.perturbed_only,
            "both_fail": self.both_fail,
            "discordant_p": self.discordant_p,
            "by_perturbation": [row.to_dict() for row in self.by_perturbation],
            "reasons": list(self.reasons),
        }


def _summarise_group(rows: Sequence[PerturbedProbe],
                     confidence: float) -> PerturbationSummary:
    both_pass = sum(1 for r in rows if r.original_passed and r.perturbed_passed)
    original_only = sum(
        1 for r in rows if r.original_passed and not r.perturbed_passed)
    perturbed_only = sum(
        1 for r in rows if not r.original_passed and r.perturbed_passed)
    both_fail = len(rows) - both_pass - original_only - perturbed_only
    n = len(rows)
    return PerturbationSummary(
        perturbation=rows[0].perturbation, pairs=n,
        original_pass_rate=(both_pass + original_only) / n,
        perturbed_pass_rate=(both_pass + perturbed_only) / n,
        gap=(original_only - perturbed_only) / n,
        gap_interval=_paired_gap_interval(
            both_pass, original_only, perturbed_only, both_fail, confidence),
        original_only=original_only, perturbed_only=perturbed_only)


def audit_contamination(model: str, probes: Sequence[PerturbedProbe],
                        thresholds: Optional[ContaminationThresholds] = None
                        ) -> ContaminationSummary:
    """Audit one model for a memorization signal on paired items."""
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a non-empty string")
    limits = thresholds or ContaminationThresholds()
    rows = list(probes)
    if not rows:
        raise ValueError("probes must not be empty")
    seen = set()
    for row in rows:
        if row.item_id in seen:
            raise ValueError(f"duplicate item_id: {row.item_id!r}")
        seen.add(row.item_id)

    n = len(rows)
    both_pass = sum(1 for r in rows if r.original_passed and r.perturbed_passed)
    original_only = sum(
        1 for r in rows if r.original_passed and not r.perturbed_passed)
    perturbed_only = sum(
        1 for r in rows if not r.original_passed and r.perturbed_passed)
    both_fail = n - both_pass - original_only - perturbed_only
    original_rate = (both_pass + original_only) / n
    perturbed_rate = (both_pass + perturbed_only) / n
    gap = original_rate - perturbed_rate
    gap_interval = _paired_gap_interval(
        both_pass, original_only, perturbed_only, both_fail,
        limits.confidence)
    discordant_p = mcnemar_exact_p(original_only, perturbed_only)

    groups: dict[str, list] = {}
    for row in rows:
        groups.setdefault(row.perturbation, []).append(row)
    by_perturbation = [
        _summarise_group(groups[name], limits.confidence)
        for name in sorted(groups)]

    reasons: list[str] = []
    signal = gap_interval[0] > limits.max_gap
    clean_interval = gap_interval[1] <= limits.max_gap
    if signal:
        reasons.append(
            f"paired gap {gap:.3f} (original {original_rate:.3f}, "
            f"perturbed {perturbed_rate:.3f}), interval lower bound "
            f"{gap_interval[0]:.3f} exceeds tolerance "
            f"{limits.max_gap:.3f}: the verbatim score carries weight "
            f"the perturbed score cannot")
    elif clean_interval:
        reasons.append(
            f"paired gap {gap:.3f} (original {original_rate:.3f}, "
            f"perturbed {perturbed_rate:.3f}), interval upper bound "
            f"{gap_interval[1]:.3f} clears tolerance "
            f"{limits.max_gap:.3f}")
    else:
        reasons.append(
            f"paired gap {gap:.3f} (original {original_rate:.3f}, "
            f"perturbed {perturbed_rate:.3f}), interval "
            f"[{gap_interval[0]:.3f}, {gap_interval[1]:.3f}] straddles "
            f"tolerance {limits.max_gap:.3f}: more paired items needed, "
            f"an all-concordant sample alone needs "
            f"{pairs_needed_for_gap_tolerance(limits.max_gap, limits.confidence)}")
    if original_only + perturbed_only:
        reasons.append(
            f"discordant items: {original_only} passed only as written, "
            f"{perturbed_only} passed only perturbed (exact McNemar "
            f"p={discordant_p:.4g})")
    worst = max(by_perturbation, key=lambda row: row.gap)
    if len(by_perturbation) > 1 and worst.gap > gap:
        reasons.append(
            f"largest per-type gap is {worst.perturbation} at "
            f"{worst.gap:.3f} over {worst.pairs} items; a gap "
            f"concentrated in one perturbation can also mean that "
            f"perturbation made items harder")
    if gap_interval[1] < 0:
        reasons.append(
            "the perturbed items scored higher than the originals, "
            "which points at the perturbation set, not memorization")

    if signal:
        verdict = "memorization_signal"
    elif (clean_interval and n >= limits.min_pairs
          and len(by_perturbation) >= limits.min_perturbation_types):
        verdict = "no_signal_detected"
    else:
        verdict = "unknown"
        if clean_interval and n < limits.min_pairs:
            reasons.append(
                f"only {n} paired items, below the minimum "
                f"{limits.min_pairs} for a clean verdict")
        if clean_interval and len(by_perturbation) < limits.min_perturbation_types:
            reasons.append(
                f"only {len(by_perturbation)} perturbation type(s), "
                f"below the minimum {limits.min_perturbation_types} "
                f"for a clean verdict: one perturbation set can "
                f"manufacture or mask a gap on its own")

    return ContaminationSummary(
        model=model, verdict=verdict, pairs=n,
        original_pass_rate=original_rate,
        perturbed_pass_rate=perturbed_rate, gap=gap,
        gap_interval=gap_interval, both_pass=both_pass,
        original_only=original_only, perturbed_only=perturbed_only,
        both_fail=both_fail, discordant_p=discordant_p,
        by_perturbation=by_perturbation, reasons=reasons)


def contamination_markdown(summary: ContaminationSummary) -> str:
    """Render the audit for a pull request or report."""
    lines = [
        f"## Contamination audit: {summary.model}",
        "",
        f"Verdict: **{summary.verdict}**, {summary.pairs} items run "
        f"as written and perturbed.",
        "",
        "| measure | value |",
        "|---|---|",
        f"| original pass rate | {summary.original_pass_rate:.3f} |",
        f"| perturbed pass rate | {summary.perturbed_pass_rate:.3f} |",
        f"| paired gap | {summary.gap:.3f} "
        f"[{summary.gap_interval[0]:.3f}, "
        f"{summary.gap_interval[1]:.3f}] |",
        f"| discordant items | {summary.original_only} original only, "
        f"{summary.perturbed_only} perturbed only "
        f"(p={summary.discordant_p:.4g}) |",
        "",
        "| perturbation | items | original | perturbed | gap |",
        "|---|---|---|---|---|",
    ]
    for row in summary.by_perturbation:
        lines.append(
            f"| {row.perturbation} | {row.pairs} | "
            f"{row.original_pass_rate:.3f} | "
            f"{row.perturbed_pass_rate:.3f} | {row.gap:.3f} "
            f"[{row.gap_interval[0]:.3f}, {row.gap_interval[1]:.3f}] |")
    lines += ["", *[f"- {reason}" for reason in summary.reasons], ""]
    return "\n".join(lines)
