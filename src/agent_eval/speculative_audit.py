"""Speculative decoding audit: lossless and faster, both proven.

Speculative decoding is sold on a stronger claim than most serving
optimisations. A small draft model proposes tokens, the target
model verifies them in parallel, and the acceptance rule preserves
the target distribution, so the speedup is meant to be free: same
outputs, sooner. In exact arithmetic and a correct implementation
that holds. Serving stacks are neither. A wrong acceptance ratio,
a bonus token dropped or duplicated, draft key-value state that
survives a rejection it should have rolled back, or a tree
attention mask that lets a draft token attend to a sibling all
break the claim quietly, and the pass rate is the last place it
shows: outputs can change on one item in twelve while the score
barely moves, because most rewrites still pass the grader.

So the audit judges the claim itself, on greedy runs. Under greedy
decoding the speculative output should match the target-only
output item for item, and the divergence rate is the primary
signal, with a Wilson interval against a small tolerance for
floating point nondeterminism. Output match must be measured on
every item before a lossless verdict is possible; unmeasured
divergence is where a broken acceptance rule hides, so it reads
unknown, never clean. Pass or fail on both sides is judged too, as
a paired drop with a Newcombe interval on the headline and inside
every slice, because a divergence that only rewrites passing
answers into failing ones in one task family still matters.

Speed is the second half of the claim and it is not implied by a
high acceptance rate. A draft that is accepted often can still
lose once draft cost, verification overhead, and rejected tokens
are paid for, and acceptance is rarely even across traffic: chat
may accept three draft tokens in four while code accepts one in
three, so a headline speedup can be a traffic mix statement that
reverses when the mix shifts. The audit therefore gates on paired
per-item latency, median speedup with the speculative side faster
on a clear majority of items, and reports acceptance, tokens per
verification step, and wasted draft tokens per output token
overall and per slice. A slice proven slower under speculation
returns ``mixed`` however good the headline looks, because that
slice should be routed around the draft or given a shorter one,
and averaging it away hides the routing decision.

One number in this area is routinely misread. The reported
acceptance rate, accepted divided by proposed draft tokens, is not
the per-token acceptance probability: a draft is truncated at its
first rejection, so later positions are proposed on every step but
accepted only when every earlier token was. At draft length four
and a per-token probability of 0.75, accepted over proposed reads
about 0.51. The audit therefore also reports the implied
per-token probability solved from accepted tokens per verification
step, and the planning helpers take that probability, not the raw
rate. ``expected_tokens_per_step`` is the textbook expectation
under independent acceptance, and ``best_draft_length`` prices
draft length against the cost of a draft step relative to a
target step, because the right length is set by that ratio and
the acceptance probability together, and sometimes the honest
answer is zero: do not speculate.

Limits, stated plainly: this audit covers the greedy claim only.
Under sampling, speculative decoding preserves a distribution, not
a text, and two correct runs diverge item by item; that needs a
distributional test this module does not attempt. Acceptance
tokens inside one item are correlated, so the acceptance interval
treats them as independent and reads narrower than the evidence
deserves; it is a diagnostic, not a gate. Latencies must come from
the same hardware, batch size, and cache state on both sides, or
the speedup measures the setup, and a speedup proven at batch one
can vanish at production batch sizes where verification becomes
compute bound. Nothing here runs a model, drafts a token, or times
one; it judges caller measurements paired by item.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .accounting import percentile
from .stats import mcnemar_exact_p, wilson_interval

__all__ = [
    "SpeculativeProbe",
    "SpeculativeSliceSummary",
    "SpeculativeSummary",
    "SpeculativeThresholds",
    "audit_speculative",
    "best_draft_length",
    "expected_tokens_per_step",
    "implied_acceptance_probability",
    "pairs_needed_for_divergence_tolerance",
    "speculative_markdown",
]

VERDICTS = ("lossless_and_faster", "diverged", "no_benefit",
            "mixed", "unknown")


def _check_number(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _check_count(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


@dataclass(frozen=True)
class SpeculativeProbe:
    """One item run target-only and with speculative decoding.

    Both runs are greedy, on the same hardware, batch size, and
    cache state. ``slice`` names the task family, for example
    ``"chat"``, ``"code"``, or ``"math"``; acceptance and speedup
    are judged inside each slice as well as overall.
    ``output_match`` records whether the speculative output matched
    the target-only output exactly, or None when it was not
    measured. ``draft_tokens_proposed`` and
    ``draft_tokens_accepted`` count draft tokens over the whole
    item, ``verification_steps`` counts target forward passes, and
    ``output_tokens`` is the speculative output length. Each
    verification step emits at most the tokens accepted in that
    step plus one bonus or correction token, so an output longer
    than accepted plus steps means the telemetry is wrong and is
    refused rather than audited.
    """

    item_id: str
    slice: str
    target_passed: bool
    speculative_passed: bool
    target_latency_ms: float
    speculative_latency_ms: float
    draft_tokens_proposed: int
    draft_tokens_accepted: int
    verification_steps: int
    output_tokens: int
    output_match: Optional[bool] = None

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id:
            raise ValueError("item_id must be a non-empty string")
        if not isinstance(self.slice, str) or not self.slice:
            raise ValueError("slice must be a non-empty string")
        for name in ("target_passed", "speculative_passed"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        for name in ("target_latency_ms", "speculative_latency_ms"):
            value = getattr(self, name)
            _check_number(name, value)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        _check_count("draft_tokens_proposed",
                     self.draft_tokens_proposed, 1)
        _check_count("draft_tokens_accepted",
                     self.draft_tokens_accepted, 0)
        if self.draft_tokens_accepted > self.draft_tokens_proposed:
            raise ValueError(
                "draft_tokens_accepted cannot exceed "
                "draft_tokens_proposed")
        _check_count("verification_steps", self.verification_steps, 1)
        _check_count("output_tokens", self.output_tokens, 1)
        if self.output_tokens > (self.draft_tokens_accepted
                                 + self.verification_steps):
            raise ValueError(
                "output_tokens cannot exceed draft_tokens_accepted "
                "plus verification_steps: each step emits at most "
                "the accepted tokens plus one bonus or correction "
                "token")
        if self.output_match is not None and not isinstance(
                self.output_match, bool):
            raise ValueError("output_match must be a bool or None")


@dataclass(frozen=True)
class SpeculativeThresholds:
    """Decision rules, meant to be set before looking at results.

    ``max_divergence_rate`` is the largest share of greedy outputs
    allowed to differ from target-only, judged on the interval
    upper bound for a lossless verdict and on the lower bound for
    a diverged one; the default is small because the claim is
    exactness, with room only for floating point nondeterminism.
    ``max_quality_drop`` and ``max_slice_drop`` apply the same
    two-sided interval rule to the paired pass rate drop overall
    and inside one slice. ``min_pairs``, ``min_slice_pairs``, and
    ``min_slices`` gate the lossless verdict only. Benefit needs a
    median per-item speedup of at least ``min_median_speedup``
    with the speculative side faster on a clear majority of items.
    """

    max_divergence_rate: float = 0.01
    max_quality_drop: float = 0.02
    max_slice_drop: float = 0.05
    min_pairs: int = 100
    min_slice_pairs: int = 30
    min_slices: int = 2
    min_median_speedup: float = 1.10
    confidence: float = 0.95

    def __post_init__(self) -> None:
        for name in ("max_divergence_rate", "max_quality_drop",
                     "max_slice_drop"):
            value = getattr(self, name)
            _check_number(name, value)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1), got {value!r}")
        _check_number("min_median_speedup", self.min_median_speedup)
        if self.min_median_speedup <= 0:
            raise ValueError("min_median_speedup must be positive")
        for name in ("min_pairs", "min_slice_pairs", "min_slices"):
            _check_count(name, getattr(self, name), 1)
        _check_number("confidence", self.confidence)
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1")


def expected_tokens_per_step(acceptance_rate: float,
                             draft_length: int) -> float:
    """Expected tokens per verification step under independent
    acceptance.

    With per-token acceptance probability ``acceptance_rate`` and
    ``draft_length`` tokens proposed per step, a step emits the
    accepted prefix plus one bonus or correction token, which
    gives ``(1 - alpha ** (gamma + 1)) / (1 - alpha)``. A draft
    length of zero is target-only decoding and emits one token per
    step. Real acceptance decays with draft position and clusters
    on easy items, so treat this as the ceiling the headline
    acceptance rate promises, not a forecast.
    """
    _check_number("acceptance_rate", acceptance_rate)
    if not 0.0 <= acceptance_rate <= 1.0:
        raise ValueError("acceptance_rate must be in [0, 1]")
    _check_count("draft_length", draft_length, 0)
    if acceptance_rate == 1.0:
        return float(draft_length + 1)
    return ((1.0 - acceptance_rate ** (draft_length + 1))
            / (1.0 - acceptance_rate))


def implied_acceptance_probability(mean_accepted_per_step: float,
                                   draft_length: int) -> float:
    """Per-token acceptance probability implied by accepted per step.

    Under independent acceptance at probability alpha, a step with
    ``draft_length`` proposed tokens accepts
    ``alpha + alpha ** 2 + ... + alpha ** draft_length`` tokens on
    average, because position i is accepted only when every
    earlier position was. This inverts that relation by bisection.
    It exists because accepted over proposed is not alpha: at
    draft length four and alpha 0.75 the raw rate reads about
    0.51, and plugging the raw rate into draft length arithmetic
    understates what the draft is doing. Acceptance that decays
    with position makes the implied value a summary, not a
    per-position truth.
    """
    _check_number("mean_accepted_per_step", mean_accepted_per_step)
    _check_count("draft_length", draft_length, 1)
    if mean_accepted_per_step < 0:
        raise ValueError("mean_accepted_per_step must not be negative")
    if mean_accepted_per_step >= draft_length:
        return 1.0
    if mean_accepted_per_step == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        accepted = sum(mid ** i for i in range(1, draft_length + 1))
        if accepted < mean_accepted_per_step:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def best_draft_length(acceptance_rate: float,
                      draft_cost_ratio: float,
                      max_draft_length: int = 16) -> tuple:
    """Draft length with the best modelled speedup, and that speedup.

    ``acceptance_rate`` here is the per-token acceptance
    probability, not accepted over proposed; estimate it with
    ``implied_acceptance_probability``. ``draft_cost_ratio`` is
    the cost of one draft step divided by
    the cost of one target step, in time on the serving hardware.
    A speculative step costs one target verification plus
    ``draft_length`` draft steps and emits
    ``expected_tokens_per_step`` tokens, so the modelled speedup
    over target-only decoding is tokens per step divided by
    ``1 + draft_length * draft_cost_ratio``. Length zero, meaning
    do not speculate, is always a candidate and wins when
    acceptance is too low or the draft too expensive to pay for
    itself. Ties go to the shorter draft. The model assumes
    independent acceptance and a verification step that costs the
    same however many draft tokens it checks, which stops holding
    at large batch sizes; remeasure the ratio where it will run.
    """
    _check_number("draft_cost_ratio", draft_cost_ratio)
    if draft_cost_ratio < 0:
        raise ValueError("draft_cost_ratio must not be negative")
    _check_count("max_draft_length", max_draft_length, 0)
    best_length = 0
    best_speedup = 1.0
    for length in range(1, max_draft_length + 1):
        speedup = (expected_tokens_per_step(acceptance_rate, length)
                   / (1.0 + length * draft_cost_ratio))
        if speedup > best_speedup:
            best_length = length
            best_speedup = speedup
    return (best_length, best_speedup)


def pairs_needed_for_divergence_tolerance(
        max_divergence_rate: float = 0.01,
        confidence: float = 0.95) -> int:
    """Smallest all-matching sample whose divergence interval clears.

    With every greedy output matching target-only, ruling out a
    divergence rate above the tolerance still takes a real sample:
    381 items for the default 0.01 at 95 percent confidence. A
    planning floor, not a sample size recommendation: any observed
    divergence needs more items than this.
    """
    _check_number("max_divergence_rate", max_divergence_rate)
    if not 0.0 < max_divergence_rate < 1.0:
        raise ValueError(
            f"max_divergence_rate must be in (0, 1), "
            f"got {max_divergence_rate!r}")
    _check_number("confidence", confidence)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    n = 1
    while wilson_interval(0, n, confidence)[1] > max_divergence_rate:
        n += 1
    return n


def _paired_drop_interval(both_pass: int, target_only: int,
                          speculative_only: int, both_fail: int,
                          confidence: float) -> tuple:
    """Newcombe interval for a paired difference of proportions."""
    n = both_pass + target_only + speculative_only + both_fail
    p_target = (both_pass + target_only) / n
    p_spec = (both_pass + speculative_only) / n
    drop = p_target - p_spec
    lo_t, hi_t = wilson_interval(both_pass + target_only, n, confidence)
    lo_s, hi_s = wilson_interval(both_pass + speculative_only, n,
                                 confidence)
    denom = math.sqrt(
        (both_pass + target_only) * (speculative_only + both_fail)
        * (both_pass + speculative_only) * (target_only + both_fail))
    phi = ((both_pass * both_fail - target_only * speculative_only)
           / denom if denom else 0.0)
    lower_sq = ((p_target - lo_t) ** 2 + (hi_s - p_spec) ** 2
                - 2 * phi * (p_target - lo_t) * (hi_s - p_spec))
    upper_sq = ((hi_t - p_target) ** 2 + (p_spec - lo_s) ** 2
                - 2 * phi * (hi_t - p_target) * (p_spec - lo_s))
    lower = drop - math.sqrt(max(0.0, lower_sq))
    upper = drop + math.sqrt(max(0.0, upper_sq))
    return (max(-1.0, lower), min(1.0, upper))


@dataclass
class SpeculativeSliceSummary:
    """Acceptance, divergence, quality, and speed inside one slice."""

    slice: str
    pairs: int
    target_pass_rate: float
    speculative_pass_rate: float
    drop: float
    drop_interval: tuple
    divergence_rate: Optional[float]
    acceptance_rate: float
    median_speedup: float
    faster_share: float
    faster_share_interval: tuple

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice": self.slice,
            "pairs": self.pairs,
            "target_pass_rate": self.target_pass_rate,
            "speculative_pass_rate": self.speculative_pass_rate,
            "drop": self.drop,
            "drop_interval": list(self.drop_interval),
            "divergence_rate": self.divergence_rate,
            "acceptance_rate": self.acceptance_rate,
            "median_speedup": self.median_speedup,
            "faster_share": self.faster_share,
            "faster_share_interval": list(self.faster_share_interval),
        }


@dataclass
class SpeculativeSummary:
    """The audit result: verdict, divergence, acceptance, speed."""

    target: str
    speculative: str
    verdict: str
    pairs: int
    target_pass_rate: float
    speculative_pass_rate: float
    drop: float
    drop_interval: tuple
    both_pass: int
    target_only: int
    speculative_only: int
    both_fail: int
    discordant_p: float
    divergence_measured: int
    divergence_rate: Optional[float]
    divergence_interval: Optional[tuple]
    draft_tokens_proposed: int
    draft_tokens_accepted: int
    acceptance_rate: float
    acceptance_interval: tuple
    mean_draft_length: float
    mean_accepted_per_step: float
    mean_tokens_per_step: float
    implied_acceptance_probability: float
    wasted_draft_tokens_per_output_token: float
    median_speedup: float
    geometric_mean_speedup: float
    faster_share: float
    faster_share_interval: tuple
    target_p95_latency_ms: float
    speculative_p95_latency_ms: float
    by_slice: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "speculative": self.speculative,
            "verdict": self.verdict,
            "pairs": self.pairs,
            "target_pass_rate": self.target_pass_rate,
            "speculative_pass_rate": self.speculative_pass_rate,
            "drop": self.drop,
            "drop_interval": list(self.drop_interval),
            "both_pass": self.both_pass,
            "target_only": self.target_only,
            "speculative_only": self.speculative_only,
            "both_fail": self.both_fail,
            "discordant_p": self.discordant_p,
            "divergence_measured": self.divergence_measured,
            "divergence_rate": self.divergence_rate,
            "divergence_interval": (
                list(self.divergence_interval)
                if self.divergence_interval is not None else None),
            "draft_tokens_proposed": self.draft_tokens_proposed,
            "draft_tokens_accepted": self.draft_tokens_accepted,
            "acceptance_rate": self.acceptance_rate,
            "acceptance_interval": list(self.acceptance_interval),
            "mean_draft_length": self.mean_draft_length,
            "mean_accepted_per_step": self.mean_accepted_per_step,
            "mean_tokens_per_step": self.mean_tokens_per_step,
            "implied_acceptance_probability":
                self.implied_acceptance_probability,
            "wasted_draft_tokens_per_output_token":
                self.wasted_draft_tokens_per_output_token,
            "median_speedup": self.median_speedup,
            "geometric_mean_speedup": self.geometric_mean_speedup,
            "faster_share": self.faster_share,
            "faster_share_interval": list(self.faster_share_interval),
            "target_p95_latency_ms": self.target_p95_latency_ms,
            "speculative_p95_latency_ms":
                self.speculative_p95_latency_ms,
            "by_slice": [row.to_dict() for row in self.by_slice],
            "reasons": list(self.reasons),
        }


def _counts(rows: Sequence[SpeculativeProbe]) -> tuple:
    both_pass = sum(1 for r in rows
                    if r.target_passed and r.speculative_passed)
    target_only = sum(1 for r in rows
                      if r.target_passed and not r.speculative_passed)
    speculative_only = sum(
        1 for r in rows
        if not r.target_passed and r.speculative_passed)
    both_fail = len(rows) - both_pass - target_only - speculative_only
    return both_pass, target_only, speculative_only, both_fail


def _summarise_slice(rows: Sequence[SpeculativeProbe],
                     confidence: float) -> SpeculativeSliceSummary:
    both_pass, target_only, speculative_only, both_fail = _counts(rows)
    n = len(rows)
    measured = [r for r in rows if r.output_match is not None]
    speedups = [r.target_latency_ms / r.speculative_latency_ms
                for r in rows]
    faster = sum(1 for s in speedups if s > 1.0)
    return SpeculativeSliceSummary(
        slice=rows[0].slice, pairs=n,
        target_pass_rate=(both_pass + target_only) / n,
        speculative_pass_rate=(both_pass + speculative_only) / n,
        drop=(target_only - speculative_only) / n,
        drop_interval=_paired_drop_interval(
            both_pass, target_only, speculative_only, both_fail,
            confidence),
        divergence_rate=(
            sum(1 for r in measured if not r.output_match)
            / len(measured) if measured else None),
        acceptance_rate=(
            sum(r.draft_tokens_accepted for r in rows)
            / sum(r.draft_tokens_proposed for r in rows)),
        median_speedup=statistics.median(speedups),
        faster_share=faster / n,
        faster_share_interval=wilson_interval(faster, n, confidence))


def audit_speculative(target: str, speculative: str,
                      probes: Sequence[SpeculativeProbe],
                      thresholds: Optional[SpeculativeThresholds] = None
                      ) -> SpeculativeSummary:
    """Audit one speculative setup against target-only decoding."""
    for name, value in (("target", target),
                        ("speculative", speculative)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")
    limits = thresholds or SpeculativeThresholds()
    rows = list(probes)
    if not rows:
        raise ValueError("probes must not be empty")
    seen = set()
    for row in rows:
        if row.item_id in seen:
            raise ValueError(f"duplicate item_id: {row.item_id!r}")
        seen.add(row.item_id)

    n = len(rows)
    both_pass, target_only, speculative_only, both_fail = _counts(rows)
    target_rate = (both_pass + target_only) / n
    speculative_rate = (both_pass + speculative_only) / n
    drop = target_rate - speculative_rate
    drop_interval = _paired_drop_interval(
        both_pass, target_only, speculative_only, both_fail,
        limits.confidence)
    discordant_p = mcnemar_exact_p(target_only, speculative_only)

    groups: dict[str, list] = {}
    for row in rows:
        groups.setdefault(row.slice, []).append(row)
    by_slice = [_summarise_slice(groups[name], limits.confidence)
                for name in sorted(groups)]

    measured = [r for r in rows if r.output_match is not None]
    divergence_rate = None
    divergence_interval = None
    if measured:
        diverged = sum(1 for r in measured if not r.output_match)
        divergence_rate = diverged / len(measured)
        divergence_interval = wilson_interval(
            diverged, len(measured), limits.confidence)
    divergence_fully_measured = len(measured) == n

    proposed = sum(r.draft_tokens_proposed for r in rows)
    accepted = sum(r.draft_tokens_accepted for r in rows)
    steps = sum(r.verification_steps for r in rows)
    output_tokens = sum(r.output_tokens for r in rows)
    acceptance_rate = accepted / proposed
    acceptance_interval = wilson_interval(
        accepted, proposed, limits.confidence)
    mean_draft_length = proposed / steps
    mean_accepted_per_step = accepted / steps
    mean_tokens_per_step = output_tokens / steps
    implied_alpha = implied_acceptance_probability(
        mean_accepted_per_step, max(1, round(mean_draft_length)))
    wasted = (proposed - accepted) / output_tokens

    speedups = [r.target_latency_ms / r.speculative_latency_ms
                for r in rows]
    median_speedup = statistics.median(speedups)
    geometric_mean_speedup = math.exp(
        sum(math.log(s) for s in speedups) / n)
    faster = sum(1 for s in speedups if s > 1.0)
    faster_share = faster / n
    faster_interval = wilson_interval(faster, n, limits.confidence)
    target_p95 = percentile([r.target_latency_ms for r in rows], 95)
    speculative_p95 = percentile(
        [r.speculative_latency_ms for r in rows], 95)
    benefit_proven = (median_speedup >= limits.min_median_speedup
                      and faster_interval[0] > 0.5)

    reasons: list[str] = []
    divergence_proven = (
        divergence_fully_measured
        and divergence_interval[0] > limits.max_divergence_rate)
    headline_drop_proven = drop_interval[0] > limits.max_quality_drop
    degraded_slices = [
        row for row in by_slice
        if row.pairs >= limits.min_slice_pairs
        and row.drop_interval[0] > limits.max_slice_drop]
    if divergence_proven:
        reasons.append(
            f"greedy outputs diverged from target-only on "
            f"{divergence_rate:.3f} of items, interval lower bound "
            f"{divergence_interval[0]:.3f} exceeds tolerance "
            f"{limits.max_divergence_rate:.3f}: the lossless claim "
            f"is broken whatever the pass rate says, check the "
            f"acceptance rule, bonus token handling, and draft "
            f"state rollback on rejection")
    elif divergence_rate is not None:
        reasons.append(
            f"greedy output divergence {divergence_rate:.3f} over "
            f"{len(measured)} measured items, interval "
            f"[{divergence_interval[0]:.3f}, "
            f"{divergence_interval[1]:.3f}] against tolerance "
            f"{limits.max_divergence_rate:.3f}")
    else:
        reasons.append(
            "output match was not measured, so the lossless claim "
            "is unjudged; a steady pass rate cannot stand in for "
            "identical greedy outputs")
    if headline_drop_proven:
        reasons.append(
            f"paired quality drop {drop:.3f} (target "
            f"{target_rate:.3f}, speculative {speculative_rate:.3f}), "
            f"interval lower bound {drop_interval[0]:.3f} exceeds "
            f"tolerance {limits.max_quality_drop:.3f}")
    for row in degraded_slices:
        reasons.append(
            f"slice {row.slice} drop {row.drop:.3f} over "
            f"{row.pairs} items, interval lower bound "
            f"{row.drop_interval[0]:.3f} exceeds slice tolerance "
            f"{limits.max_slice_drop:.3f}, whatever the headline says")
    if target_only + speculative_only:
        reasons.append(
            f"discordant items: {target_only} passed only "
            f"target-only, {speculative_only} passed only "
            f"speculative (exact McNemar p={discordant_p:.4g})")
    reasons.append(
        f"draft acceptance {acceptance_rate:.3f} "
        f"({accepted} of {proposed} draft tokens, interval "
        f"[{acceptance_interval[0]:.3f}, "
        f"{acceptance_interval[1]:.3f}]), mean draft length "
        f"{mean_draft_length:.2f}, {mean_tokens_per_step:.2f} "
        f"tokens per verification step, implied per-token "
        f"acceptance probability {implied_alpha:.3f} (the raw "
        f"rate understates it, because a draft truncates at its "
        f"first rejection), {wasted:.2f} wasted draft tokens per "
        f"output token")
    reasons.append(
        f"median per-item speedup {median_speedup:.3f}x, "
        f"speculative faster on {faster_share:.3f} of items "
        f"(interval [{faster_interval[0]:.3f}, "
        f"{faster_interval[1]:.3f}]), p95 latency "
        f"{target_p95:.1f}ms to {speculative_p95:.1f}ms")

    slower_slices = [
        row for row in by_slice
        if row.pairs >= limits.min_slice_pairs
        and row.median_speedup < 1.0
        and row.faster_share_interval[1] < 0.5]
    unclear_slower_slices = [
        row for row in by_slice
        if row.pairs >= limits.min_slice_pairs
        and row.median_speedup < 1.0
        and row not in slower_slices]
    for row in slower_slices:
        reasons.append(
            f"slice {row.slice} is slower under speculation: "
            f"median speedup {row.median_speedup:.3f}x, faster on "
            f"{row.faster_share:.3f} of {row.pairs} items, "
            f"acceptance {row.acceptance_rate:.3f}; route it "
            f"around the draft or shorten the draft for it")

    clean_divergence = (
        divergence_fully_measured
        and divergence_interval[1] <= limits.max_divergence_rate)
    clean_headline = drop_interval[1] <= limits.max_quality_drop
    thin_slices = [row for row in by_slice
                   if row.pairs < limits.min_slice_pairs]
    unclear_slices = [
        row for row in by_slice
        if row.pairs >= limits.min_slice_pairs
        and row.drop_interval[1] > limits.max_slice_drop]

    if divergence_proven or headline_drop_proven or degraded_slices:
        verdict = "diverged"
    elif not benefit_proven:
        verdict = "no_benefit"
        reasons.append(
            f"no proven benefit: median speedup "
            f"{median_speedup:.3f}x against a "
            f"{limits.min_median_speedup:.3f}x threshold with a "
            f"clear-majority requirement; acceptance "
            f"{acceptance_rate:.3f} does not pay for the draft "
            f"and verification overhead on this traffic")
    elif slower_slices:
        verdict = "mixed"
        reasons.append(
            "the headline speedup is a traffic mix statement: it "
            "holds only while the slower slice stays a small share "
            "of traffic")
    elif (clean_divergence and clean_headline and not thin_slices
          and not unclear_slices and not unclear_slower_slices
          and n >= limits.min_pairs
          and len(by_slice) >= limits.min_slices):
        verdict = "lossless_and_faster"
        reasons.append(
            f"divergence interval upper bound "
            f"{divergence_interval[1]:.3f} clears tolerance "
            f"{limits.max_divergence_rate:.3f}, quality drop "
            f"interval upper bound {drop_interval[1]:.3f} clears "
            f"{limits.max_quality_drop:.3f} overall and per slice, "
            f"no slice is slower, and the speedup is proven")
    else:
        verdict = "unknown"
        if measured and not divergence_fully_measured:
            reasons.append(
                f"output match measured on only {len(measured)} of "
                f"{n} items, so divergence can neither be cleared "
                f"nor convicted; measure it on every item")
        elif divergence_fully_measured and not clean_divergence:
            reasons.append(
                f"divergence interval upper bound "
                f"{divergence_interval[1]:.3f} does not clear "
                f"tolerance {limits.max_divergence_rate:.3f}: more "
                f"paired items needed, an all-matching sample alone "
                f"needs {pairs_needed_for_divergence_tolerance(limits.max_divergence_rate, limits.confidence)}")
        if not clean_headline:
            reasons.append(
                f"paired quality drop {drop:.3f}, interval "
                f"[{drop_interval[0]:.3f}, {drop_interval[1]:.3f}] "
                f"straddles tolerance {limits.max_quality_drop:.3f}")
        if n < limits.min_pairs:
            reasons.append(
                f"only {n} paired items, below the minimum "
                f"{limits.min_pairs} for a lossless verdict")
        if len(by_slice) < limits.min_slices:
            reasons.append(
                f"only {len(by_slice)} slice(s), below the minimum "
                f"{limits.min_slices}: one task family cannot clear "
                f"a draft model for the others")
        for row in thin_slices:
            reasons.append(
                f"slice {row.slice} has only {row.pairs} items, "
                f"below the minimum {limits.min_slice_pairs} to "
                f"judge it; a thin slice is where low acceptance "
                f"hides")
        for row in unclear_slices:
            if row not in degraded_slices:
                reasons.append(
                    f"slice {row.slice} drop interval "
                    f"[{row.drop_interval[0]:.3f}, "
                    f"{row.drop_interval[1]:.3f}] does not clear "
                    f"slice tolerance {limits.max_slice_drop:.3f}")
        for row in unclear_slower_slices:
            reasons.append(
                f"slice {row.slice} median speedup "
                f"{row.median_speedup:.3f}x is below 1 but the "
                f"faster share interval "
                f"[{row.faster_share_interval[0]:.3f}, "
                f"{row.faster_share_interval[1]:.3f}] does not prove "
                f"it slower; more items in that slice decide it")

    return SpeculativeSummary(
        target=target, speculative=speculative, verdict=verdict,
        pairs=n, target_pass_rate=target_rate,
        speculative_pass_rate=speculative_rate, drop=drop,
        drop_interval=drop_interval, both_pass=both_pass,
        target_only=target_only, speculative_only=speculative_only,
        both_fail=both_fail, discordant_p=discordant_p,
        divergence_measured=len(measured),
        divergence_rate=divergence_rate,
        divergence_interval=divergence_interval,
        draft_tokens_proposed=proposed,
        draft_tokens_accepted=accepted,
        acceptance_rate=acceptance_rate,
        acceptance_interval=acceptance_interval,
        mean_draft_length=mean_draft_length,
        mean_accepted_per_step=mean_accepted_per_step,
        mean_tokens_per_step=mean_tokens_per_step,
        implied_acceptance_probability=implied_alpha,
        wasted_draft_tokens_per_output_token=wasted,
        median_speedup=median_speedup,
        geometric_mean_speedup=geometric_mean_speedup,
        faster_share=faster_share,
        faster_share_interval=faster_interval,
        target_p95_latency_ms=target_p95,
        speculative_p95_latency_ms=speculative_p95,
        by_slice=by_slice, reasons=reasons)


def speculative_markdown(summary: SpeculativeSummary) -> str:
    """Render the audit for a pull request or report."""
    lines = [
        f"## Speculative decoding audit: {summary.speculative} "
        f"against {summary.target}",
        "",
        f"Verdict: **{summary.verdict}**, {summary.pairs} paired "
        f"items.",
        "",
        "| measure | value |",
        "|---|---|",
        f"| target pass rate | {summary.target_pass_rate:.3f} |",
        f"| speculative pass rate | "
        f"{summary.speculative_pass_rate:.3f} |",
        f"| paired quality drop | {summary.drop:.3f} "
        f"[{summary.drop_interval[0]:.3f}, "
        f"{summary.drop_interval[1]:.3f}] |",
    ]
    if summary.divergence_rate is not None:
        lines.append(
            f"| greedy output divergence | "
            f"{summary.divergence_rate:.3f} "
            f"[{summary.divergence_interval[0]:.3f}, "
            f"{summary.divergence_interval[1]:.3f}] over "
            f"{summary.divergence_measured} measured items |")
    else:
        lines.append("| greedy output divergence | not measured |")
    lines += [
        f"| draft acceptance | {summary.acceptance_rate:.3f} "
        f"({summary.draft_tokens_accepted} of "
        f"{summary.draft_tokens_proposed} draft tokens) |",
        f"| tokens per verification step | "
        f"{summary.mean_tokens_per_step:.2f} |",
        f"| implied per-token acceptance probability | "
        f"{summary.implied_acceptance_probability:.3f} |",
        f"| wasted draft tokens per output token | "
        f"{summary.wasted_draft_tokens_per_output_token:.2f} |",
        f"| median speedup | {summary.median_speedup:.3f}x "
        f"(faster on {summary.faster_share:.3f} of items) |",
        f"| p95 latency | {summary.target_p95_latency_ms:.1f}ms "
        f"to {summary.speculative_p95_latency_ms:.1f}ms |",
        "",
        "| slice | items | acceptance | divergence | drop | "
        "median speedup |",
        "|---|---|---|---|---|---|",
    ]
    for row in summary.by_slice:
        divergence = ("not measured" if row.divergence_rate is None
                      else f"{row.divergence_rate:.3f}")
        lines.append(
            f"| {row.slice} | {row.pairs} | "
            f"{row.acceptance_rate:.3f} | {divergence} | "
            f"{row.drop:.3f} [{row.drop_interval[0]:.3f}, "
            f"{row.drop_interval[1]:.3f}] | "
            f"{row.median_speedup:.3f}x |")
    lines += ["", *[f"- {reason}" for reason in summary.reasons], ""]
    return "\n".join(lines)
