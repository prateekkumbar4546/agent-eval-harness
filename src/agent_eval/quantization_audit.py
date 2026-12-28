"""Quantization audit: quality paid for speed or memory, priced.

A quantized checkpoint is usually sold on two numbers, a speedup and
a size, with quality waved through as roughly unchanged. Roughly
hides three failure shapes. The headline pass rate can hold while
one slice collapses, because quantization error is not spread
evenly over tasks: arithmetic, code, and long-context retrieval
often pay first. The pass rate can hold while outputs churn, which
matters when downstream code parses exact formats. And the benefit
can be imaginary: a smaller file that runs no faster on the target
hardware, or a faster kernel whose quality cost buys nothing the
deployment needed.

The audit takes caller measurements, paired by item: the reference
checkpoint and the quantized checkpoint on the same items, pass or
fail on both, a slice label per item, latency per item on both
sides, and optionally whether the two outputs matched and the two
checkpoint sizes in bytes. Nothing here quantizes a model, runs
one, or times one. Latencies must come from the same hardware and
serving settings on both sides, or the speedup measures the setup.

Quality is judged as a paired drop, reference pass rate minus
quantized pass rate, with a Newcombe interval for a paired
difference. Pairing matters because the same item sits on both
sides. The headline and every slice are judged separately: a slice
whose drop interval lower bound exceeds the slice tolerance makes
the verdict degraded even when the headline clears, and a slice too
thin to judge blocks an acceptable verdict instead of being
averaged away. Discordant items split by direction with an exact
McNemar p-value, so a drop built from one-directional losses reads
differently from churn that nets out.

Benefit is a gate, not a footnote. Acceptable requires at least one
proven benefit: a median per-item speedup at or above the threshold
with the quantized side faster on a clear majority of items, or a
checkpoint size saving at or above the threshold. A quantized
checkpoint that is neither faster nor meaningfully smaller returns
``no_benefit`` however clean its quality looks, because it carries
quantization risk for no return. Verdicts are ``acceptable`` only
when the quality interval upper bound clears the tolerance overall
and per slice, on enough items and slices, with a proven benefit;
``degraded`` when a drop is proven past tolerance; ``no_benefit``
when no benefit is proven and quality is not already degraded; and
``unknown`` in between, so a small clean sample reads unknown
rather than proven safe.

Limits, stated plainly: pass or fail is a coarse quality measure,
and a checkpoint can lose calibration, tail behaviour, or rare
capability that the item set never probes. Output match is only as
meaningful as the caller's comparison, exact text for greedy
decoding and something looser for sampled output. Latency medians
say nothing about tail latency under load, batching, or KV cache
pressure at production context lengths; measure those where they
will run. And the audit compares two checkpoints on one item set,
so it cannot say whether a different quantization scheme, group
size, or calibration set would have done better.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .accounting import percentile
from .stats import mcnemar_exact_p, wilson_interval

__all__ = [
    "QuantizationSliceSummary",
    "QuantizationSummary",
    "QuantizationThresholds",
    "QuantizedProbe",
    "audit_quantization",
    "pairs_needed_for_drop_tolerance",
    "quantization_markdown",
]

VERDICTS = ("acceptable", "degraded", "no_benefit", "unknown")


def _check_number(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class QuantizedProbe:
    """One item run on the reference and quantized checkpoints.

    ``slice`` names the task family the item belongs to, for example
    ``"arithmetic"``, ``"code"``, or ``"long_context"``. Any
    non-empty label works; the audit groups by it, and every slice
    is judged on its own. Latencies are per item milliseconds on
    the same hardware and serving settings for both checkpoints.
    ``output_match`` records whether the two outputs matched under
    the caller's comparison, or None when it was not measured.
    """

    item_id: str
    slice: str
    reference_passed: bool
    quantized_passed: bool
    reference_latency_ms: float
    quantized_latency_ms: float
    output_match: Optional[bool] = None

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id:
            raise ValueError("item_id must be a non-empty string")
        if not isinstance(self.slice, str) or not self.slice:
            raise ValueError("slice must be a non-empty string")
        for name in ("reference_passed", "quantized_passed"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        for name in ("reference_latency_ms", "quantized_latency_ms"):
            value = getattr(self, name)
            _check_number(name, value)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.output_match is not None and not isinstance(
                self.output_match, bool):
            raise ValueError("output_match must be a bool or None")


@dataclass(frozen=True)
class QuantizationThresholds:
    """Decision rules, meant to be set before looking at results.

    ``max_quality_drop`` is the largest reference-minus-quantized
    pass rate drop still called acceptable, judged on the interval
    upper bound; ``max_slice_drop`` is the same rule inside one
    slice, usually looser because slices are smaller. A proven
    drop is judged on the interval lower bound, so thin evidence
    lands on unknown from either side. ``min_pairs``,
    ``min_slice_pairs``, and ``min_slices`` gate the acceptable
    verdict only. Benefit needs a median speedup of at least
    ``min_median_speedup`` with the quantized side faster on a
    clear majority of items, or a size saving of at least
    ``min_memory_saving`` as a fraction of the reference size.
    ``max_output_flip_rate`` gates acceptable only when output
    match was measured on every item.
    """

    max_quality_drop: float = 0.02
    max_slice_drop: float = 0.05
    min_pairs: int = 100
    min_slice_pairs: int = 30
    min_slices: int = 2
    min_median_speedup: float = 1.10
    min_memory_saving: float = 0.25
    max_output_flip_rate: float = 0.20
    confidence: float = 0.95

    def __post_init__(self) -> None:
        for name in ("max_quality_drop", "max_slice_drop",
                     "max_output_flip_rate"):
            value = getattr(self, name)
            _check_number(name, value)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1), got {value!r}")
        _check_number("min_median_speedup", self.min_median_speedup)
        if self.min_median_speedup <= 0:
            raise ValueError("min_median_speedup must be positive")
        _check_number("min_memory_saving", self.min_memory_saving)
        if not 0.0 <= self.min_memory_saving < 1.0:
            raise ValueError("min_memory_saving must be in [0, 1)")
        for name in ("min_pairs", "min_slice_pairs", "min_slices"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int")
            if value < 1:
                raise ValueError(f"{name} must be at least 1")
        _check_number("confidence", self.confidence)
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1")


def _paired_drop_interval(both_pass: int, reference_only: int,
                          quantized_only: int, both_fail: int,
                          confidence: float) -> tuple:
    """Newcombe interval for a paired difference of proportions."""
    n = both_pass + reference_only + quantized_only + both_fail
    p_ref = (both_pass + reference_only) / n
    p_quant = (both_pass + quantized_only) / n
    drop = p_ref - p_quant
    lo_r, hi_r = wilson_interval(both_pass + reference_only, n, confidence)
    lo_q, hi_q = wilson_interval(both_pass + quantized_only, n, confidence)
    denom = math.sqrt(
        (both_pass + reference_only) * (quantized_only + both_fail)
        * (both_pass + quantized_only) * (reference_only + both_fail))
    phi = ((both_pass * both_fail - reference_only * quantized_only) / denom
           if denom else 0.0)
    lower_sq = ((p_ref - lo_r) ** 2 + (hi_q - p_quant) ** 2
                - 2 * phi * (p_ref - lo_r) * (hi_q - p_quant))
    upper_sq = ((hi_r - p_ref) ** 2 + (p_quant - lo_q) ** 2
                - 2 * phi * (hi_r - p_ref) * (p_quant - lo_q))
    lower = drop - math.sqrt(max(0.0, lower_sq))
    upper = drop + math.sqrt(max(0.0, upper_sq))
    return (max(-1.0, lower), min(1.0, upper))


def pairs_needed_for_drop_tolerance(max_drop: float = 0.02,
                                    confidence: float = 0.95) -> int:
    """Smallest all-concordant sample whose drop interval clears.

    With every item passing on both checkpoints the drop is zero,
    and ruling out a drop above the tolerance still takes a real
    sample. A planning floor, not a sample size recommendation:
    any discordant items, or a pass rate away from the ceiling,
    need more items than this.
    """
    _check_number("max_drop", max_drop)
    if not 0.0 < max_drop < 1.0:
        raise ValueError(f"max_drop must be in (0, 1), got {max_drop!r}")
    _check_number("confidence", confidence)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    n = 1
    while _paired_drop_interval(n, 0, 0, 0, confidence)[1] > max_drop:
        n += 1
    return n


@dataclass
class QuantizationSliceSummary:
    """The quality drop inside one slice."""

    slice: str
    pairs: int
    reference_pass_rate: float
    quantized_pass_rate: float
    drop: float
    drop_interval: tuple
    reference_only: int
    quantized_only: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice": self.slice,
            "pairs": self.pairs,
            "reference_pass_rate": self.reference_pass_rate,
            "quantized_pass_rate": self.quantized_pass_rate,
            "drop": self.drop,
            "drop_interval": list(self.drop_interval),
            "reference_only": self.reference_only,
            "quantized_only": self.quantized_only,
        }


@dataclass
class QuantizationSummary:
    """The audit result: verdict, drop, benefit, slices, reasons."""

    reference: str
    quantized: str
    verdict: str
    pairs: int
    reference_pass_rate: float
    quantized_pass_rate: float
    drop: float
    drop_interval: tuple
    both_pass: int
    reference_only: int
    quantized_only: int
    both_fail: int
    discordant_p: float
    median_speedup: float
    geometric_mean_speedup: float
    faster_share: float
    faster_share_interval: tuple
    reference_p95_latency_ms: float
    quantized_p95_latency_ms: float
    memory_saving: Optional[float]
    output_flip_rate: Optional[float]
    output_flip_interval: Optional[tuple]
    by_slice: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "quantized": self.quantized,
            "verdict": self.verdict,
            "pairs": self.pairs,
            "reference_pass_rate": self.reference_pass_rate,
            "quantized_pass_rate": self.quantized_pass_rate,
            "drop": self.drop,
            "drop_interval": list(self.drop_interval),
            "both_pass": self.both_pass,
            "reference_only": self.reference_only,
            "quantized_only": self.quantized_only,
            "both_fail": self.both_fail,
            "discordant_p": self.discordant_p,
            "median_speedup": self.median_speedup,
            "geometric_mean_speedup": self.geometric_mean_speedup,
            "faster_share": self.faster_share,
            "faster_share_interval": list(self.faster_share_interval),
            "reference_p95_latency_ms": self.reference_p95_latency_ms,
            "quantized_p95_latency_ms": self.quantized_p95_latency_ms,
            "memory_saving": self.memory_saving,
            "output_flip_rate": self.output_flip_rate,
            "output_flip_interval": (
                list(self.output_flip_interval)
                if self.output_flip_interval is not None else None),
            "by_slice": [row.to_dict() for row in self.by_slice],
            "reasons": list(self.reasons),
        }


def _counts(rows: Sequence[QuantizedProbe]) -> tuple:
    both_pass = sum(1 for r in rows
                    if r.reference_passed and r.quantized_passed)
    reference_only = sum(1 for r in rows
                         if r.reference_passed and not r.quantized_passed)
    quantized_only = sum(1 for r in rows
                         if not r.reference_passed and r.quantized_passed)
    both_fail = len(rows) - both_pass - reference_only - quantized_only
    return both_pass, reference_only, quantized_only, both_fail


def _summarise_slice(rows: Sequence[QuantizedProbe],
                     confidence: float) -> QuantizationSliceSummary:
    both_pass, reference_only, quantized_only, both_fail = _counts(rows)
    n = len(rows)
    return QuantizationSliceSummary(
        slice=rows[0].slice, pairs=n,
        reference_pass_rate=(both_pass + reference_only) / n,
        quantized_pass_rate=(both_pass + quantized_only) / n,
        drop=(reference_only - quantized_only) / n,
        drop_interval=_paired_drop_interval(
            both_pass, reference_only, quantized_only, both_fail,
            confidence),
        reference_only=reference_only, quantized_only=quantized_only)


def audit_quantization(reference: str, quantized: str,
                       probes: Sequence[QuantizedProbe],
                       reference_bytes: Optional[int] = None,
                       quantized_bytes: Optional[int] = None,
                       thresholds: Optional[QuantizationThresholds] = None
                       ) -> QuantizationSummary:
    """Audit one quantized checkpoint against its reference."""
    for name, value in (("reference", reference), ("quantized", quantized)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")
    if (reference_bytes is None) != (quantized_bytes is None):
        raise ValueError(
            "reference_bytes and quantized_bytes must be given together")
    memory_saving = None
    if reference_bytes is not None:
        for name, value in (("reference_bytes", reference_bytes),
                            ("quantized_bytes", quantized_bytes)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        memory_saving = 1.0 - quantized_bytes / reference_bytes

    limits = thresholds or QuantizationThresholds()
    rows = list(probes)
    if not rows:
        raise ValueError("probes must not be empty")
    seen = set()
    for row in rows:
        if row.item_id in seen:
            raise ValueError(f"duplicate item_id: {row.item_id!r}")
        seen.add(row.item_id)

    n = len(rows)
    both_pass, reference_only, quantized_only, both_fail = _counts(rows)
    reference_rate = (both_pass + reference_only) / n
    quantized_rate = (both_pass + quantized_only) / n
    drop = reference_rate - quantized_rate
    drop_interval = _paired_drop_interval(
        both_pass, reference_only, quantized_only, both_fail,
        limits.confidence)
    discordant_p = mcnemar_exact_p(reference_only, quantized_only)

    groups: dict[str, list] = {}
    for row in rows:
        groups.setdefault(row.slice, []).append(row)
    by_slice = [_summarise_slice(groups[name], limits.confidence)
                for name in sorted(groups)]

    speedups = [r.reference_latency_ms / r.quantized_latency_ms
                for r in rows]
    median_speedup = statistics.median(speedups)
    geometric_mean_speedup = math.exp(
        sum(math.log(s) for s in speedups) / n)
    faster = sum(1 for s in speedups if s > 1.0)
    faster_share = faster / n
    faster_interval = wilson_interval(faster, n, limits.confidence)
    reference_p95 = percentile(
        [r.reference_latency_ms for r in rows], 95)
    quantized_p95 = percentile(
        [r.quantized_latency_ms for r in rows], 95)

    measured = [r for r in rows if r.output_match is not None]
    output_flip_rate = None
    output_flip_interval = None
    if measured:
        flips = sum(1 for r in measured if not r.output_match)
        output_flip_rate = flips / len(measured)
        output_flip_interval = wilson_interval(
            flips, len(measured), limits.confidence)

    speedup_proven = (median_speedup >= limits.min_median_speedup
                      and faster_interval[0] > 0.5)
    memory_proven = (memory_saving is not None
                     and memory_saving >= limits.min_memory_saving)
    benefit_proven = speedup_proven or memory_proven

    reasons: list[str] = []
    degraded_slices = [
        row for row in by_slice
        if row.pairs >= limits.min_slice_pairs
        and row.drop_interval[0] > limits.max_slice_drop]
    headline_degraded = drop_interval[0] > limits.max_quality_drop
    if headline_degraded:
        reasons.append(
            f"paired quality drop {drop:.3f} (reference "
            f"{reference_rate:.3f}, quantized {quantized_rate:.3f}), "
            f"interval lower bound {drop_interval[0]:.3f} exceeds "
            f"tolerance {limits.max_quality_drop:.3f}")
    for row in degraded_slices:
        reasons.append(
            f"slice {row.slice} drop {row.drop:.3f} over {row.pairs} "
            f"items, interval lower bound {row.drop_interval[0]:.3f} "
            f"exceeds slice tolerance {limits.max_slice_drop:.3f}, "
            f"whatever the headline says")
    if reference_only + quantized_only:
        reasons.append(
            f"discordant items: {reference_only} passed only on the "
            f"reference, {quantized_only} passed only quantized "
            f"(exact McNemar p={discordant_p:.4g})")
    reasons.append(
        f"median per-item speedup {median_speedup:.3f}x, quantized "
        f"faster on {faster_share:.3f} of items (interval "
        f"[{faster_interval[0]:.3f}, {faster_interval[1]:.3f}]), "
        f"p95 latency {reference_p95:.1f}ms to {quantized_p95:.1f}ms")
    if memory_saving is not None:
        reasons.append(
            f"checkpoint size saving {memory_saving:.3f} of the "
            f"reference size")
    if output_flip_rate is not None:
        reasons.append(
            f"output flip rate {output_flip_rate:.3f} over "
            f"{len(measured)} measured items, interval "
            f"[{output_flip_interval[0]:.3f}, "
            f"{output_flip_interval[1]:.3f}]")
    else:
        reasons.append(
            "output match was not measured, so output churn is "
            "unjudged; pass or fail can hold while formats change")

    clean_headline = drop_interval[1] <= limits.max_quality_drop
    thin_slices = [row for row in by_slice
                   if row.pairs < limits.min_slice_pairs]
    unclear_slices = [
        row for row in by_slice
        if row.pairs >= limits.min_slice_pairs
        and row.drop_interval[1] > limits.max_slice_drop]
    flip_clear = (
        not measured
        or (len(measured) == n
            and output_flip_interval[1] <= limits.max_output_flip_rate))
    flip_proven_bad = (
        len(measured) == n and output_flip_interval is not None
        and output_flip_interval[0] > limits.max_output_flip_rate)

    if headline_degraded or degraded_slices or flip_proven_bad:
        verdict = "degraded"
        if flip_proven_bad and not (headline_degraded or degraded_slices):
            reasons.append(
                f"output flip interval lower bound "
                f"{output_flip_interval[0]:.3f} exceeds tolerance "
                f"{limits.max_output_flip_rate:.3f}: the pass rate "
                f"held while the outputs changed")
    elif not benefit_proven:
        verdict = "no_benefit"
        reasons.append(
            f"no proven benefit: median speedup {median_speedup:.3f}x "
            f"against a {limits.min_median_speedup:.3f}x threshold "
            f"with a clear-majority requirement, and "
            + (f"size saving {memory_saving:.3f} against "
               f"{limits.min_memory_saving:.3f}"
               if memory_saving is not None
               else "no checkpoint sizes supplied")
            + "; quantization risk with no return")
    elif (clean_headline and not thin_slices and not unclear_slices
          and n >= limits.min_pairs
          and len(by_slice) >= limits.min_slices and flip_clear):
        verdict = "acceptable"
        reasons.append(
            f"paired quality drop interval upper bound "
            f"{drop_interval[1]:.3f} clears tolerance "
            f"{limits.max_quality_drop:.3f}, every slice clears "
            f"{limits.max_slice_drop:.3f}, and the benefit is proven")
    else:
        verdict = "unknown"
        if not clean_headline:
            reasons.append(
                f"paired quality drop {drop:.3f}, interval "
                f"[{drop_interval[0]:.3f}, {drop_interval[1]:.3f}] "
                f"straddles tolerance {limits.max_quality_drop:.3f}: "
                f"more paired items needed, an all-concordant sample "
                f"alone needs {pairs_needed_for_drop_tolerance(limits.max_quality_drop, limits.confidence)}")
        if n < limits.min_pairs:
            reasons.append(
                f"only {n} paired items, below the minimum "
                f"{limits.min_pairs} for an acceptable verdict")
        if len(by_slice) < limits.min_slices:
            reasons.append(
                f"only {len(by_slice)} slice(s), below the minimum "
                f"{limits.min_slices}: one task family cannot clear "
                f"a checkpoint for the others")
        for row in thin_slices:
            reasons.append(
                f"slice {row.slice} has only {row.pairs} items, "
                f"below the minimum {limits.min_slice_pairs} to "
                f"judge it; a thin slice is where a collapse hides")
        for row in unclear_slices:
            if row not in degraded_slices:
                reasons.append(
                    f"slice {row.slice} drop interval "
                    f"[{row.drop_interval[0]:.3f}, "
                    f"{row.drop_interval[1]:.3f}] does not clear "
                    f"slice tolerance {limits.max_slice_drop:.3f}")
        if measured and len(measured) < n:
            reasons.append(
                f"output match measured on only {len(measured)} of "
                f"{n} items, so output churn cannot be cleared")
        elif measured and not flip_clear:
            reasons.append(
                f"output flip interval upper bound "
                f"{output_flip_interval[1]:.3f} does not clear "
                f"tolerance {limits.max_output_flip_rate:.3f}")

    return QuantizationSummary(
        reference=reference, quantized=quantized, verdict=verdict,
        pairs=n, reference_pass_rate=reference_rate,
        quantized_pass_rate=quantized_rate, drop=drop,
        drop_interval=drop_interval, both_pass=both_pass,
        reference_only=reference_only, quantized_only=quantized_only,
        both_fail=both_fail, discordant_p=discordant_p,
        median_speedup=median_speedup,
        geometric_mean_speedup=geometric_mean_speedup,
        faster_share=faster_share, faster_share_interval=faster_interval,
        reference_p95_latency_ms=reference_p95,
        quantized_p95_latency_ms=quantized_p95,
        memory_saving=memory_saving,
        output_flip_rate=output_flip_rate,
        output_flip_interval=output_flip_interval,
        by_slice=by_slice, reasons=reasons)


def quantization_markdown(summary: QuantizationSummary) -> str:
    """Render the audit for a pull request or report."""
    lines = [
        f"## Quantization audit: {summary.quantized} against "
        f"{summary.reference}",
        "",
        f"Verdict: **{summary.verdict}**, {summary.pairs} paired items.",
        "",
        "| measure | value |",
        "|---|---|",
        f"| reference pass rate | {summary.reference_pass_rate:.3f} |",
        f"| quantized pass rate | {summary.quantized_pass_rate:.3f} |",
        f"| paired quality drop | {summary.drop:.3f} "
        f"[{summary.drop_interval[0]:.3f}, "
        f"{summary.drop_interval[1]:.3f}] |",
        f"| discordant items | {summary.reference_only} reference "
        f"only, {summary.quantized_only} quantized only "
        f"(p={summary.discordant_p:.4g}) |",
        f"| median speedup | {summary.median_speedup:.3f}x "
        f"(faster on {summary.faster_share:.3f} of items) |",
        f"| p95 latency | {summary.reference_p95_latency_ms:.1f}ms "
        f"to {summary.quantized_p95_latency_ms:.1f}ms |",
    ]
    if summary.memory_saving is not None:
        lines.append(
            f"| checkpoint size saving | {summary.memory_saving:.3f} |")
    if summary.output_flip_rate is not None:
        lines.append(
            f"| output flip rate | {summary.output_flip_rate:.3f} "
            f"[{summary.output_flip_interval[0]:.3f}, "
            f"{summary.output_flip_interval[1]:.3f}] |")
    lines += [
        "",
        "| slice | items | reference | quantized | drop |",
        "|---|---|---|---|---|",
    ]
    for row in summary.by_slice:
        lines.append(
            f"| {row.slice} | {row.pairs} | "
            f"{row.reference_pass_rate:.3f} | "
            f"{row.quantized_pass_rate:.3f} | {row.drop:.3f} "
            f"[{row.drop_interval[0]:.3f}, {row.drop_interval[1]:.3f}] |")
    lines += ["", *[f"- {reason}" for reason in summary.reasons], ""]
    return "\n".join(lines)
