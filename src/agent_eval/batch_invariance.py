"""Batch invariance audit: the same prompt is not the same computation.

An eval usually runs one request at a time, or at whatever batch size
the harness defaults to. Production serving batches: continuous
batching packs unrelated requests together, kernels reduce in an
order that depends on the batch shape, padding and chunked prefill
change the arithmetic, and a greedy decode that was deterministic
alone can pick a different token when a near tie is rounded the
other way. One different token early in a long answer is a different
answer. So a score measured at batch size 1 is a claim about batch
size 1, and it transfers to a batched deployment only if somebody
checked.

Repeatability cannot see this. It repeats the same conditions and
measures flip noise; here the condition itself changes and everything
else is held fixed. The audit pairs the same task across batch sizes
under greedy decoding and asks two questions per batch size:

- Outcome flips. How often does pass become fail, or fail become
  pass, against the reference batch? The two directions are reported
  separately with an exact McNemar p-value, because symmetric flips
  read as numerical noise while one-directional flips read as the
  batch quietly making the model worse (or better, which is just as
  much a transfer problem for a gate calibrated at the reference).
- Output divergence. When the caller records a hash of each output,
  how often is the text itself different, pass or fail aside? A flat
  pass rate with a fifth of the outputs rewritten is not invariance;
  it is luck that the rewrites landed on the same side of the
  grader, and the next suite may not be lucky.

A batch size reads ``invariant`` only when the upper Wilson bound on
the flip rate clears the tolerance (0.02 by default) and, where
output hashes were recorded for enough pairs, the divergence bound
clears its tolerance too (0.05 by default). It reads ``variant`` when
a lower bound already exceeds a tolerance, which is definitive even
on a thin or partial pairing. Anything else is ``unknown``: too few
pairs, too many tasks missing on one side, an interval straddling
the tolerance, or sampled decoding, where flips are expected and
blaming the batch would be a category error. Zero flips in 30 pairs
is unknown, not invariant, because the interval still allows a flip
rate near 0.11.

The invariant batch ceiling is the largest tested batch size such
that every tested size up to it is invariant, the same prefix rule
the effective context audit uses. A larger size reading invariant
after a smaller one failed is reported as non-monotonic rather than
averaged into a claim. ``audit_batch_claim`` judges a statement of
the form "scores hold up to batch N" and refuses to extrapolate past
the largest size tested.

Sample size is part of the audit. Ruling out a flip rate above 0.02
at 95 percent confidence takes 189 pairs even with zero flips, so a
50 task suite cannot certify invariance at that tolerance no matter
how clean it looks. ``pairs_needed_for_tolerance`` states the number
before the inference budget is spent.

Limits, stated plainly: batch size is a summary of the batch, not
the batch. Two batches of 32 with different neighbours, sequence
lengths, or positions in the batch are different computations, and
this audit averages over whatever compositions the caller ran.
Pairing is by task, so a task whose prompt changed between sizes is
a caller error the audit cannot detect. Hashes compare exact text,
so harmless formatting drift counts as divergence; normalise before
hashing if that matters. And invariance at the sizes tested says
nothing about sizes between or past them beyond the prefix rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .stats import mcnemar_exact_p, wilson_interval

__all__ = [
    "BatchClaimAudit",
    "BatchInvarianceSummary",
    "BatchInvarianceThresholds",
    "BatchProbe",
    "BatchSizeSummary",
    "audit_batch_claim",
    "batch_invariance_markdown",
    "pairs_needed_for_tolerance",
    "summarise_batch_invariance",
]

BATCH_STATUSES = ("invariant", "variant", "unknown")
CLAIM_VERDICTS = ("supported", "overstated", "unknown")


def _check_fraction(name: str, value: Any, *, allow_zero: bool = True) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    low_ok = value >= 0.0 if allow_zero else value > 0.0
    if not low_ok or value > 1.0:
        bound = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{name} must be in {bound}, got {value!r}")


@dataclass(frozen=True)
class BatchProbe:
    """One caller measurement: a task run at one batch size.

    ``output_hash`` is any stable digest of the output text the
    caller chose to record; only equality is used. ``temperature``
    records the decoding temperature, because the audit only means
    something under greedy decoding: at temperature above zero the
    same batch twice already flips answers. ``score`` is optional
    partial credit, reported as a paired mean delta and never gated.
    """

    task_id: str
    batch_size: int
    passed: bool
    output_hash: Optional[str] = None
    temperature: float = 0.0
    score: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id:
            raise ValueError("task_id must be a non-empty string")
        if isinstance(self.batch_size, bool) or not isinstance(
                self.batch_size, int):
            raise ValueError(
                f"batch_size must be an int, got {self.batch_size!r}")
        if self.batch_size < 1:
            raise ValueError(
                f"batch_size must be at least 1, got {self.batch_size}")
        if not isinstance(self.passed, bool):
            raise ValueError(f"passed must be a bool, got {self.passed!r}")
        if self.output_hash is not None and (
                not isinstance(self.output_hash, str)
                or not self.output_hash):
            raise ValueError("output_hash must be a non-empty string or None")
        if isinstance(self.temperature, bool) or not isinstance(
                self.temperature, (int, float)):
            raise ValueError(
                f"temperature must be a number, got {self.temperature!r}")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(
                f"temperature must be finite and non-negative, "
                f"got {self.temperature!r}")
        if self.score is not None:
            _check_fraction("score", self.score)


@dataclass(frozen=True)
class BatchInvarianceThresholds:
    """Decision rules, meant to be set before looking at the results.

    ``max_flip_rate`` is the largest pass/fail flip rate against the
    reference batch the caller will still call invariant, judged on
    the interval upper bound. ``max_output_divergence`` is the same
    for exact output text where hashes were recorded.
    ``min_pairs`` is the smallest pairing the audit will judge at
    all, and ``min_coverage`` is the smallest share of reference
    tasks that must also appear at a batch size before the pairing
    speaks for the suite. A definitive variant verdict stands even
    below either minimum; the minimums only block certifying
    invariance on thin evidence.
    """

    max_flip_rate: float = 0.02
    max_output_divergence: float = 0.05
    min_pairs: int = 30
    min_coverage: float = 0.90
    confidence: float = 0.95

    def __post_init__(self) -> None:
        _check_fraction("max_flip_rate", self.max_flip_rate,
                        allow_zero=False)
        _check_fraction("max_output_divergence",
                        self.max_output_divergence, allow_zero=False)
        if isinstance(self.min_pairs, bool) or not isinstance(
                self.min_pairs, int):
            raise ValueError("min_pairs must be an int")
        if self.min_pairs < 1:
            raise ValueError("min_pairs must be at least 1")
        _check_fraction("min_coverage", self.min_coverage,
                        allow_zero=False)
        if isinstance(self.confidence, bool) or not isinstance(
                self.confidence, (int, float)):
            raise ValueError("confidence must be a number")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1")


def pairs_needed_for_tolerance(max_flip_rate: float = 0.02,
                               confidence: float = 0.95) -> int:
    """Smallest zero-flip pairing whose Wilson upper bound clears.

    This is a floor on planning, not a sample size recommendation: a
    pairing with any flips needs more pairs than this to read
    invariant, and the number says nothing about which tasks the
    pairs should span.
    """
    _check_fraction("max_flip_rate", max_flip_rate, allow_zero=False)
    if max_flip_rate >= 1.0:
        raise ValueError(
            "a tolerance of 1.0 certifies nothing and needs no pairs")
    n = 1
    while wilson_interval(0, n, confidence)[1] > max_flip_rate:
        n += 1
    return n


@dataclass(frozen=True)
class BatchSizeSummary:
    """One batch size paired against the reference batch."""

    batch_size: int
    pairs: int
    coverage: float
    reference_pass_rate: Optional[float]
    pass_rate: Optional[float]
    flips: int
    pass_to_fail: int
    fail_to_pass: int
    flip_rate: Optional[float]
    flip_ci_lo: Optional[float]
    flip_ci_hi: Optional[float]
    mcnemar_p: Optional[float]
    hashed_pairs: int
    diverged: int
    divergence_rate: Optional[float]
    divergence_ci_lo: Optional[float]
    divergence_ci_hi: Optional[float]
    mean_score_delta: Optional[float]
    status: str
    basis: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "pairs": self.pairs,
            "coverage": self.coverage,
            "reference_pass_rate": self.reference_pass_rate,
            "pass_rate": self.pass_rate,
            "flips": self.flips,
            "pass_to_fail": self.pass_to_fail,
            "fail_to_pass": self.fail_to_pass,
            "flip_rate": self.flip_rate,
            "flip_ci_lo": self.flip_ci_lo,
            "flip_ci_hi": self.flip_ci_hi,
            "mcnemar_p": self.mcnemar_p,
            "hashed_pairs": self.hashed_pairs,
            "diverged": self.diverged,
            "divergence_rate": self.divergence_rate,
            "divergence_ci_lo": self.divergence_ci_lo,
            "divergence_ci_hi": self.divergence_ci_hi,
            "mean_score_delta": self.mean_score_delta,
            "status": self.status,
            "basis": self.basis,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class BatchInvarianceSummary:
    """Every tested batch size against the reference, plus the ceiling."""

    name: str
    thresholds: BatchInvarianceThresholds
    reference_batch_size: int
    reference_tasks: int
    greedy: bool
    sizes: tuple[BatchSizeSummary, ...]
    invariant_up_to: Optional[int]
    reasons: tuple[str, ...]

    def size(self, batch_size: int) -> Optional[BatchSizeSummary]:
        for entry in self.sizes:
            if entry.batch_size == batch_size:
                return entry
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_flip_rate": self.thresholds.max_flip_rate,
            "max_output_divergence": (
                self.thresholds.max_output_divergence),
            "min_pairs": self.thresholds.min_pairs,
            "min_coverage": self.thresholds.min_coverage,
            "confidence": self.thresholds.confidence,
            "reference_batch_size": self.reference_batch_size,
            "reference_tasks": self.reference_tasks,
            "greedy": self.greedy,
            "invariant_up_to": self.invariant_up_to,
            "reasons": list(self.reasons),
            "sizes": [entry.to_dict() for entry in self.sizes],
        }


@dataclass(frozen=True)
class BatchClaimAudit:
    """A "scores hold up to batch N" claim judged against the probes."""

    name: str
    claimed_max_batch: int
    verdict: str
    invariant_up_to: Optional[int]
    reasons: tuple[str, ...]
    summary: BatchInvarianceSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "claimed_max_batch": self.claimed_max_batch,
            "verdict": self.verdict,
            "invariant_up_to": self.invariant_up_to,
            "reasons": list(self.reasons),
            "summary": self.summary.to_dict(),
        }


def _validate_probes(probes: Sequence[BatchProbe]) -> list[BatchProbe]:
    probes = list(probes)
    if not probes:
        raise ValueError("at least one probe is required")
    seen: set[tuple[str, int]] = set()
    for probe in probes:
        if not isinstance(probe, BatchProbe):
            raise ValueError(f"probes must be BatchProbe, got {probe!r}")
        key = (probe.task_id, probe.batch_size)
        if key in seen:
            raise ValueError(
                f"duplicate probe for task {probe.task_id!r} at batch "
                f"size {probe.batch_size}: repeats at one size belong "
                f"to repeatability analysis, aggregate before pairing")
        seen.add(key)
    return probes


def _summarise_size(batch_size: int,
                    reference: dict[str, BatchProbe],
                    at_size: dict[str, BatchProbe],
                    greedy: bool,
                    thresholds: BatchInvarianceThresholds
                    ) -> BatchSizeSummary:
    paired_ids = sorted(set(reference) & set(at_size))
    pairs = len(paired_ids)
    coverage = pairs / len(reference) if reference else 0.0
    pass_to_fail = sum(1 for t in paired_ids
                       if reference[t].passed and not at_size[t].passed)
    fail_to_pass = sum(1 for t in paired_ids
                       if not reference[t].passed and at_size[t].passed)
    flips = pass_to_fail + fail_to_pass
    hashed = [t for t in paired_ids
              if reference[t].output_hash is not None
              and at_size[t].output_hash is not None]
    diverged = sum(1 for t in hashed
                   if reference[t].output_hash != at_size[t].output_hash)
    scored = [t for t in paired_ids
              if reference[t].score is not None
              and at_size[t].score is not None]
    mean_score_delta = (
        sum(at_size[t].score - reference[t].score for t in scored)
        / len(scored)) if scored else None

    if pairs:
        flip_lo, flip_hi = wilson_interval(flips, pairs,
                                           thresholds.confidence)
        flip_rate: Optional[float] = flips / pairs
        reference_rate: Optional[float] = (
            sum(1 for t in paired_ids if reference[t].passed) / pairs)
        pass_rate: Optional[float] = (
            sum(1 for t in paired_ids if at_size[t].passed) / pairs)
        mcnemar_p: Optional[float] = mcnemar_exact_p(pass_to_fail,
                                                     fail_to_pass)
    else:
        flip_lo = flip_hi = flip_rate = None
        reference_rate = pass_rate = mcnemar_p = None
    if hashed:
        div_lo, div_hi = wilson_interval(diverged, len(hashed),
                                         thresholds.confidence)
        div_rate: Optional[float] = diverged / len(hashed)
    else:
        div_lo = div_hi = div_rate = None

    basis = "output and outcome" if hashed else "outcome only"
    reasons: list[str] = []
    definitive = []
    if flip_lo is not None and flip_lo > thresholds.max_flip_rate:
        definitive.append(
            f"batch {batch_size} flips {flips}/{pairs} outcomes "
            f"against the reference ({pass_to_fail} pass to fail, "
            f"{fail_to_pass} fail to pass), interval lower bound "
            f"{flip_lo:.3f} above the {thresholds.max_flip_rate:.3f} "
            f"flip tolerance")
    if div_lo is not None and div_lo > thresholds.max_output_divergence:
        definitive.append(
            f"batch {batch_size} rewrites {diverged}/{len(hashed)} "
            f"outputs against the reference, interval lower bound "
            f"{div_lo:.3f} above the "
            f"{thresholds.max_output_divergence:.3f} divergence "
            f"tolerance, whatever the pass rate did")

    if not greedy:
        status = "unknown"
        reasons.append(
            "probes were not all greedy (temperature above zero), so "
            "flips are expected from sampling and cannot be blamed "
            "on batching")
        reasons.extend(definitive)
    elif definitive:
        status = "variant"
        reasons.extend(definitive)
    else:
        blockers: list[str] = []
        if pairs < thresholds.min_pairs:
            blockers.append(
                f"batch {batch_size} pairs {pairs} tasks with the "
                f"reference, under the {thresholds.min_pairs} minimum "
                f"to judge")
        if coverage < thresholds.min_coverage:
            blockers.append(
                f"batch {batch_size} covers {coverage:.1%} of "
                f"reference tasks, under the "
                f"{thresholds.min_coverage:.0%} minimum, so the "
                f"pairing does not speak for the suite")
        if flip_hi is not None and flip_hi > thresholds.max_flip_rate:
            blockers.append(
                f"batch {batch_size} flips {flips}/{pairs} outcomes, "
                f"interval upper bound {flip_hi:.3f} above the "
                f"{thresholds.max_flip_rate:.3f} flip tolerance: "
                f"invariance is not ruled in at this size")
        if hashed and len(hashed) < thresholds.min_coverage * pairs:
            blockers.append(
                f"output hashes cover {len(hashed)}/{pairs} pairs at "
                f"batch {batch_size}; a selected subset cannot "
                f"certify output invariance")
        elif div_hi is not None and (
                div_hi > thresholds.max_output_divergence):
            blockers.append(
                f"batch {batch_size} rewrites {diverged}/"
                f"{len(hashed)} outputs, interval upper bound "
                f"{div_hi:.3f} above the "
                f"{thresholds.max_output_divergence:.3f} divergence "
                f"tolerance")
        if blockers:
            status = "unknown"
            reasons.extend(blockers)
        else:
            status = "invariant"
            reasons.append(
                f"batch {batch_size} flips {flips}/{pairs} outcomes, "
                f"interval upper bound {flip_hi:.3f} within the "
                f"{thresholds.max_flip_rate:.3f} flip tolerance")
            if hashed:
                reasons.append(
                    f"batch {batch_size} rewrites {diverged}/"
                    f"{len(hashed)} outputs, interval upper bound "
                    f"{div_hi:.3f} within the "
                    f"{thresholds.max_output_divergence:.3f} "
                    f"divergence tolerance")
            else:
                reasons.append(
                    "no output hashes were recorded, so invariant "
                    "here means outcomes only; the text itself was "
                    "not checked")

    return BatchSizeSummary(
        batch_size=batch_size,
        pairs=pairs,
        coverage=coverage,
        reference_pass_rate=reference_rate,
        pass_rate=pass_rate,
        flips=flips,
        pass_to_fail=pass_to_fail,
        fail_to_pass=fail_to_pass,
        flip_rate=flip_rate,
        flip_ci_lo=flip_lo,
        flip_ci_hi=flip_hi,
        mcnemar_p=mcnemar_p,
        hashed_pairs=len(hashed),
        diverged=diverged,
        divergence_rate=div_rate,
        divergence_ci_lo=div_lo,
        divergence_ci_hi=div_hi,
        mean_score_delta=mean_score_delta,
        status=status,
        basis=basis,
        reasons=tuple(reasons),
    )


def summarise_batch_invariance(
        name: str, probes: Sequence[BatchProbe],
        thresholds: Optional[BatchInvarianceThresholds] = None
        ) -> BatchInvarianceSummary:
    """Pair every tested batch size against the smallest one tested."""
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    thresholds = thresholds or BatchInvarianceThresholds()
    probes = _validate_probes(probes)

    by_size: dict[int, dict[str, BatchProbe]] = {}
    for probe in probes:
        by_size.setdefault(probe.batch_size, {})[probe.task_id] = probe
    reference_size = min(by_size)
    reference = by_size[reference_size]
    greedy = all(p.temperature == 0.0 for p in probes)

    sizes = tuple(
        _summarise_size(size, reference, by_size[size], greedy,
                        thresholds)
        for size in sorted(by_size) if size != reference_size)

    reasons: list[str] = []
    if reference_size != 1:
        reasons.append(
            f"the reference batch is {reference_size}, not 1, so "
            f"invariance is judged against an already batched run")
    if not sizes:
        reasons.append(
            "only the reference batch size was tested, so nothing "
            "about batching is established")
    invariant_up_to: Optional[int] = None
    stopped = False
    for entry in sizes:
        if entry.status == "invariant" and not stopped:
            invariant_up_to = entry.batch_size
        elif entry.status == "invariant" and stopped:
            reasons.append(
                f"batch {entry.batch_size} reads invariant after a "
                f"smaller size did not; the ceiling stays at the "
                f"prefix that holds throughout, and the grid is "
                f"non-monotonic")
        elif not stopped:
            stopped = True
            if invariant_up_to is None:
                reasons.append(
                    f"the smallest tested size past the reference, "
                    f"batch {entry.batch_size}, reads {entry.status}, "
                    f"so no invariant ceiling is established")
            else:
                reasons.append(
                    f"batch {entry.batch_size} reads {entry.status}; "
                    f"scores are invariant up to batch "
                    f"{invariant_up_to}")
    if invariant_up_to is not None and not stopped:
        reasons.append(
            f"every tested size reads invariant; scores are "
            f"invariant up to at least batch {invariant_up_to}, the "
            f"largest tested")

    return BatchInvarianceSummary(
        name=name,
        thresholds=thresholds,
        reference_batch_size=reference_size,
        reference_tasks=len(reference),
        greedy=greedy,
        sizes=sizes,
        invariant_up_to=invariant_up_to,
        reasons=tuple(reasons),
    )


def audit_batch_claim(
        name: str, probes: Sequence[BatchProbe], claimed_max_batch: int,
        thresholds: Optional[BatchInvarianceThresholds] = None
        ) -> BatchClaimAudit:
    """Judge a "scores hold up to batch N" claim against probe evidence."""
    if isinstance(claimed_max_batch, bool) or not isinstance(
            claimed_max_batch, int):
        raise ValueError(
            f"claimed_max_batch must be an int, got {claimed_max_batch!r}")
    if claimed_max_batch < 1:
        raise ValueError(
            f"claimed_max_batch must be at least 1, got {claimed_max_batch}")
    summary = summarise_batch_invariance(name, probes, thresholds)
    reasons: list[str] = []

    if claimed_max_batch <= summary.reference_batch_size:
        reasons.append(
            f"the claim of batch {claimed_max_batch} does not reach "
            f"past the reference batch "
            f"{summary.reference_batch_size}, so there is no batching "
            f"claim to judge")
        verdict = "unknown"
    else:
        failing = [e for e in summary.sizes
                   if e.batch_size <= claimed_max_batch
                   and e.status == "variant"]
        if failing:
            first = failing[0]
            reasons.append(
                f"batch {first.batch_size}, at or below the claimed "
                f"{claimed_max_batch}, reads variant")
            reasons.extend(first.reasons)
            verdict = "overstated"
        else:
            at_or_past = [e for e in summary.sizes
                          if e.batch_size >= claimed_max_batch]
            if not at_or_past:
                largest = (summary.sizes[-1].batch_size if summary.sizes
                           else summary.reference_batch_size)
                reasons.append(
                    f"the claim of batch {claimed_max_batch} runs past "
                    f"the largest tested size, {largest}; smaller "
                    f"sizes holding does not establish the claim")
                verdict = "unknown"
            else:
                deciding = at_or_past[0]
                unjudged = [e for e in summary.sizes
                            if e.batch_size <= deciding.batch_size
                            and e.status == "unknown"]
                if deciding.status == "variant":
                    reasons.append(
                        f"the claim of batch {claimed_max_batch} was "
                        f"not tested directly and the next tested "
                        f"size, batch {deciding.batch_size}, reads "
                        f"variant")
                    reasons.extend(deciding.reasons)
                    verdict = "unknown"
                elif unjudged:
                    first = unjudged[0]
                    reasons.append(
                        f"batch {first.batch_size} reads unknown, so "
                        f"the claim of batch {claimed_max_batch} "
                        f"cannot be judged on this grid")
                    reasons.extend(first.reasons)
                    verdict = "unknown"
                else:
                    reasons.append(
                        f"batch {deciding.batch_size} reads invariant "
                        f"and no tested size up to it was variant or "
                        f"unjudged")
                    verdict = "supported"

    return BatchClaimAudit(
        name=name,
        claimed_max_batch=claimed_max_batch,
        verdict=verdict,
        invariant_up_to=summary.invariant_up_to,
        reasons=tuple(reasons),
        summary=summary,
    )


def batch_invariance_markdown(audit: BatchClaimAudit) -> str:
    """Render a claim audit as a markdown table for a pull request."""
    summary = audit.summary
    lines = [
        f"## Batch invariance audit: {audit.name}",
        "",
        f"Claimed up to batch {audit.claimed_max_batch}. "
        f"Verdict: **{audit.verdict}**. "
        f"Invariant up to: "
        f"{audit.invariant_up_to if audit.invariant_up_to is not None else 'not established'}"
        f"{'' if audit.invariant_up_to is None else ' (largest tested size in the invariant prefix)'}. "
        f"Reference batch {summary.reference_batch_size}, "
        f"{summary.reference_tasks} tasks, "
        f"{'greedy' if summary.greedy else 'sampled'} decoding.",
        "",
        "| Batch | Pairs | Pass rate (ref to batch) | Flips | "
        "Outputs rewritten | Status |",
        "| ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for entry in summary.sizes:
        if entry.pairs:
            rates = (f"{entry.reference_pass_rate:.3f} to "
                     f"{entry.pass_rate:.3f}")
            flips = (f"{entry.flips}/{entry.pairs} "
                     f"({entry.pass_to_fail} down, "
                     f"{entry.fail_to_pass} up)")
        else:
            rates = "no pairs"
            flips = "0/0"
        rewritten = (f"{entry.diverged}/{entry.hashed_pairs}"
                     if entry.hashed_pairs else "not recorded")
        lines.append(
            f"| {entry.batch_size} | {entry.pairs} | {rates} | "
            f"{flips} | {rewritten} | {entry.status} |")
    lines.append("")
    for reason in audit.reasons:
        lines.append(f"- {reason}")
    lines.append("")
    lines.append(
        f"Flip tolerance {summary.thresholds.max_flip_rate:.3f}, "
        f"output divergence tolerance "
        f"{summary.thresholds.max_output_divergence:.3f}, at least "
        f"{summary.thresholds.min_pairs} pairs and "
        f"{summary.thresholds.min_coverage:.0%} coverage, Wilson "
        f"intervals at {summary.thresholds.confidence:.0%} "
        f"confidence. A size reads invariant only when the interval "
        f"upper bounds clear the tolerances.")
    return "\n".join(lines) + "\n"
