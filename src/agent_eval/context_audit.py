"""Effective context audit: the advertised window is not the usable one.

A model card states a context window: 32k, 128k, 1M tokens. That
number says what fits, not what the model can use. Retrieval probes
that place the needed evidence at different depths inside the prompt
routinely show the same shape: evidence near the start or the end is
found, evidence in the middle is missed, and the miss rate grows with
prompt length. A single pass rate at the advertised length averages
that shape away. Ninety percent overall can be every edge probe
passing and the middle third failing, which is exactly the traffic a
long document question answering workload sends.

This module audits a context claim the way the prefix cache audit
audits a latency claim: stratify, refuse to extrapolate, and say
unknown when the evidence is thin.

- Each probe is a ``ContextProbe``: the prompt length in tokens, the
  depth of the evidence as a fraction of the prompt (0 at the start,
  1 at the end), and whether the answer was right. Probes are caller
  measurements from whatever retrieval or needle suite the caller
  ran. Nothing here runs a model or places a needle.
- ``summarise_context_probes`` buckets probes by context length and
  depth bucket and reports every cell with a Wilson interval. A
  length ``holds`` only when the lower bound of every depth bucket
  clears the pass rate floor. It ``fails`` when some bucket's upper
  bound is already below the floor, which is definitive even if
  another bucket was never probed. Anything else is ``unknown``: a
  bucket with too few probes, a bucket nobody probed, or an interval
  straddling the floor. A thin middle cell that happened to pass is
  not evidence the middle works.
- The effective context length is the largest tested length such
  that every tested length up to it holds. The prefix rule is
  deliberate: a longer length holding after a shorter one failed is
  reported as non-monotonic, not averaged into a claim, because a
  caller routing 64k prompts to the model needs 64k to work, not
  128k to work on the days the probe suite ran.
- ``audit_context_claim`` judges an advertised window against the
  probes. ``supported`` when a tested length at or past the claim
  holds and no tested length up to it failed or went unjudged.
  ``overstated`` when a tested length at or below the claim fails.
  ``unknown`` when the claim runs past the longest tested length
  (extrapolation is refused, however clean the shorter lengths
  look), or when the deciding cells are too thin to judge.

Sample size is part of the audit, not a footnote. At a 0.80 floor
and 95 percent confidence, even a perfect cell needs 16 probes
before its Wilson lower bound clears the floor, so a five bucket
grid at one length needs at least 80 probes before ``holds`` is
reachable at all. ``probes_needed_for_floor`` states that number
before the caller spends the inference budget, not after.

Limits, stated plainly: depth buckets are equal width in prompt
fraction, so a bucket boundary is a reporting choice, not a physical
one. Probes inside a cell are treated as independent draws; a suite
that reuses one document with the needle moved has correlated cells
and the intervals will read narrower than the evidence deserves.
Pass and fail is all that is recorded, so partial credit retrieval
(right document, wrong span) is invisible here. And the audit
judges the lengths tested: holding at 64k and 128k says nothing
about 96k beyond what the prefix rule already assumes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .stats import wilson_interval

__all__ = [
    "ContextAuditSummary",
    "ContextAuditThresholds",
    "ContextCell",
    "ContextClaimAudit",
    "ContextLengthSummary",
    "ContextProbe",
    "audit_context_claim",
    "context_audit_markdown",
    "probes_needed_for_floor",
    "summarise_context_probes",
]

LENGTH_STATUSES = ("holds", "fails", "unknown")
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
class ContextProbe:
    """One caller measurement: evidence at a depth, answer right or not.

    ``depth`` is where the evidence sat as a fraction of the prompt:
    0.0 at the very start, 1.0 at the very end. ``context_tokens``
    is the full prompt length the probe ran at, not the position of
    the evidence.
    """

    probe_id: str
    context_tokens: int
    depth: float
    passed: bool

    def __post_init__(self) -> None:
        if not isinstance(self.probe_id, str) or not self.probe_id:
            raise ValueError("probe_id must be a non-empty string")
        if isinstance(self.context_tokens, bool) or not isinstance(
                self.context_tokens, int):
            raise ValueError(
                f"context_tokens must be an int, got {self.context_tokens!r}")
        if self.context_tokens <= 0:
            raise ValueError(
                f"context_tokens must be positive, got {self.context_tokens}")
        _check_fraction("depth", self.depth)
        if not isinstance(self.passed, bool):
            raise ValueError(f"passed must be a bool, got {self.passed!r}")


@dataclass(frozen=True)
class ContextAuditThresholds:
    """Decision rules, meant to be set before looking at the results.

    ``min_pass_rate`` is the floor every depth bucket must clear at a
    length for that length to hold. ``min_probes_per_cell`` is the
    smallest cell the audit will judge at all; below it the cell is
    reported but the length reads unknown. ``depth_buckets`` splits
    the prompt into that many equal width depth ranges and needs at
    least 3 so an interior exists to compare against the edges.
    """

    min_pass_rate: float = 0.80
    min_probes_per_cell: int = 10
    depth_buckets: int = 5
    confidence: float = 0.95

    def __post_init__(self) -> None:
        _check_fraction("min_pass_rate", self.min_pass_rate, allow_zero=False)
        if isinstance(self.min_probes_per_cell, bool) or not isinstance(
                self.min_probes_per_cell, int):
            raise ValueError("min_probes_per_cell must be an int")
        if self.min_probes_per_cell < 1:
            raise ValueError("min_probes_per_cell must be at least 1")
        if isinstance(self.depth_buckets, bool) or not isinstance(
                self.depth_buckets, int):
            raise ValueError("depth_buckets must be an int")
        if not 3 <= self.depth_buckets <= 20:
            raise ValueError("depth_buckets must be between 3 and 20")
        if isinstance(self.confidence, bool) or not isinstance(
                self.confidence, (int, float)):
            raise ValueError("confidence must be a number")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1")


def probes_needed_for_floor(min_pass_rate: float = 0.80,
                            confidence: float = 0.95) -> int:
    """Smallest perfect cell whose Wilson lower bound clears the floor.

    This is a floor on planning, not a sample size recommendation: a
    cell with any failures needs more probes than this to hold, and
    the number says nothing about how many distinct documents or
    questions the probes should span.
    """
    _check_fraction("min_pass_rate", min_pass_rate, allow_zero=False)
    if min_pass_rate >= 1.0:
        raise ValueError(
            "a floor of 1.0 is unreachable: no finite perfect cell has "
            "a Wilson lower bound of 1")
    n = 1
    while wilson_interval(n, n, confidence)[0] < min_pass_rate:
        n += 1
    return n


@dataclass(frozen=True)
class ContextCell:
    """One context length and depth bucket, with its interval."""

    context_tokens: int
    bucket: int
    depth_lo: float
    depth_hi: float
    probes: int
    passes: int
    pass_rate: Optional[float]
    ci_lo: Optional[float]
    ci_hi: Optional[float]
    sufficient: bool

    @property
    def is_edge(self) -> bool:
        return self.bucket == 0 or self.depth_hi >= 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_tokens": self.context_tokens,
            "bucket": self.bucket,
            "depth_lo": self.depth_lo,
            "depth_hi": self.depth_hi,
            "probes": self.probes,
            "passes": self.passes,
            "pass_rate": self.pass_rate,
            "ci_lo": self.ci_lo,
            "ci_hi": self.ci_hi,
            "sufficient": self.sufficient,
        }


@dataclass(frozen=True)
class ContextLengthSummary:
    """All depth buckets at one tested context length."""

    context_tokens: int
    probes: int
    passes: int
    pass_rate: float
    cells: tuple[ContextCell, ...]
    status: str
    reasons: tuple[str, ...]

    @property
    def worst_cell(self) -> Optional[ContextCell]:
        judged = [c for c in self.cells if c.pass_rate is not None]
        if not judged:
            return None
        return min(judged, key=lambda c: (c.pass_rate, c.bucket))

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_tokens": self.context_tokens,
            "probes": self.probes,
            "passes": self.passes,
            "pass_rate": self.pass_rate,
            "status": self.status,
            "reasons": list(self.reasons),
            "cells": [c.to_dict() for c in self.cells],
        }


@dataclass(frozen=True)
class ContextAuditSummary:
    """The probe grid, per length verdicts, and the effective length."""

    name: str
    thresholds: ContextAuditThresholds
    lengths: tuple[ContextLengthSummary, ...]
    effective_context_tokens: Optional[int]
    middle_penalty: Optional[float]
    middle_penalty_lengths: int
    reasons: tuple[str, ...]

    def length(self, context_tokens: int) -> Optional[ContextLengthSummary]:
        for entry in self.lengths:
            if entry.context_tokens == context_tokens:
                return entry
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "min_pass_rate": self.thresholds.min_pass_rate,
            "min_probes_per_cell": self.thresholds.min_probes_per_cell,
            "depth_buckets": self.thresholds.depth_buckets,
            "confidence": self.thresholds.confidence,
            "effective_context_tokens": self.effective_context_tokens,
            "middle_penalty": self.middle_penalty,
            "middle_penalty_lengths": self.middle_penalty_lengths,
            "reasons": list(self.reasons),
            "lengths": [entry.to_dict() for entry in self.lengths],
        }


@dataclass(frozen=True)
class ContextClaimAudit:
    """An advertised window judged against the probe grid."""

    name: str
    claimed_tokens: int
    verdict: str
    effective_context_tokens: Optional[int]
    reasons: tuple[str, ...]
    summary: ContextAuditSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "claimed_tokens": self.claimed_tokens,
            "verdict": self.verdict,
            "effective_context_tokens": self.effective_context_tokens,
            "reasons": list(self.reasons),
            "summary": self.summary.to_dict(),
        }


def _bucket_of(depth: float, buckets: int) -> int:
    return min(int(depth * buckets), buckets - 1)


def _validate_probes(probes: Sequence[ContextProbe]) -> list[ContextProbe]:
    probes = list(probes)
    if not probes:
        raise ValueError("at least one probe is required")
    seen: set[str] = set()
    for probe in probes:
        if not isinstance(probe, ContextProbe):
            raise ValueError(f"probes must be ContextProbe, got {probe!r}")
        if probe.probe_id in seen:
            raise ValueError(f"duplicate probe_id {probe.probe_id!r}")
        seen.add(probe.probe_id)
    return probes


def _summarise_length(context_tokens: int, probes: list[ContextProbe],
                      thresholds: ContextAuditThresholds
                      ) -> ContextLengthSummary:
    buckets = thresholds.depth_buckets
    cells: list[ContextCell] = []
    for bucket in range(buckets):
        in_cell = [p for p in probes
                   if _bucket_of(p.depth, buckets) == bucket]
        passes = sum(1 for p in in_cell if p.passed)
        if in_cell:
            lo, hi = wilson_interval(passes, len(in_cell),
                                     thresholds.confidence)
            rate: Optional[float] = passes / len(in_cell)
        else:
            lo = hi = rate = None
        cells.append(ContextCell(
            context_tokens=context_tokens,
            bucket=bucket,
            depth_lo=bucket / buckets,
            depth_hi=(bucket + 1) / buckets,
            probes=len(in_cell),
            passes=passes,
            pass_rate=rate,
            ci_lo=lo,
            ci_hi=hi,
            sufficient=len(in_cell) >= thresholds.min_probes_per_cell,
        ))

    floor = thresholds.min_pass_rate
    reasons: list[str] = []
    definitive_fail = [c for c in cells
                       if c.sufficient and c.ci_hi is not None
                       and c.ci_hi < floor]
    if definitive_fail:
        status = "fails"
        for cell in definitive_fail:
            reasons.append(
                f"depth {cell.depth_lo:.2f} to {cell.depth_hi:.2f} at "
                f"{context_tokens} tokens: {cell.passes}/{cell.probes} "
                f"passed, interval upper bound {cell.ci_hi:.3f} below "
                f"the {floor:.2f} floor")
    elif all(c.sufficient and c.ci_lo is not None and c.ci_lo >= floor
             for c in cells):
        status = "holds"
        worst = min(cells, key=lambda c: c.ci_lo if c.ci_lo is not None else 1.0)
        reasons.append(
            f"every depth bucket at {context_tokens} tokens clears the "
            f"{floor:.2f} floor; weakest lower bound {worst.ci_lo:.3f} "
            f"at depth {worst.depth_lo:.2f} to {worst.depth_hi:.2f}")
    else:
        status = "unknown"
        for cell in cells:
            if cell.probes == 0:
                reasons.append(
                    f"depth {cell.depth_lo:.2f} to {cell.depth_hi:.2f} at "
                    f"{context_tokens} tokens was never probed")
            elif not cell.sufficient:
                reasons.append(
                    f"depth {cell.depth_lo:.2f} to {cell.depth_hi:.2f} at "
                    f"{context_tokens} tokens has {cell.probes} probes, "
                    f"under the {thresholds.min_probes_per_cell} minimum "
                    f"to judge")
            elif cell.ci_lo is not None and cell.ci_lo < floor:
                reasons.append(
                    f"depth {cell.depth_lo:.2f} to {cell.depth_hi:.2f} at "
                    f"{context_tokens} tokens: {cell.passes}/{cell.probes} "
                    f"passed, interval {cell.ci_lo:.3f} to {cell.ci_hi:.3f} "
                    f"straddles the {floor:.2f} floor")

    passes = sum(1 for p in probes if p.passed)
    return ContextLengthSummary(
        context_tokens=context_tokens,
        probes=len(probes),
        passes=passes,
        pass_rate=passes / len(probes),
        cells=tuple(cells),
        status=status,
        reasons=tuple(reasons),
    )


def summarise_context_probes(
        name: str, probes: Sequence[ContextProbe],
        thresholds: Optional[ContextAuditThresholds] = None
        ) -> ContextAuditSummary:
    """Bucket probes by length and depth and find the effective length."""
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    thresholds = thresholds or ContextAuditThresholds()
    probes = _validate_probes(probes)

    by_length: dict[int, list[ContextProbe]] = {}
    for probe in probes:
        by_length.setdefault(probe.context_tokens, []).append(probe)
    lengths = tuple(
        _summarise_length(tokens, by_length[tokens], thresholds)
        for tokens in sorted(by_length))

    effective: Optional[int] = None
    reasons: list[str] = []
    stopped = False
    for entry in lengths:
        if entry.status == "holds" and not stopped:
            effective = entry.context_tokens
        elif entry.status == "holds" and stopped:
            reasons.append(
                f"{entry.context_tokens} tokens holds after a shorter "
                f"length did not; the effective length stays at the "
                f"prefix that holds throughout, and the grid is "
                f"non-monotonic")
        elif not stopped:
            stopped = True
            if effective is None:
                reasons.append(
                    f"the shortest tested length, {entry.context_tokens} "
                    f"tokens, reads {entry.status}, so no effective "
                    f"context length is established")
            else:
                reasons.append(
                    f"{entry.context_tokens} tokens reads {entry.status}; "
                    f"the effective context length is {effective} tokens")
    if effective is not None and not stopped:
        reasons.append(
            f"every tested length holds; the effective context length "
            f"is at least {effective} tokens, the longest tested")

    penalties: list[float] = []
    for entry in lengths:
        edge = [c for c in entry.cells if c.is_edge and c.sufficient]
        interior = [c for c in entry.cells
                    if not c.is_edge and c.sufficient]
        if not edge or not interior:
            continue
        if len(edge) != 2 or len(interior) != thresholds.depth_buckets - 2:
            continue
        edge_rate = (sum(c.passes for c in edge)
                     / sum(c.probes for c in edge))
        interior_rate = (sum(c.passes for c in interior)
                         / sum(c.probes for c in interior))
        penalties.append(edge_rate - interior_rate)
    middle_penalty = (sum(penalties) / len(penalties)) if penalties else None

    return ContextAuditSummary(
        name=name,
        thresholds=thresholds,
        lengths=lengths,
        effective_context_tokens=effective,
        middle_penalty=middle_penalty,
        middle_penalty_lengths=len(penalties),
        reasons=tuple(reasons),
    )


def audit_context_claim(
        name: str, probes: Sequence[ContextProbe], claimed_tokens: int,
        thresholds: Optional[ContextAuditThresholds] = None
        ) -> ContextClaimAudit:
    """Judge an advertised context window against probe evidence."""
    if isinstance(claimed_tokens, bool) or not isinstance(claimed_tokens, int):
        raise ValueError(f"claimed_tokens must be an int, got {claimed_tokens!r}")
    if claimed_tokens <= 0:
        raise ValueError(f"claimed_tokens must be positive, got {claimed_tokens}")
    summary = summarise_context_probes(name, probes, thresholds)
    reasons: list[str] = []

    failing = [e for e in summary.lengths
               if e.context_tokens <= claimed_tokens and e.status == "fails"]
    if failing:
        first = failing[0]
        reasons.append(
            f"{first.context_tokens} tokens, at or below the claimed "
            f"{claimed_tokens}, fails the depth floor")
        reasons.extend(first.reasons)
        verdict = "overstated"
    else:
        at_or_past = [e for e in summary.lengths
                      if e.context_tokens >= claimed_tokens]
        if not at_or_past:
            longest = summary.lengths[-1].context_tokens
            reasons.append(
                f"the claim of {claimed_tokens} tokens runs past the "
                f"longest tested length, {longest} tokens; shorter "
                f"lengths holding does not establish the claim")
            verdict = "unknown"
        else:
            deciding = at_or_past[0]
            unjudged = [e for e in summary.lengths
                        if e.context_tokens <= deciding.context_tokens
                        and e.status == "unknown"]
            if deciding.status == "fails":
                # Only reachable when the deciding length is past the
                # claim: the claim itself was never tested and the
                # next length up fails, so the claim is unjudged, not
                # cleared and not convicted.
                reasons.append(
                    f"the claim of {claimed_tokens} tokens was not "
                    f"tested directly and the next tested length, "
                    f"{deciding.context_tokens} tokens, fails")
                reasons.extend(deciding.reasons)
                verdict = "unknown"
            elif unjudged:
                first = unjudged[0]
                reasons.append(
                    f"{first.context_tokens} tokens reads unknown, so "
                    f"the claim of {claimed_tokens} tokens cannot be "
                    f"judged on this grid")
                reasons.extend(first.reasons)
                verdict = "unknown"
            else:
                reasons.append(
                    f"{deciding.context_tokens} tokens holds at every "
                    f"depth and no tested length up to it failed or "
                    f"went unjudged")
                verdict = "supported"

    return ContextClaimAudit(
        name=name,
        claimed_tokens=claimed_tokens,
        verdict=verdict,
        effective_context_tokens=summary.effective_context_tokens,
        reasons=tuple(reasons),
        summary=summary,
    )


def context_audit_markdown(audit: ContextClaimAudit) -> str:
    """Render a claim audit as a markdown table for a pull request."""
    summary = audit.summary
    lines = [
        f"## Effective context audit: {audit.name}",
        "",
        f"Claimed window: {audit.claimed_tokens} tokens. "
        f"Verdict: **{audit.verdict}**. "
        f"Effective context length: "
        f"{audit.effective_context_tokens if audit.effective_context_tokens is not None else 'not established'}"
        f"{' tokens' if audit.effective_context_tokens is not None else ''}.",
        "",
        "| Context tokens | Overall | Worst depth bucket | Status |",
        "| ---: | ---: | --- | --- |",
    ]
    for entry in summary.lengths:
        worst = entry.worst_cell
        if worst is None or worst.pass_rate is None:
            worst_text = "no probes"
        else:
            worst_text = (
                f"{worst.depth_lo:.2f} to {worst.depth_hi:.2f}: "
                f"{worst.passes}/{worst.probes} "
                f"({worst.pass_rate:.3f})")
        lines.append(
            f"| {entry.context_tokens} | {entry.passes}/{entry.probes} "
            f"({entry.pass_rate:.3f}) | {worst_text} | {entry.status} |")
    lines.append("")
    if summary.middle_penalty is not None:
        lines.append(
            f"Middle penalty (edge pass rate minus interior pass rate, "
            f"averaged over {summary.middle_penalty_lengths} length"
            f"{'s' if summary.middle_penalty_lengths != 1 else ''} with "
            f"every bucket judged): {summary.middle_penalty:.3f}.")
        lines.append("")
    for reason in audit.reasons:
        lines.append(f"- {reason}")
    lines.append("")
    lines.append(
        f"Floor {summary.thresholds.min_pass_rate:.2f} per depth bucket, "
        f"{summary.thresholds.depth_buckets} buckets, at least "
        f"{summary.thresholds.min_probes_per_cell} probes per cell, "
        f"Wilson intervals at {summary.thresholds.confidence:.0%} "
        f"confidence. A length holds only when every bucket lower bound "
        f"clears the floor.")
    return "\n".join(lines) + "\n"
