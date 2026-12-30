"""Data parallel gradient all-reduce equivalence audit.

A data parallel training step is usually declared equivalent to
the single device step because every rank finished the step and
the loss went down. The equivalence lives in one arithmetic
identity that nobody checks: the reduced gradient on every rank
must equal the mean of the per sample gradients over the whole
global batch. Each standard failure breaks that identity while
training continues. Averaging rank means instead of weighting by
samples silently upweights examples on ranks that saw fewer of
them, which happens whenever sequence packing, variable batch
sizes, or a short final shard make the shards uneven, and the
run then optimises a different objective than the one in the
config. Summing instead of averaging scales the effective
learning rate by the world size. A rank that drops out of the
collective, or contributes twice through a retry, shifts the
gradient toward or away from one shard. A rank whose gradient
is silently zero, from a no-sync context leaked into the step
or a shard of padding, dilutes the update. And ranks that
disagree after the collective, because one rank reduced a stale
buffer, no longer hold the same model after the optimiser step,
so the replicas drift apart while every log line still says
step complete.

So the audit recomputes the reduction from per rank telemetry:
each rank reports how many samples (examples, or tokens where
the loss is token normalised) contributed, its local mean
gradient over those samples for a probe tensor or a flattened
probe slice, and the reduced gradient it actually used for the
update. The declared reduction mode says what the framework was
asked to compute. Equivalence is a conjunction: rank coverage
must be exact, local gradients must be finite, no contributing
rank may be silently zero, every rank must report the same
reduced gradient, that gradient must match the declared
reduction recomputed from the local gradients, and the declared
reduction itself must weight every sample equally, because a
faithfully implemented rank mean over uneven shards is still
not the global mean.

When the reported gradient does not match the declared
reduction, the audit attributes the fault by counterfactual:
it recomputes the reductions a buggy implementation plausibly
performed instead (rank mean, sample weighted mean, sum of rank
means, one rank dropped, one rank zeroed, one rank counted
twice) and names the one the reported gradient actually
matches. A mismatch with a name is fixable; a mismatch without
one is an argument.

The companion sharding audit covers the partition side of the
same step, in the style of ZeRO and fully sharded data
parallel: every named tensor must be assigned to exactly one
owner rank, no tensor may be missing or assigned twice, owners
must sit inside the world, and the parameter counts per rank
must be balanced within a declared ratio, because the rank
holding twice the parameters sets the memory ceiling and the
gather time for everyone.

Limits, stated plainly: the audit judges caller telemetry for
one step and one probe gradient, not the collective itself, so
a local gradient recorded after clipping, scaling, or weight
decay was folded in audits as a different reduction than the
one that ran. Probe slices prove the arithmetic on the slice;
a fault that touches only tensors outside the probe is
invisible, so probes should rotate across parameter groups.
Tolerance is a judgement call: float32 all-reduce in a
different summation order legitimately moves low bits, and the
relative tolerance must sit above that noise and below the
smallest fault worth catching, which the counterfactual match
helps calibrate. A genuinely zero local gradient is possible
on a shard of masked or padding samples; declare it through
``allow_zero_ranks`` rather than widening tolerance. Sample
counts must use the same unit the loss normalises by, or the
weighting check judges the wrong objective. Nothing here runs
a collective or trains a model; it judges whether the recorded
reduction is the reduction the config claims.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

__all__ = [
    "AllReduceCheck",
    "AllReduceSummary",
    "AllReduceThresholds",
    "RankGradient",
    "ShardAssignment",
    "ShardingSummary",
    "allreduce_markdown",
    "audit_allreduce",
    "audit_sharding",
    "compute_reduction",
    "sharding_markdown",
    "weight_distortion",
]

REDUCTION_MODES = ("sample_weighted_mean", "rank_mean",
                   "sum_of_rank_means")
VERDICTS = ("equivalent", "not_equivalent", "unknown")


def _check_vector(name: str, value: Any) -> tuple:
    if isinstance(value, (str, bytes)) \
            or not isinstance(value, Iterable):
        raise ValueError(f"{name} must be a sequence of numbers")
    items = tuple(value)
    if not items:
        raise ValueError(f"{name} must not be empty")
    for item in items:
        if isinstance(item, bool) \
                or not isinstance(item, (int, float)):
            raise ValueError(f"{name} must contain only numbers")
    return tuple(float(item) for item in items)


@dataclass(frozen=True)
class RankGradient:
    """One rank's contribution to one synchronised step.

    ``samples`` counts the units the loss normalises by on this
    rank: examples for a per example mean, tokens for a token
    mean. ``local_gradient`` is the mean gradient over those
    samples, before any collective, for a probe tensor or a
    flattened probe slice. ``reduced_gradient`` is the gradient
    this rank actually handed to the optimiser after the
    collective, or None when it was not recorded, which reads
    unknown rather than clean. Non-finite entries are accepted
    here and judged by the audit, because a NaN that the
    constructor refused could never be reported.
    """

    rank: int
    samples: int
    local_gradient: Sequence[float]
    reduced_gradient: Optional[Sequence[float]] = None

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) \
                or not isinstance(self.rank, int) or self.rank < 0:
            raise ValueError("rank must be a non-negative int")
        if isinstance(self.samples, bool) \
                or not isinstance(self.samples, int) \
                or self.samples < 0:
            raise ValueError("samples must be a non-negative int")
        object.__setattr__(
            self, "local_gradient",
            _check_vector("local_gradient", self.local_gradient))
        if self.reduced_gradient is not None:
            object.__setattr__(
                self, "reduced_gradient",
                _check_vector("reduced_gradient",
                              self.reduced_gradient))
            if len(self.reduced_gradient) != len(self.local_gradient):
                raise ValueError(
                    "reduced_gradient must match local_gradient "
                    "in length")


@dataclass(frozen=True)
class AllReduceThresholds:
    """Tolerances, meant to be set before the audit.

    ``rel_tol`` bounds the relative L2 distance between the
    reported and recomputed reduced gradients. It must sit
    above float32 summation order noise for the probe size and
    below the smallest fault worth catching. ``max_distortion``
    bounds how unequally the declared reduction may weight
    samples: 1.0 is exact equality, and the default allows one
    percent. ``max_shard_ratio`` bounds the heaviest to
    lightest owner rank parameter count in the sharding audit.
    """

    rel_tol: float = 1e-5
    max_distortion: float = 1.01
    max_shard_ratio: float = 1.25
    allow_zero_ranks: bool = False

    def __post_init__(self) -> None:
        for name in ("rel_tol", "max_distortion",
                     "max_shard_ratio"):
            value = getattr(self, name)
            if isinstance(value, bool) \
                    or not isinstance(value, (int, float)) \
                    or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0.0 <= self.rel_tol < 0.1:
            raise ValueError(
                "rel_tol must be in [0, 0.1): a tolerance that "
                "wide would clear a dropped rank")
        if self.max_distortion < 1.0:
            raise ValueError("max_distortion must be at least 1.0")
        if self.max_shard_ratio < 1.0:
            raise ValueError("max_shard_ratio must be at least 1.0")
        if not isinstance(self.allow_zero_ranks, bool):
            raise ValueError("allow_zero_ranks must be a bool")


@dataclass
class AllReduceCheck:
    """One invariant: pass, fail, or unknown."""

    name: str
    status: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status,
                "detail": self.detail}


@dataclass
class AllReduceSummary:
    """The audit result: verdict, checks, and fault attribution."""

    run: str
    verdict: str
    mode: str
    world_size: int
    total_samples: int
    expected_gradient: list = field(default_factory=list)
    max_rel_error: Optional[float] = None
    distortion: Optional[float] = None
    suspected_fault: Optional[str] = None
    checks: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    @property
    def failed_checks(self) -> int:
        return sum(1 for c in self.checks if c.status == "fail")

    @property
    def unknown_checks(self) -> int:
        return sum(1 for c in self.checks if c.status == "unknown")

    def check(self, name: str) -> Optional[AllReduceCheck]:
        for entry in self.checks:
            if entry.name == name:
                return entry
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run": self.run,
            "verdict": self.verdict,
            "mode": self.mode,
            "world_size": self.world_size,
            "total_samples": self.total_samples,
            "expected_gradient": list(self.expected_gradient),
            "max_rel_error": self.max_rel_error,
            "weight_distortion": self.distortion,
            "suspected_fault": self.suspected_fault,
            "failed_checks": self.failed_checks,
            "unknown_checks": self.unknown_checks,
            "checks": [c.to_dict() for c in self.checks],
            "reasons": list(self.reasons),
        }


def _weighted(ranks: Sequence[RankGradient],
              weights: Sequence[float]) -> tuple:
    dim = len(ranks[0].local_gradient)
    out = [0.0] * dim
    for entry, weight in zip(ranks, weights):
        if weight == 0.0:
            continue
        for i, value in enumerate(entry.local_gradient):
            out[i] += weight * value
    return tuple(out)


def compute_reduction(ranks: Sequence[RankGradient],
                      mode: str) -> tuple:
    """Recompute a reduction from per rank local mean gradients.

    ``sample_weighted_mean`` is the global per sample mean, the
    single device equivalent. ``rank_mean`` averages the rank
    means, which weights a sample by the inverse of its shard
    size. ``sum_of_rank_means`` adds them, scaling the update
    by roughly the world size against either mean.
    """
    rows = list(ranks)
    if not rows:
        raise ValueError("ranks must not be empty")
    if mode not in REDUCTION_MODES:
        raise ValueError(
            f"mode must be one of {', '.join(REDUCTION_MODES)}")
    if mode == "sample_weighted_mean":
        total = sum(r.samples for r in rows)
        if total == 0:
            raise ValueError(
                "sample_weighted_mean needs at least one sample "
                "across ranks")
        weights = [r.samples / total for r in rows]
    elif mode == "rank_mean":
        weights = [1.0 / len(rows)] * len(rows)
    else:
        weights = [1.0] * len(rows)
    return _weighted(rows, weights)


def weight_distortion(ranks: Sequence[RankGradient],
                      mode: str) -> Optional[float]:
    """Heaviest to lightest per sample weight under a reduction.

    1.0 means every sample counts equally, as the single device
    mean requires. Under a rank mean over shards of 100 and 50
    samples the distortion is 2.0: each sample on the small
    shard pulls the update twice as hard. Returns None when no
    rank contributed samples, where the ratio is undefined.
    """
    rows = [r for r in ranks if r.samples > 0]
    if not rows:
        return None
    if mode == "sample_weighted_mean":
        return 1.0
    if mode not in REDUCTION_MODES:
        raise ValueError(
            f"mode must be one of {', '.join(REDUCTION_MODES)}")
    per_sample = [1.0 / r.samples for r in rows]
    return max(per_sample) / min(per_sample)


def _rel_error(reported: Sequence[float],
               expected: Sequence[float]) -> float:
    diff = math.sqrt(sum((a - b) ** 2
                         for a, b in zip(reported, expected)))
    scale = math.sqrt(sum(b * b for b in expected))
    if scale == 0.0:
        return diff
    return diff / scale


def _matches(reported: Sequence[float], expected: Sequence[float],
             rel_tol: float) -> bool:
    if not all(math.isfinite(v) for v in reported):
        return False
    return _rel_error(reported, expected) <= rel_tol


def _counterfactuals(rows: list, declared: str) -> list:
    """Reductions a buggy implementation plausibly ran instead."""
    out: list[tuple[str, tuple]] = []
    for mode in REDUCTION_MODES:
        if mode != declared:
            try:
                out.append((mode, compute_reduction(rows, mode)))
            except ValueError:
                pass
    total = sum(r.samples for r in rows)
    for entry in rows:
        rest = [r for r in rows if r.rank != entry.rank]
        if rest and sum(r.samples for r in rest) > 0:
            out.append((
                f"rank {entry.rank} dropped from the collective",
                compute_reduction(rest, "sample_weighted_mean")))
        if total > 0:
            zeroed = _weighted(
                rows,
                [0.0 if r.rank == entry.rank
                 else r.samples / total for r in rows])
            out.append((
                f"rank {entry.rank} zeroed but still counted "
                "in the denominator", zeroed))
            doubled_total = total + entry.samples
            doubled = _weighted(
                rows,
                [(2 * r.samples if r.rank == entry.rank
                  else r.samples) / doubled_total for r in rows])
            out.append((
                f"rank {entry.rank} counted twice", doubled))
    return out


def audit_allreduce(run: str, ranks: Sequence[RankGradient],
                    mode: str = "sample_weighted_mean",
                    world_size: Optional[int] = None,
                    thresholds: Optional[AllReduceThresholds] = None
                    ) -> AllReduceSummary:
    """Audit one synchronised step against its declared reduction.

    ``world_size`` is the size of the process group the step
    claims to have synchronised over; when omitted it is
    inferred as one past the highest rank, which still catches
    a missing interior rank but cannot catch a missing tail
    rank, so pass it where the launcher knows it. The verdict
    is ``equivalent`` only when every check passes, including
    the weighting check on the declared mode itself.
    """
    if not isinstance(run, str) or not run:
        raise ValueError("run must be a non-empty string")
    rows = list(ranks)
    if not rows:
        raise ValueError("ranks must not be empty")
    for entry in rows:
        if not isinstance(entry, RankGradient):
            raise ValueError("ranks must be RankGradient entries")
    if mode not in REDUCTION_MODES:
        raise ValueError(
            f"mode must be one of {', '.join(REDUCTION_MODES)}")
    dims = {len(r.local_gradient) for r in rows}
    if len(dims) != 1:
        raise ValueError(
            "all local gradients must share one probe dimension")
    if world_size is not None and (
            isinstance(world_size, bool)
            or not isinstance(world_size, int) or world_size < 1):
        raise ValueError("world_size must be a positive int")
    limits = thresholds or AllReduceThresholds()
    world = world_size or (max(r.rank for r in rows) + 1)
    total_samples = sum(r.samples for r in rows)
    checks: list[AllReduceCheck] = []

    seen: dict[int, int] = {}
    for entry in rows:
        seen[entry.rank] = seen.get(entry.rank, 0) + 1
    duplicated = sorted(r for r, n in seen.items() if n > 1)
    missing = [r for r in range(world) if r not in seen]
    outside = sorted(r for r in seen if r >= world)
    if duplicated or missing or outside:
        notes = []
        if missing:
            notes.append(
                "no telemetry from rank(s) "
                + ", ".join(str(r) for r in missing)
                + ", so their shards cannot be shown to have "
                "entered the reduction")
        if duplicated:
            notes.append(
                "rank(s) " + ", ".join(str(r) for r in duplicated)
                + " reported more than once, so that shard may "
                "be counted twice")
        if outside:
            notes.append(
                "rank(s) " + ", ".join(str(r) for r in outside)
                + f" sit outside the declared world of {world}")
        checks.append(AllReduceCheck(
            "rank_coverage", "fail", "; ".join(notes)))
    else:
        checks.append(AllReduceCheck(
            "rank_coverage", "pass",
            f"all {world} ranks reported exactly once"))

    nonfinite = [r.rank for r in rows
                 if not all(math.isfinite(v)
                            for v in r.local_gradient)]
    if nonfinite:
        checks.append(AllReduceCheck(
            "finite_local", "fail",
            "rank(s) " + ", ".join(str(r) for r in nonfinite)
            + " reported a non-finite local gradient: a NaN or "
            "inf entering the collective poisons every rank, "
            "and a reduced gradient that stayed finite means "
            "the rank was silently excluded or sanitised"))
    else:
        checks.append(AllReduceCheck(
            "finite_local", "pass",
            "every local gradient is finite"))

    phantom = [r.rank for r in rows if r.samples == 0
               and any(v != 0.0 for v in r.local_gradient)]
    idle = [r.rank for r in rows if r.samples == 0]
    if phantom:
        checks.append(AllReduceCheck(
            "contribution", "fail",
            "rank(s) " + ", ".join(str(r) for r in phantom)
            + " contributed zero samples but a non-zero local "
            "gradient, so the telemetry or the shard accounting "
            "is wrong"))
    elif total_samples == 0:
        checks.append(AllReduceCheck(
            "contribution", "fail",
            "no rank contributed any samples, so the step "
            "trained on nothing"))
    else:
        detail = f"{total_samples} samples across {len(rows)} ranks"
        if idle:
            detail += ("; rank(s) "
                       + ", ".join(str(r) for r in idle)
                       + " contributed no samples")
        checks.append(AllReduceCheck("contribution", "pass", detail))

    nonzero_elsewhere = any(
        any(v != 0.0 for v in r.local_gradient)
        for r in rows if r.samples > 0)
    zero_ranks = [r.rank for r in rows if r.samples > 0
                  and all(v == 0.0 for v in r.local_gradient)]
    if zero_ranks and nonzero_elsewhere \
            and not limits.allow_zero_ranks:
        checks.append(AllReduceCheck(
            "silent_zero_rank", "fail",
            "rank(s) " + ", ".join(str(r) for r in zero_ranks)
            + " reported samples but an exactly zero local "
            "gradient while other ranks did not: a leaked "
            "no-sync context, a padding shard, or a dropped "
            "backward dilutes the update by that shard's share. "
            "Declare allow_zero_ranks if the shard is genuinely "
            "masked"))
    else:
        checks.append(AllReduceCheck(
            "silent_zero_rank", "pass",
            "no contributing rank reported an exactly zero "
            "gradient"
            if not zero_ranks else
            "zero gradient rank(s) "
            + ", ".join(str(r) for r in zero_ranks)
            + " declared or the whole step is zero"))

    distortion = weight_distortion(rows, mode)
    if distortion is None:
        checks.append(AllReduceCheck(
            "sample_weighting", "unknown",
            "no samples recorded, so per sample weighting is "
            "undefined"))
    elif distortion > limits.max_distortion:
        sizes = ", ".join(
            f"rank {r.rank}: {r.samples}"
            for r in sorted(rows, key=lambda r: r.rank)
            if r.samples > 0)
        checks.append(AllReduceCheck(
            "sample_weighting", "fail",
            f"declared {mode} over uneven shards ({sizes}) "
            f"weights the heaviest sample {distortion:.3g} "
            "times the lightest, so the step optimises a "
            "different objective than the global per sample "
            "mean even if the collective ran as declared"))
    else:
        checks.append(AllReduceCheck(
            "sample_weighting", "pass",
            f"per sample weight distortion {distortion:.3g} "
            f"within the declared bound "
            f"{limits.max_distortion:.3g}"))

    expected: tuple = ()
    expected_ok = True
    try:
        expected = compute_reduction(rows, mode)
    except ValueError:
        expected_ok = False
    reported = [r for r in rows if r.reduced_gradient is not None]
    max_rel_error: Optional[float] = None
    suspected: Optional[str] = None

    if not reported:
        checks.append(AllReduceCheck(
            "rank_consensus", "unknown",
            "no rank recorded its reduced gradient, so "
            "agreement after the collective is unproven"))
        checks.append(AllReduceCheck(
            "reduction_match", "unknown",
            "no reduced gradient recorded on any rank, so the "
            "declared reduction cannot be checked against what "
            "the optimiser consumed"))
    else:
        reference = reported[0].reduced_gradient
        disagreeing = [
            r.rank for r in reported[1:]
            if not _matches(r.reduced_gradient, reference,
                            limits.rel_tol)]
        if len(reported) < len(rows):
            absent = [r.rank for r in rows
                      if r.reduced_gradient is None]
            checks.append(AllReduceCheck(
                "rank_consensus", "unknown",
                "rank(s) " + ", ".join(str(r) for r in absent)
                + " did not record a reduced gradient, so "
                "consensus across the whole world is unproven"))
        elif disagreeing:
            checks.append(AllReduceCheck(
                "rank_consensus", "fail",
                "rank(s) "
                + ", ".join(str(r) for r in disagreeing)
                + f" hold a reduced gradient differing from "
                f"rank {reported[0].rank} by more than the "
                "tolerance: the replicas take different "
                "optimiser steps and drift apart from here"))
        else:
            checks.append(AllReduceCheck(
                "rank_consensus", "pass",
                f"all {len(reported)} ranks hold the same "
                "reduced gradient"))
        if not expected_ok:
            checks.append(AllReduceCheck(
                "reduction_match", "unknown",
                "the declared reduction is undefined for the "
                "recorded sample counts, so the reported "
                "gradient cannot be checked"))
        else:
            errors = [(r.rank, _rel_error(r.reduced_gradient,
                                          expected))
                      for r in reported
                      if all(math.isfinite(v)
                             for v in r.reduced_gradient)]
            nonfinite_reduced = [
                r.rank for r in reported
                if not all(math.isfinite(v)
                           for v in r.reduced_gradient)]
            if errors:
                max_rel_error = max(e for _, e in errors)
            mismatched = [rank for rank, e in errors
                          if e > limits.rel_tol]
            if nonfinite_reduced:
                checks.append(AllReduceCheck(
                    "reduction_match", "fail",
                    "rank(s) "
                    + ", ".join(str(r) for r in nonfinite_reduced)
                    + " handed a non-finite reduced gradient to "
                    "the optimiser"))
            elif mismatched:
                for name, candidate in _counterfactuals(rows, mode):
                    if _rel_error(candidate, expected) \
                            <= limits.rel_tol:
                        continue
                    if all(_matches(r.reduced_gradient, candidate,
                                    limits.rel_tol)
                           for r in reported):
                        suspected = name
                        break
                detail = (
                    "reported reduced gradient differs from the "
                    f"declared {mode} recomputed from the local "
                    f"gradients (relative L2 error "
                    f"{max_rel_error:.3g}, tolerance "
                    f"{limits.rel_tol:.3g}) on rank(s) "
                    + ", ".join(str(r) for r in mismatched))
                if suspected:
                    detail += (
                        f"; it matches {suspected} instead, "
                        "which is the reduction that actually ran")
                else:
                    detail += (
                        "; it matches no standard counterfactual "
                        "(other modes, one rank dropped, zeroed, "
                        "or doubled), so look for stale buffers, "
                        "clipping or scaling folded in before "
                        "recording, or a probe slice mismatch")
                checks.append(AllReduceCheck(
                    "reduction_match", "fail", detail))
            else:
                checks.append(AllReduceCheck(
                    "reduction_match", "pass",
                    f"reported reduced gradient matches the "
                    f"declared {mode} recomputed from the local "
                    f"gradients (max relative L2 error "
                    f"{max_rel_error:.3g})"))

    reasons = [f"{c.name}: {c.detail}" for c in checks]
    if any(c.status == "fail" for c in checks):
        verdict = "not_equivalent"
        failed = [c.name for c in checks if c.status == "fail"]
        reasons.append(
            "verdict not_equivalent: failed checks "
            + ", ".join(failed)
            + ". The step is not the single device step over "
            "the global batch, and results from it should not "
            "be reported as if the world size only changed "
            "throughput")
    elif any(c.status == "unknown" for c in checks):
        verdict = "unknown"
        unknown = [c.name for c in checks if c.status == "unknown"]
        reasons.append(
            "verdict unknown: unmeasured checks "
            + ", ".join(unknown)
            + ". Equivalence is a conjunction, so unrecorded "
            "reduced gradients cannot be cleared; record them "
            "on every rank, then audit again")
    else:
        verdict = "equivalent"
        reasons.append(
            "verdict equivalent: every rank reported once, "
            "local gradients are finite and non-zero, samples "
            "are weighted equally, all ranks hold the same "
            "reduced gradient, and it matches the declared "
            "reduction recomputed from the local gradients")
    return AllReduceSummary(
        run=run, verdict=verdict, mode=mode, world_size=world,
        total_samples=total_samples,
        expected_gradient=list(expected),
        max_rel_error=max_rel_error, distortion=distortion,
        suspected_fault=suspected, checks=checks, reasons=reasons)


@dataclass(frozen=True)
class ShardAssignment:
    """One named tensor and the rank that owns its shard."""

    tensor: str
    parameters: int
    owner_rank: int

    def __post_init__(self) -> None:
        if not isinstance(self.tensor, str) or not self.tensor:
            raise ValueError("tensor must be a non-empty string")
        if isinstance(self.parameters, bool) \
                or not isinstance(self.parameters, int) \
                or self.parameters < 1:
            raise ValueError("parameters must be a positive int")
        if isinstance(self.owner_rank, bool) \
                or not isinstance(self.owner_rank, int) \
                or self.owner_rank < 0:
            raise ValueError(
                "owner_rank must be a non-negative int")


@dataclass
class ShardingSummary:
    """The sharding audit result: verdict and per rank load."""

    run: str
    verdict: str
    world_size: int
    total_parameters: int
    parameters_per_rank: dict = field(default_factory=dict)
    shard_ratio: Optional[float] = None
    checks: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    def check(self, name: str) -> Optional[AllReduceCheck]:
        for entry in self.checks:
            if entry.name == name:
                return entry
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run": self.run,
            "verdict": self.verdict,
            "world_size": self.world_size,
            "total_parameters": self.total_parameters,
            "parameters_per_rank": dict(self.parameters_per_rank),
            "shard_ratio": self.shard_ratio,
            "checks": [c.to_dict() for c in self.checks],
            "reasons": list(self.reasons),
        }


def audit_sharding(run: str,
                   assignments: Sequence[ShardAssignment],
                   world_size: int,
                   expected_tensors: Optional[Iterable[str]] = None,
                   thresholds: Optional[AllReduceThresholds] = None
                   ) -> ShardingSummary:
    """Audit a tensor partition across owner ranks.

    ``expected_tensors`` is the full parameter list from the
    model definition; without it, coverage reads unknown,
    because a partition of the tensors someone remembered to
    list proves nothing about the ones they forgot. Balance is
    judged on parameter counts per rank, heaviest over
    lightest, against ``max_shard_ratio``; an empty rank makes
    the ratio unbounded and fails balance outright.
    """
    if not isinstance(run, str) or not run:
        raise ValueError("run must be a non-empty string")
    rows = list(assignments)
    if not rows:
        raise ValueError("assignments must not be empty")
    for entry in rows:
        if not isinstance(entry, ShardAssignment):
            raise ValueError(
                "assignments must be ShardAssignment entries")
    if isinstance(world_size, bool) \
            or not isinstance(world_size, int) or world_size < 1:
        raise ValueError("world_size must be a positive int")
    limits = thresholds or AllReduceThresholds()
    checks: list[AllReduceCheck] = []

    names: dict[str, int] = {}
    for entry in rows:
        names[entry.tensor] = names.get(entry.tensor, 0) + 1
    duplicated = sorted(n for n, c in names.items() if c > 1)
    if expected_tensors is None:
        checks.append(AllReduceCheck(
            "tensor_coverage", "unknown",
            "no expected tensor list supplied, so a tensor "
            "missing from the partition cannot be ruled out"))
    else:
        expected_set = set(expected_tensors)
        missing = sorted(expected_set - set(names))
        unexpected = sorted(set(names) - expected_set)
        if missing or unexpected:
            notes = []
            if missing:
                notes.append(
                    "tensor(s) with no owner: "
                    + ", ".join(missing)
                    + ", so their optimiser state is updated by "
                    "nobody or by a fallback path")
            if unexpected:
                notes.append(
                    "tensor(s) not in the model definition: "
                    + ", ".join(unexpected))
            checks.append(AllReduceCheck(
                "tensor_coverage", "fail", "; ".join(notes)))
        else:
            checks.append(AllReduceCheck(
                "tensor_coverage", "pass",
                f"all {len(expected_set)} expected tensors "
                "have an owner"))
    if duplicated:
        checks.append(AllReduceCheck(
            "single_owner", "fail",
            "tensor(s) assigned more than once: "
            + ", ".join(duplicated)
            + ", so two ranks update the same state and the "
            "gather picks one of them"))
    else:
        checks.append(AllReduceCheck(
            "single_owner", "pass",
            "every listed tensor has exactly one owner"))

    outside = sorted({r.owner_rank for r in rows
                      if r.owner_rank >= world_size})
    if outside:
        checks.append(AllReduceCheck(
            "owner_range", "fail",
            "owner rank(s) "
            + ", ".join(str(r) for r in outside)
            + f" sit outside the declared world of {world_size}"))
    else:
        checks.append(AllReduceCheck(
            "owner_range", "pass",
            f"every owner sits inside the world of {world_size}"))

    per_rank = {r: 0 for r in range(world_size)}
    for entry in rows:
        if entry.owner_rank < world_size:
            per_rank[entry.owner_rank] += entry.parameters
    total = sum(per_rank.values())
    lightest = min(per_rank.values()) if per_rank else 0
    heaviest = max(per_rank.values()) if per_rank else 0
    ratio: Optional[float] = None
    if lightest == 0:
        empty = [r for r, n in per_rank.items() if n == 0]
        checks.append(AllReduceCheck(
            "shard_balance", "fail",
            "rank(s) " + ", ".join(str(r) for r in empty)
            + " own no parameters while the heaviest rank owns "
            f"{heaviest}, so the partition wastes a rank and "
            "the heaviest rank sets the memory ceiling"))
    else:
        ratio = heaviest / lightest
        if ratio > limits.max_shard_ratio:
            checks.append(AllReduceCheck(
                "shard_balance", "fail",
                f"heaviest rank owns {heaviest} parameters, "
                f"lightest {lightest}, ratio {ratio:.3g} past "
                f"the declared bound {limits.max_shard_ratio:.3g}: "
                "the heaviest rank sets the memory ceiling and "
                "the gather time for the whole step"))
        else:
            checks.append(AllReduceCheck(
                "shard_balance", "pass",
                f"parameter counts per rank within ratio "
                f"{ratio:.3g} of each other"))

    reasons = [f"{c.name}: {c.detail}" for c in checks]
    if any(c.status == "fail" for c in checks):
        verdict = "unbalanced"
        failed = [c.name for c in checks if c.status == "fail"]
        reasons.append(
            "verdict unbalanced: failed checks "
            + ", ".join(failed))
    elif any(c.status == "unknown" for c in checks):
        verdict = "unknown"
        reasons.append(
            "verdict unknown: coverage unproven without the "
            "expected tensor list")
    else:
        verdict = "balanced"
        reasons.append(
            "verdict balanced: every expected tensor has "
            "exactly one owner inside the world and parameter "
            "counts per rank sit within the declared ratio")
    return ShardingSummary(
        run=run, verdict=verdict, world_size=world_size,
        total_parameters=total, parameters_per_rank=per_rank,
        shard_ratio=ratio, checks=checks, reasons=reasons)


def allreduce_markdown(summary: AllReduceSummary) -> str:
    """Render the all-reduce audit for a pull request or report."""
    lines = [
        f"## Gradient all-reduce audit: {summary.run}",
        "",
        f"Verdict: **{summary.verdict}**, declared reduction "
        f"{summary.mode}, world size {summary.world_size}, "
        f"{summary.total_samples} samples.",
        "",
        "| check | status | detail |",
        "|---|---|---|",
    ]
    for check in summary.checks:
        lines.append(
            f"| {check.name} | {check.status} | {check.detail} |")
    if summary.suspected_fault:
        lines += ["",
                  f"Suspected fault: {summary.suspected_fault}."]
    lines += ["", *[f"- {reason}" for reason in summary.reasons],
              ""]
    return "\n".join(lines)


def sharding_markdown(summary: ShardingSummary) -> str:
    """Render the sharding audit for a pull request or report."""
    lines = [
        f"## Tensor sharding audit: {summary.run}",
        "",
        f"Verdict: **{summary.verdict}**, world size "
        f"{summary.world_size}, {summary.total_parameters} "
        "parameters.",
        "",
        "| check | status | detail |",
        "|---|---|---|",
    ]
    for check in summary.checks:
        lines.append(
            f"| {check.name} | {check.status} | {check.detail} |")
    lines += ["", *[f"- {reason}" for reason in summary.reasons],
              ""]
    return "\n".join(lines)
