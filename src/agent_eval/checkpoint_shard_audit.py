"""Sharded checkpoint slice audit for ZeRO and FSDP style saves.

A sharded checkpoint is usually declared complete because every
rank wrote a file and the loader did not raise. The completeness
lives in slice arithmetic nobody checks: the flattened element
ranges saved across ranks must partition each tensor exactly once.
Each standard failure breaks that partition while training resumes
and the loss still moves. A slice boundary computed from a padded
flattened size saves padding elements as if they were real, so the
reconstructed tensor is longer than the model expects or shifted
where the padding sat. An off by one at a shard boundary drops one
element and duplicates its neighbour, and the resumed weights are
wrong in exactly the place nobody samples. A rank that wrote a
stale shard from the previous save leaves one range covered twice
and another range missing, which a file count cannot see. Optimiser
state sharded on a different partition than the parameters it
belongs to resumes with moments attached to the wrong elements.
And a checkpoint resharded to a different world size on resume is
only the same checkpoint if the new slices still cover the same
elements with the same values, which is a property of the ranges,
not of the file names.

This module audits the claim from a caller supplied manifest and
shard records. Nothing here reads a checkpoint file, runs a
trainer, or touches a device; ranges, dtypes, byte counts, and any
probe values are taken as given.

- Each ``CheckpointTensor`` in the manifest carries a name, its
  flattened element count, its dtype, and optionally the expected
  flattened values for a probe tensor. Each ``CheckpointShard``
  carries a shard id, the rank that wrote it, the tensor name, the
  half open element range ``[start, end)`` it holds, the state kind
  (``parameter``, ``exp_avg``, ``exp_avg_sq``, or ``other``), its
  dtype, optionally how many padding elements trail the real ones
  in the stored buffer, optionally the recorded stored byte size,
  and optionally the values of its slice for a probe tensor.
- Coverage is recomputed per tensor and state kind: the slices must
  cover ``[0, numel)`` with no gap and no overlap. A gap element is
  a weight nobody saved; an overlapped element is a weight two
  ranks disagree about owning. A slice reaching past ``numel``, a
  slice naming a tensor outside the manifest, a repeated shard id,
  and a rank outside the declared world are faults. Padding is
  counted separately and never counts as coverage, so padding
  recorded inside the real range shows up as an out of range slice
  or an overlap, not as completeness.
- Byte accounting recomputes from declared inputs only. A shard
  stores ``(end - start + padded_elements)`` elements at the dtype
  width, so its recorded byte size and any claimed total must equal
  the recomputed sums. A shard whose dtype differs from the
  manifest dtype for its tensor is a fault, because a resume that
  casts silently is a different checkpoint than the one saved.
  Padding fraction is padded elements over stored elements, gated
  when a bound is claimed.
- Balance is judged on stored elements per rank, heaviest over
  lightest, gated when a bound is claimed. The heaviest rank sets
  the save and load memory ceiling, so a partition that is complete
  but lopsided is reported, not hidden. A rank holding nothing
  makes the ratio unbounded.
- Optimiser pairing is checked when required state kinds are
  declared: every tensor must carry slices of each required kind
  covering the same full range as its parameter slices, so moments
  resume attached to the elements they were computed for. Claiming
  a complete resume while a required kind is missing or partial is
  a fault; not declaring the requirement at all while claiming
  completeness reads ``unknown``, because parameter coverage alone
  says nothing about the optimiser.
- Reconstruction is checked where probe values are supplied: the
  parameter slices of a tensor, concatenated in range order, must
  reproduce the manifest values element for element within the
  declared tolerance. A mismatch count and the largest absolute
  error are reported, so a shifted slice is priced, not just
  flagged. Requiring reconstruction without values reads
  ``unknown``.
- ``reshard_plan`` computes the balanced contiguous slices a
  resume at a different world size would need, so the new
  partition can be audited before anything is loaded, and
  ``slices_overlap_elements`` and ``coverage_gaps`` expose the
  range arithmetic the audit itself uses.
- Thin evidence reads ``unknown``: fewer manifest tensors than the
  floor, a world size left undeclared, or a claim whose inputs were
  not recorded. A proven fault reads ``unsound`` at any sample
  size; the floors only gate a clean verdict.

Verdicts: ``sound`` when every invariant holds on enough tensors
with the needed records present; ``unsound`` when any invariant
breaks or a claim is contradicted; ``unknown`` on thin evidence or
a missing record.

Limits, stated plainly: the audit checks recorded ranges, not the
bytes on disk. A shard whose recorded range is right but whose
stored values are stale, corrupt, or from another step passes
unless probe values were supplied for that tensor, and probe
values only cover the tensors the caller chose to record. Checksums
are not recomputed here, so bit rot inside a correctly ranged
shard is invisible. The manifest is taken as the model definition;
a tensor missing from both the manifest and the shards cannot be
ruled out. Dtype widths come from a fixed table, so exotic or
sub byte dtypes need the caller to record byte sizes directly and
those shards read ``unknown`` on byte accounting rather than
guessing a width.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

__all__ = [
    "DTYPE_BYTES",
    "STATE_KINDS",
    "CheckpointShard",
    "CheckpointShardSummary",
    "CheckpointShardThresholds",
    "CheckpointTensor",
    "TensorShardSummary",
    "audit_checkpoint_shards",
    "checkpoint_shard_markdown",
    "coverage_gaps",
    "expected_shard_bytes",
    "reconstruct_values",
    "reshard_plan",
    "slices_overlap_elements",
    "tensors_needed_for_floor",
]

VERDICTS = ("sound", "unsound", "unknown")
STATE_KINDS = ("parameter", "exp_avg", "exp_avg_sq", "other")
DTYPE_BYTES = {
    "float64": 8,
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int64": 8,
    "int32": 4,
    "int16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}


def _check_name(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _check_optional_int(name: str, value: Any,
                        minimum: int) -> Optional[int]:
    if value is None:
        return None
    return _check_int(name, value, minimum)


def _check_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_values(name: str, value: Any) -> Optional[tuple]:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) \
            or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of numbers or None")
    return tuple(_check_number(name, item) for item in value)


@dataclass(frozen=True)
class CheckpointTensor:
    """One tensor in the checkpoint manifest.

    ``numel`` is the flattened element count and ``dtype`` the
    stored dtype name. ``values`` optionally carries the expected
    flattened values for a probe tensor, used to check that the
    saved slices reconstruct the tensor that was saved.
    """

    name: str
    numel: int
    dtype: str = "float32"
    values: Optional[tuple] = None

    def __post_init__(self) -> None:
        _check_name("name", self.name)
        _check_int("numel", self.numel, 1)
        _check_name("dtype", self.dtype)
        values = _check_values("values", self.values)
        if values is not None and len(values) != self.numel:
            raise ValueError(
                f"values for {self.name} has {len(values)} elements, "
                f"numel is {self.numel}")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class CheckpointShard:
    """One saved slice of one tensor on one rank.

    The slice holds flattened elements ``[start, end)`` of
    ``tensor``. ``padded_elements`` counts padding stored after the
    real elements in the same buffer; padding never counts as
    coverage. ``recorded_bytes`` is the stored size from the save
    log, and ``values`` optionally carries the slice values for a
    probe tensor.
    """

    shard_id: str
    rank: int
    tensor: str
    start: int
    end: int
    state_kind: str = "parameter"
    dtype: str = "float32"
    padded_elements: int = 0
    recorded_bytes: Optional[int] = None
    values: Optional[tuple] = None

    def __post_init__(self) -> None:
        _check_name("shard_id", self.shard_id)
        _check_int("rank", self.rank, 0)
        _check_name("tensor", self.tensor)
        _check_int("start", self.start, 0)
        _check_int("end", self.end, 0)
        if self.end < self.start:
            raise ValueError(
                f"end {self.end} is before start {self.start}")
        if self.state_kind not in STATE_KINDS:
            raise ValueError(
                f"state_kind must be one of {STATE_KINDS}, "
                f"got {self.state_kind!r}")
        _check_name("dtype", self.dtype)
        _check_int("padded_elements", self.padded_elements, 0)
        _check_optional_int("recorded_bytes", self.recorded_bytes, 0)
        values = _check_values("values", self.values)
        if values is not None and len(values) != self.end - self.start:
            raise ValueError(
                f"values for shard {self.shard_id} has {len(values)} "
                f"elements, slice holds {self.end - self.start}")
        object.__setattr__(self, "values", values)

    @property
    def elements(self) -> int:
        """Real elements in the slice, padding excluded."""
        return self.end - self.start

    @property
    def stored_elements(self) -> int:
        """Elements in the stored buffer, padding included."""
        return self.elements + self.padded_elements


@dataclass(frozen=True)
class CheckpointShardThresholds:
    """Floors and tolerances for a clean verdict.

    ``min_tensors`` is the manifest size below which a clean
    partition proves too little to call sound. ``value_tolerance``
    is the largest absolute reconstruction error still counted as
    the same element. ``require_reconstruction`` demands probe
    values on every tensor; without them the verdict reads
    ``unknown`` rather than sound on ranges alone.
    """

    min_tensors: int = 4
    value_tolerance: float = 0.0
    require_reconstruction: bool = False

    def __post_init__(self) -> None:
        _check_int("min_tensors", self.min_tensors, 1)
        tolerance = _check_number("value_tolerance", self.value_tolerance)
        if tolerance < 0:
            raise ValueError("value_tolerance must be at least 0")
        object.__setattr__(self, "value_tolerance", tolerance)
        if not isinstance(self.require_reconstruction, bool):
            raise ValueError("require_reconstruction must be a bool")


@dataclass(frozen=True)
class TensorShardSummary:
    """Per tensor coverage outcome for the parameter slices."""

    tensor: str
    numel: int
    covered_elements: int
    gap_elements: int
    overlap_elements: int
    shard_count: int
    reconstruction_mismatches: Optional[int]
    max_reconstruction_error: Optional[float]


@dataclass
class CheckpointShardSummary:
    """The audit result: verdict, coverage totals, and reasons."""

    run: str
    verdict: str
    tensor_count: int
    shard_count: int
    world_size: Optional[int]
    total_elements: int
    covered_elements: int
    gap_elements: int
    overlap_elements: int
    padded_elements: int
    padding_fraction: float
    stored_bytes: Optional[int]
    rank_stored_elements: tuple
    balance_ratio: Optional[float]
    missing_state_kinds: tuple
    reconstruction_mismatches: int
    max_reconstruction_error: Optional[float]
    tensor_summaries: tuple = ()
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "run": self.run,
            "verdict": self.verdict,
            "tensor_count": self.tensor_count,
            "shard_count": self.shard_count,
            "world_size": self.world_size,
            "total_elements": self.total_elements,
            "covered_elements": self.covered_elements,
            "gap_elements": self.gap_elements,
            "overlap_elements": self.overlap_elements,
            "padded_elements": self.padded_elements,
            "padding_fraction": self.padding_fraction,
            "stored_bytes": self.stored_bytes,
            "rank_stored_elements": list(self.rank_stored_elements),
            "balance_ratio": self.balance_ratio,
            "missing_state_kinds": list(self.missing_state_kinds),
            "reconstruction_mismatches":
                self.reconstruction_mismatches,
            "max_reconstruction_error": self.max_reconstruction_error,
            "reasons": list(self.reasons),
        }


def coverage_gaps(slices: Sequence[tuple], numel: int) -> list:
    """Uncovered ``[start, end)`` ranges inside ``[0, numel)``.

    ``slices`` is a sequence of ``(start, end)`` pairs. Ranges are
    clipped to the tensor, so an out of range slice contributes
    only its in range part here; the audit flags the excess
    separately.
    """
    _check_int("numel", numel, 1)
    clipped = []
    for start, end in slices:
        lo = max(0, min(start, numel))
        hi = max(lo, min(end, numel))
        if hi > lo:
            clipped.append((lo, hi))
    clipped.sort()
    gaps = []
    cursor = 0
    for lo, hi in clipped:
        if lo > cursor:
            gaps.append((cursor, lo))
        cursor = max(cursor, hi)
    if cursor < numel:
        gaps.append((cursor, numel))
    return gaps


def slices_overlap_elements(slices: Sequence[tuple],
                            numel: int) -> int:
    """Elements covered by more than one slice, counted once each.

    An element covered three times still counts once, so the
    number reads as how much of the tensor has disputed ownership,
    not how many duplicate copies exist.
    """
    _check_int("numel", numel, 1)
    events = []
    for start, end in slices:
        lo = max(0, min(start, numel))
        hi = max(lo, min(end, numel))
        if hi > lo:
            events.append((lo, 1))
            events.append((hi, -1))
    events.sort()
    overlap = 0
    depth = 0
    previous = None
    for position, delta in events:
        if previous is not None and depth > 1:
            overlap += position - previous
        depth += delta
        previous = position
    return overlap


def expected_shard_bytes(shard: CheckpointShard) -> Optional[int]:
    """Stored bytes a shard should occupy, or None if unknowable.

    Returns ``None`` for a dtype outside the width table, because
    guessing a width would manufacture a verdict.
    """
    if not isinstance(shard, CheckpointShard):
        raise ValueError("shard must be a CheckpointShard")
    width = DTYPE_BYTES.get(shard.dtype)
    if width is None:
        return None
    return shard.stored_elements * width


def reconstruct_values(shards: Sequence[CheckpointShard]) -> tuple:
    """Concatenate shard values in range order.

    Every shard must carry values; the caller decides whether a
    missing probe record is a fault or thin evidence.
    """
    ordered = sorted(shards, key=lambda shard: (shard.start, shard.end))
    values: list = []
    for shard in ordered:
        if shard.values is None:
            raise ValueError(
                f"shard {shard.shard_id} carries no values")
        values.extend(shard.values)
    return tuple(values)


def reshard_plan(tensor: CheckpointTensor,
                 world_size: int) -> tuple:
    """Balanced contiguous slices for a resume at ``world_size``.

    Returns one ``(rank, start, end)`` triple per rank. Slice
    sizes differ by at most one element, earlier ranks take the
    remainder, and ranks past the element count get an empty slice
    at the end of the tensor. The plan covers the tensor exactly
    once by construction; auditing the shards a loader actually
    wrote against it is the caller's check.
    """
    if not isinstance(tensor, CheckpointTensor):
        raise ValueError("tensor must be a CheckpointTensor")
    _check_int("world_size", world_size, 1)
    base, remainder = divmod(tensor.numel, world_size)
    plan = []
    cursor = 0
    for rank in range(world_size):
        size = base + (1 if rank < remainder else 0)
        plan.append((rank, cursor, cursor + size))
        cursor += size
    return tuple(plan)


def tensors_needed_for_floor(thresholds: Optional[
        CheckpointShardThresholds] = None) -> int:
    """Manifest tensors a clean verdict needs under the floors."""
    limits = thresholds or CheckpointShardThresholds()
    return limits.min_tensors


def audit_checkpoint_shards(
        run: str,
        tensors: Sequence[CheckpointTensor],
        shards: Sequence[CheckpointShard],
        world_size: Optional[int] = None,
        required_state_kinds: Optional[Sequence[str]] = None,
        claimed_complete: bool = False,
        claimed_total_bytes: Optional[int] = None,
        max_padding_fraction: Optional[float] = None,
        max_balance_ratio: Optional[float] = None,
        thresholds: Optional[CheckpointShardThresholds] = None,
) -> CheckpointShardSummary:
    """Audit a sharded checkpoint against its tensor manifest.

    ``world_size`` is the number of ranks that saved; without it
    rank validity and balance cannot be judged and a clean verdict
    reads ``unknown``. ``required_state_kinds`` names the optimiser
    state kinds every tensor must carry beside its parameters, for
    example ``("exp_avg", "exp_avg_sq")`` for Adam. Claims are
    gated only when made: ``claimed_complete`` asserts a resumable
    checkpoint, ``claimed_total_bytes`` the stored size, and the
    two bounds cap padding fraction and rank balance ratio.
    """
    _check_name("run", run)
    manifest = list(tensors)
    if not manifest:
        raise ValueError("tensors must not be empty")
    for tensor in manifest:
        if not isinstance(tensor, CheckpointTensor):
            raise ValueError("tensors must be CheckpointTensor entries")
    rows = list(shards)
    for shard in rows:
        if not isinstance(shard, CheckpointShard):
            raise ValueError("shards must be CheckpointShard entries")
    if world_size is not None:
        _check_int("world_size", world_size, 1)
    required_kinds: Optional[tuple] = None
    if required_state_kinds is not None:
        required_kinds = tuple(required_state_kinds)
        for kind in required_kinds:
            if kind not in STATE_KINDS or kind == "parameter":
                raise ValueError(
                    "required_state_kinds must name non-parameter "
                    f"kinds from {STATE_KINDS}, got {kind!r}")
        if len(set(required_kinds)) != len(required_kinds):
            raise ValueError("required_state_kinds repeats a kind")
    if not isinstance(claimed_complete, bool):
        raise ValueError("claimed_complete must be a bool")
    _check_optional_int("claimed_total_bytes", claimed_total_bytes, 0)
    for name, bound in (("max_padding_fraction", max_padding_fraction),
                        ("max_balance_ratio", max_balance_ratio)):
        if bound is not None:
            value = _check_number(name, bound)
            if value < 0:
                raise ValueError(f"{name} must be at least 0")
    limits = thresholds or CheckpointShardThresholds()

    faults: list = []
    unknowns: list = []

    by_name: dict = {}
    for tensor in manifest:
        if tensor.name in by_name:
            faults.append(
                f"manifest lists tensor {tensor.name} twice")
        by_name[tensor.name] = tensor

    seen_ids: set = set()
    for shard in rows:
        if shard.shard_id in seen_ids:
            faults.append(f"shard id {shard.shard_id} recorded twice")
        seen_ids.add(shard.shard_id)
        tensor = by_name.get(shard.tensor)
        if tensor is None:
            faults.append(
                f"shard {shard.shard_id} names tensor "
                f"{shard.tensor} outside the manifest")
            continue
        if shard.end > tensor.numel:
            faults.append(
                f"shard {shard.shard_id} reaches element "
                f"{shard.end} of {shard.tensor}, past its "
                f"{tensor.numel} elements, so padding or a stale "
                f"range was saved as real data")
        if shard.dtype != tensor.dtype:
            faults.append(
                f"shard {shard.shard_id} stores {shard.tensor} as "
                f"{shard.dtype}, manifest says {tensor.dtype}")
        if world_size is not None and shard.rank >= world_size:
            faults.append(
                f"shard {shard.shard_id} sits on rank {shard.rank}, "
                f"outside the declared world of {world_size}")
        expected = expected_shard_bytes(shard)
        if shard.recorded_bytes is not None:
            if expected is None:
                unknowns.append(
                    f"shard {shard.shard_id} dtype {shard.dtype} "
                    f"has no known width, byte size unchecked")
            elif shard.recorded_bytes != expected:
                faults.append(
                    f"shard {shard.shard_id} recorded "
                    f"{shard.recorded_bytes} bytes, its "
                    f"{shard.stored_elements} stored elements at "
                    f"{shard.dtype} take {expected}")

    def slices_for(name: str, kind: str) -> list:
        return [shard for shard in rows
                if shard.tensor == name and shard.state_kind == kind]

    total_elements = sum(t.numel for t in manifest)
    covered_total = 0
    gap_total = 0
    overlap_total = 0
    reconstruction_mismatches = 0
    max_error: Optional[float] = None
    tensor_summaries = []
    for tensor in manifest:
        parameter_shards = slices_for(tensor.name, "parameter")
        ranges = [(s.start, s.end) for s in parameter_shards]
        gaps = coverage_gaps(ranges, tensor.numel)
        gap_elements = sum(end - start for start, end in gaps)
        overlap = slices_overlap_elements(ranges, tensor.numel)
        covered = tensor.numel - gap_elements
        covered_total += covered
        gap_total += gap_elements
        overlap_total += overlap
        if gap_elements:
            faults.append(
                f"{tensor.name} has {gap_elements} of "
                f"{tensor.numel} elements in no shard, first gap "
                f"[{gaps[0][0]}, {gaps[0][1]})")
        if overlap:
            faults.append(
                f"{tensor.name} has {overlap} elements covered by "
                f"more than one shard, so ownership is disputed")
        mismatches: Optional[int] = None
        tensor_max_error: Optional[float] = None
        if tensor.values is not None:
            if all(s.values is not None for s in parameter_shards) \
                    and parameter_shards:
                rebuilt = reconstruct_values(parameter_shards)
                if len(rebuilt) != tensor.numel:
                    mismatches = abs(len(rebuilt) - tensor.numel)
                    faults.append(
                        f"{tensor.name} slices rebuild "
                        f"{len(rebuilt)} elements, manifest holds "
                        f"{tensor.numel}")
                else:
                    errors = [abs(a - b) for a, b in
                              zip(rebuilt, tensor.values)]
                    mismatches = sum(
                        1 for error in errors
                        if error > limits.value_tolerance)
                    tensor_max_error = max(errors) if errors else 0.0
                    if mismatches:
                        faults.append(
                            f"{tensor.name} reconstruction differs "
                            f"at {mismatches} elements, largest "
                            f"error {tensor_max_error:.6g}, so a "
                            f"slice is shifted, stale, or swapped")
                reconstruction_mismatches += mismatches or 0
                if tensor_max_error is not None:
                    max_error = tensor_max_error if max_error is None \
                        else max(max_error, tensor_max_error)
            elif limits.require_reconstruction:
                unknowns.append(
                    f"{tensor.name} carries expected values but its "
                    f"shards do not, reconstruction unchecked")
        elif limits.require_reconstruction:
            unknowns.append(
                f"{tensor.name} has no probe values, reconstruction "
                f"unchecked")
        tensor_summaries.append(TensorShardSummary(
            tensor=tensor.name,
            numel=tensor.numel,
            covered_elements=covered,
            gap_elements=gap_elements,
            overlap_elements=overlap,
            shard_count=len(parameter_shards),
            reconstruction_mismatches=mismatches,
            max_reconstruction_error=tensor_max_error))

    missing_kinds: list = []
    if required_kinds:
        for tensor in manifest:
            for kind in required_kinds:
                kind_shards = slices_for(tensor.name, kind)
                ranges = [(s.start, s.end) for s in kind_shards]
                gaps = coverage_gaps(ranges, tensor.numel)
                gap_elements = sum(e - s for s, e in gaps)
                overlap = slices_overlap_elements(ranges, tensor.numel)
                if gap_elements or overlap:
                    label = f"{tensor.name}:{kind}"
                    missing_kinds.append(label)
                    faults.append(
                        f"{label} state covers "
                        f"{tensor.numel - gap_elements} of "
                        f"{tensor.numel} elements with {overlap} "
                        f"overlapped, so moments would resume "
                        f"attached to the wrong elements")
    elif claimed_complete:
        unknowns.append(
            "completeness claimed with no required optimiser state "
            "kinds declared, so parameter coverage alone cannot "
            "prove a resumable checkpoint")

    padded_total = sum(s.padded_elements for s in rows)
    stored_total = sum(s.stored_elements for s in rows)
    padding_fraction = padded_total / stored_total \
        if stored_total else 0.0
    if max_padding_fraction is not None \
            and padding_fraction > max_padding_fraction:
        faults.append(
            f"padding fraction {padding_fraction:.4f} exceeds the "
            f"claimed bound {max_padding_fraction:.4f}")

    byte_sizes = [expected_shard_bytes(s) for s in rows]
    stored_bytes: Optional[int] = None
    if all(size is not None for size in byte_sizes):
        stored_bytes = sum(size for size in byte_sizes if size)
    if claimed_total_bytes is not None:
        if stored_bytes is None:
            unknowns.append(
                "total bytes claimed but a shard dtype has no "
                "known width, so the claim cannot be recomputed")
        elif claimed_total_bytes != stored_bytes:
            faults.append(
                f"claimed total {claimed_total_bytes} bytes, "
                f"shards recompute to {stored_bytes}")

    rank_stored: tuple = ()
    balance_ratio: Optional[float] = None
    if world_size is None:
        unknowns.append(
            "world size undeclared, so rank validity and balance "
            "cannot be judged")
    else:
        per_rank = [0] * world_size
        for shard in rows:
            if shard.rank < world_size:
                per_rank[shard.rank] += shard.stored_elements
        rank_stored = tuple(per_rank)
        lightest = min(per_rank)
        heaviest = max(per_rank)
        if lightest == 0:
            balance_ratio = math.inf if heaviest else None
            if heaviest and max_balance_ratio is not None:
                faults.append(
                    "a rank stored nothing while others stored "
                    f"{heaviest} elements, balance is unbounded "
                    f"against the claimed bound "
                    f"{max_balance_ratio:.4f}")
        else:
            balance_ratio = heaviest / lightest
            if max_balance_ratio is not None \
                    and balance_ratio > max_balance_ratio:
                faults.append(
                    f"rank balance ratio {balance_ratio:.4f} "
                    f"exceeds the claimed bound "
                    f"{max_balance_ratio:.4f}, heaviest rank holds "
                    f"{heaviest} stored elements, lightest "
                    f"{lightest}")

    if claimed_complete and (gap_total or overlap_total):
        faults.append(
            "completeness claimed while parameter coverage has "
            f"{gap_total} gap and {overlap_total} overlapped "
            "elements")

    if len(manifest) < limits.min_tensors:
        unknowns.append(
            f"manifest holds {len(manifest)} tensors, below the "
            f"floor of {limits.min_tensors} for a clean verdict")

    reasons = [f"fault: {fault}" for fault in faults]
    reasons += [f"unknown: {item}" for item in unknowns]
    if faults:
        verdict = "unsound"
        reasons.append(
            f"verdict unsound: {len(faults)} invariant breaks "
            f"across {len(rows)} shards")
    elif unknowns:
        verdict = "unknown"
        reasons.append(
            "verdict unknown: no invariant broke, but the record "
            "is too thin or incomplete to call the checkpoint "
            "sound")
    else:
        verdict = "sound"
        reasons.append(
            f"verdict sound: {len(manifest)} tensors partition "
            f"exactly once across {len(rows)} shards, "
            f"{covered_total} of {total_elements} elements "
            f"covered with no gap or overlap")

    return CheckpointShardSummary(
        run=run,
        verdict=verdict,
        tensor_count=len(manifest),
        shard_count=len(rows),
        world_size=world_size,
        total_elements=total_elements,
        covered_elements=covered_total,
        gap_elements=gap_total,
        overlap_elements=overlap_total,
        padded_elements=padded_total,
        padding_fraction=padding_fraction,
        stored_bytes=stored_bytes,
        rank_stored_elements=rank_stored,
        balance_ratio=balance_ratio,
        missing_state_kinds=tuple(missing_kinds),
        reconstruction_mismatches=reconstruction_mismatches,
        max_reconstruction_error=max_error,
        tensor_summaries=tuple(tensor_summaries),
        reasons=reasons)


def checkpoint_shard_markdown(
        summary: CheckpointShardSummary) -> str:
    """Render the audit summary as a short markdown report."""
    if not isinstance(summary, CheckpointShardSummary):
        raise ValueError("summary must be a CheckpointShardSummary")
    balance = "n/a" if summary.balance_ratio is None else (
        "unbounded" if math.isinf(summary.balance_ratio)
        else f"{summary.balance_ratio:.4f}")
    stored = "n/a" if summary.stored_bytes is None \
        else str(summary.stored_bytes)
    lines = [
        f"# Checkpoint shard audit: {summary.run}",
        "",
        f"Verdict: **{summary.verdict}**, {summary.tensor_count} "
        f"tensors, {summary.shard_count} shards, world size "
        f"{summary.world_size}.",
        "",
        f"- Elements covered: {summary.covered_elements} of "
        f"{summary.total_elements} "
        f"(gap {summary.gap_elements}, "
        f"overlap {summary.overlap_elements})",
        f"- Padding: {summary.padded_elements} elements, fraction "
        f"{summary.padding_fraction:.4f} of stored",
        f"- Stored bytes recomputed: {stored}",
        f"- Rank stored elements: "
        f"{list(summary.rank_stored_elements)}, balance ratio "
        f"{balance}",
        f"- Missing optimiser state: "
        f"{list(summary.missing_state_kinds)}",
        f"- Reconstruction mismatches: "
        f"{summary.reconstruction_mismatches}",
        "",
        *[f"- {reason}" for reason in summary.reasons],
        "",
    ]
    return "\n".join(lines)
