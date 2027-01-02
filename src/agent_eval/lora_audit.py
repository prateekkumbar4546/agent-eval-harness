"""LoRA adapter merge audit.

A merged LoRA checkpoint usually rests on a config line: rank 16,
alpha 32, target modules q_proj and v_proj. The arithmetic behind
that line fails quietly in ways a load that does not raise will
never announce. The scaling factor is where most of it hides:
``alpha / r`` and the rsLoRA ``alpha / sqrt(r)`` differ by a factor
of ``sqrt(r)``, alpha dropped entirely leaves the adapter at unit
scale, and a merge run twice on an already merged checkpoint adds
the adapter twice while the config still reads merged once. An
adapter applied to a module outside the target set, a target module
whose adapter was dropped on export, A and B swapped in the record,
and a base weight that drifted between training and merging all
produce a checkpoint that loads, runs, and is not the model the
config describes.

This module audits the claim from caller supplied probe records.
Nothing here loads a checkpoint, runs a model, or touches a device;
base values, adapter values, and merged values are taken as given.

- Each ``LoraModule`` in the manifest carries a name, the full row
  and column counts of the weight, and whether the module is in
  the declared target set. Each ``LoraMerge`` record carries the
  module name, probe values for the base weight, the adapter
  matrices A and B over the matching probe rows and columns, the
  recorded merged probe values, and optionally the alpha the merge
  actually used, for recipes that override alpha per module. Probe
  values are a slice: A holds one row per rank component over the
  probe columns, B holds the probe rows over one column per rank
  component, and base and merged hold the probe rows by probe
  columns block.
- The merge is recomputed module by module as ``merged = base +
  scale * B @ A`` under the declared scaling mode:
  ``alpha_over_r`` scales by ``alpha / r``, ``alpha_over_sqrt_r``
  by ``alpha / sqrt(r)``, and ``unit`` by one, for recipes that
  fold the scale into the adapter weights themselves. A recorded
  alpha that differs from the declared alpha is a fault, because
  an undeclared per module override is a different recipe from the
  one in the config. A module outside the target set must come
  through unchanged and carry no adapter, so a norm gain or bias
  that moved is priced as a fault on that module. A target module
  with no adapter in the record, a manifest module with no merge
  record, a repeated record, and a record naming a module outside
  the manifest are faults.
- Shapes are checked before values. The probe block must fit
  inside the declared weight, A and B must agree on the inner
  dimension, that dimension must equal the declared rank, and the
  probe block of base and merged must have the same shape. A and B
  swapped in the record break at least one of those on any
  non-square probe, which is why the example probes are not
  square.
- The recorded delta carries its own bound. ``merged - base`` for
  a rank ``r`` adapter has rank at most ``r`` on any probe block,
  whatever A and B were, so a recorded delta whose probe rank
  passes the declared rank was not produced by that adapter: it
  is a full fine tuning delta, a drifted base, or a second merge
  of something else, priced by the rank it actually shows. The
  rank is computed by Gaussian elimination with partial pivoting
  and a pivot tolerance relative to the largest delta element.
- Trainable parameters are priced from the manifest, not the
  claim: each targeted module contributes ``r * (rows + cols)``
  adapter parameters, and a claimed trainable count or targeted
  module count must recompute exactly. Delta sizes are priced as
  recorded: mean and largest absolute delta per probe element and
  the probe Frobenius norm of the delta against the base, gated
  when bounds on the mean or the relative norm are claimed.
- Thin evidence reads ``unknown``: fewer targeted modules than
  the floor, a probe block thinner than the floor, a recipe field
  left undeclared where it could change the recomputation, or a
  record whose delta is zero on every targeted module, because a
  merge that moved nothing proves nothing about the scaling. A
  proven fault reads ``unsound`` at any sample size; the floors
  only gate a clean verdict. Undeclared fields stop mattering
  where they cannot change the result: at rank one the two alpha
  modes coincide, and at alpha zero the mode is immaterial,
  though a zero alpha merge is vacuous and reads ``unknown`` on
  the zero delta rule anyway.

Verdicts: ``sound`` when every invariant holds on enough targeted
modules with the recipe declared; ``unsound`` when any invariant
breaks or a claim is contradicted; ``unknown`` on thin evidence
or a missing record.

Limits, stated plainly: the audit checks recorded probe values,
not the checkpoint. Base values recorded from the wrong module, a
scaling misreported in every record the same way, or a fault
touching probe rows and columns the caller did not record all
pass as long as the recorded arithmetic is consistent. Only the
three named scaling modes are recomputed: DoRA magnitude vectors,
adapter dropout, weight decomposed variants, and merges that
dequantise a quantised base before adding the adapter must be
declared as what they are rather than borrowed under a plain LoRA
claim, and this audit will call such a record unsound instead of
guessing the variant. The rank bound only bites where the probe
block is larger than the rank in both dimensions, and tolerance
must sit above the rounding of the recorded values and below the
smallest fault worth catching: merged weights kept in float16, or
an adapter whose whole delta is near 1e-4, need the tolerance
chosen with that scale in mind, because an absolute tolerance
wider than the delta cannot see a wrong scaling at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

__all__ = [
    "SCALING_MODES",
    "LoraMerge",
    "LoraModule",
    "LoraModuleSummary",
    "LoraSummary",
    "LoraThresholds",
    "adapter_parameter_count",
    "audit_lora_merge",
    "delta_matrix",
    "expected_merged",
    "lora_markdown",
    "lora_scaling",
    "matrix_rank",
    "modules_needed_for_floor",
]

VERDICTS = ("sound", "unsound", "unknown")
SCALING_MODES = ("alpha_over_r", "alpha_over_sqrt_r", "unit")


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


def _check_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_matrix(name: str, value: Any,
                  required: bool = True) -> Optional[tuple]:
    if value is None:
        if required:
            raise ValueError(f"{name} must be a matrix of numbers")
        return None
    if isinstance(value, (str, bytes)) \
            or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a matrix of numbers")
    rows = []
    width = None
    for row in value:
        if isinstance(row, (str, bytes)) \
                or not isinstance(row, Sequence):
            raise ValueError(
                f"{name} must be a sequence of row sequences")
        checked = tuple(_check_number(name, item) for item in row)
        if not checked:
            raise ValueError(f"{name} rows must not be empty")
        if width is None:
            width = len(checked)
        elif len(checked) != width:
            raise ValueError(
                f"{name} is ragged: row widths {width} and "
                f"{len(checked)}")
        rows.append(checked)
    if not rows:
        raise ValueError(f"{name} must not be empty")
    return tuple(rows)


def _shape(matrix: tuple) -> tuple:
    return len(matrix), len(matrix[0])


@dataclass(frozen=True)
class LoraModule:
    """One module in the merge manifest.

    ``rows`` and ``cols`` are the full weight dimensions, output
    by input. ``targeted`` says whether the module is in the
    declared target set; a module outside it must come through
    the merge unchanged and carry no adapter.
    """

    name: str
    rows: int
    cols: int
    targeted: bool = True

    def __post_init__(self) -> None:
        _check_name("name", self.name)
        _check_int("rows", self.rows, 1)
        _check_int("cols", self.cols, 1)
        if not isinstance(self.targeted, bool):
            raise ValueError(
                f"targeted must be a bool, got {self.targeted!r}")


@dataclass(frozen=True)
class LoraMerge:
    """One recorded merge for one module.

    ``base`` and ``merged`` hold the same probe block of the
    weight before and after merging. ``lora_a`` holds one row per
    rank component over the probe columns and ``lora_b`` the
    probe rows over one column per rank component, so the adapter
    delta on the probe block is ``scale * lora_b @ lora_a``.
    ``recorded_alpha`` carries the alpha the merge actually used
    where the recipe overrides it per module.
    """

    module: str
    base: tuple
    merged: tuple
    lora_a: Optional[tuple] = None
    lora_b: Optional[tuple] = None
    recorded_alpha: Optional[float] = None

    def __post_init__(self) -> None:
        _check_name("module", self.module)
        object.__setattr__(self, "base",
                           _check_matrix("base", self.base))
        object.__setattr__(self, "merged",
                           _check_matrix("merged", self.merged))
        for field_name in ("lora_a", "lora_b"):
            object.__setattr__(
                self, field_name,
                _check_matrix(field_name, getattr(self, field_name),
                              required=False))
        if self.recorded_alpha is not None:
            alpha = _check_number("recorded_alpha",
                                  self.recorded_alpha)
            if alpha < 0.0:
                raise ValueError(
                    "recorded_alpha must be at least 0, got "
                    f"{self.recorded_alpha!r}")
            object.__setattr__(self, "recorded_alpha", alpha)


@dataclass(frozen=True)
class LoraThresholds:
    """Floors and tolerances for a clean verdict.

    ``min_targeted_modules`` is the targeted manifest size below
    which clean arithmetic proves too little to call sound, and
    ``min_probe_elements`` the same for the probe block of one
    targeted module. ``value_tolerance`` is the largest absolute
    probe error still counted as the same value, and
    ``rank_tolerance`` the pivot size, relative to the largest
    delta element, below which a direction counts as absent when
    the recorded delta rank is computed.
    """

    min_targeted_modules: int = 4
    min_probe_elements: int = 16
    value_tolerance: float = 1e-6
    rank_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        _check_int("min_targeted_modules",
                   self.min_targeted_modules, 1)
        _check_int("min_probe_elements", self.min_probe_elements, 1)
        for name in ("value_tolerance", "rank_tolerance"):
            value = _check_number(name, getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be at least 0")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class LoraModuleSummary:
    """Per module merge outcome."""

    module: str
    targeted: bool
    probe_rows: Optional[int]
    probe_cols: Optional[int]
    adapter_rank: Optional[int]
    mismatched_elements: int
    max_merge_error: Optional[float]
    mean_abs_delta: Optional[float]
    delta_rank: Optional[int]


@dataclass
class LoraSummary:
    """The audit result: verdict, recomputed totals, and reasons."""

    run: str
    verdict: str
    module_count: int
    targeted_count: int
    record_count: int
    rank: Optional[int]
    alpha: Optional[float]
    scaling_mode: Optional[str]
    scale: Optional[float]
    trainable_parameters: Optional[int]
    mismatched_modules: int
    mismatched_elements: int
    max_merge_error: Optional[float]
    mean_abs_delta: Optional[float]
    max_abs_delta: Optional[float]
    relative_delta_norm: Optional[float]
    max_delta_rank: Optional[int]
    module_summaries: tuple = ()
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "run": self.run,
            "verdict": self.verdict,
            "module_count": self.module_count,
            "targeted_count": self.targeted_count,
            "record_count": self.record_count,
            "rank": self.rank,
            "alpha": self.alpha,
            "scaling_mode": self.scaling_mode,
            "scale": self.scale,
            "trainable_parameters": self.trainable_parameters,
            "mismatched_modules": self.mismatched_modules,
            "mismatched_elements": self.mismatched_elements,
            "max_merge_error": self.max_merge_error,
            "mean_abs_delta": self.mean_abs_delta,
            "max_abs_delta": self.max_abs_delta,
            "relative_delta_norm": self.relative_delta_norm,
            "max_delta_rank": self.max_delta_rank,
            "reasons": list(self.reasons),
        }


def lora_scaling(alpha: float, rank: int,
                 scaling_mode: str = "alpha_over_r") -> float:
    """Scaling factor a declared recipe applies to ``B @ A``.

    ``alpha_over_r`` is the plain LoRA factor, ``alpha_over_sqrt_r``
    the rsLoRA factor that keeps the update scale steadier as the
    rank grows, and ``unit`` folds the scale into the adapter
    weights and applies one. The two alpha modes differ by
    ``sqrt(rank)``, which is the whole fault this audit prices
    when one is run under a claim of the other.
    """
    if scaling_mode not in SCALING_MODES:
        raise ValueError(
            f"scaling_mode must be one of {SCALING_MODES}, "
            f"got {scaling_mode!r}")
    checked_alpha = _check_number("alpha", alpha)
    if checked_alpha < 0.0:
        raise ValueError(
            f"alpha must be at least 0, got {alpha!r}")
    _check_int("rank", rank, 1)
    if scaling_mode == "unit":
        return 1.0
    if scaling_mode == "alpha_over_sqrt_r":
        return checked_alpha / math.sqrt(rank)
    return checked_alpha / rank


def adapter_parameter_count(rows: int, cols: int, rank: int) -> int:
    """Adapter parameters one targeted module carries.

    A holds ``rank * cols`` values and B holds ``rows * rank``, so
    the trainable count a recipe claims must recompute from the
    manifest dimensions and the declared rank, not from the
    headline.
    """
    _check_int("rows", rows, 1)
    _check_int("cols", cols, 1)
    _check_int("rank", rank, 1)
    return rank * (rows + cols)


def delta_matrix(base: Sequence, merged: Sequence) -> tuple:
    """Recorded delta ``merged - base`` on the probe block."""
    checked_base = _check_matrix("base", base)
    checked_merged = _check_matrix("merged", merged)
    if _shape(checked_base) != _shape(checked_merged):
        raise ValueError(
            "base and merged must hold the same probe shape, got "
            f"{_shape(checked_base)} and {_shape(checked_merged)}")
    return tuple(
        tuple(new - old for new, old in zip(merged_row, base_row))
        for merged_row, base_row in zip(checked_merged, checked_base))


def expected_merged(base: Sequence, lora_a: Sequence,
                    lora_b: Sequence, scale: float) -> tuple:
    """One recomputed merge: ``base + scale * B @ A`` on the probe.

    A holds one row per rank component over the probe columns and
    B the probe rows over one column per rank component. Shapes
    that cannot multiply are a caller error here; the audit
    reports the same shapes as faults on the record instead.
    """
    checked_base = _check_matrix("base", base)
    checked_a = _check_matrix("lora_a", lora_a)
    checked_b = _check_matrix("lora_b", lora_b)
    checked_scale = _check_number("scale", scale)
    probe_rows, probe_cols = _shape(checked_base)
    a_rows, a_cols = _shape(checked_a)
    b_rows, b_cols = _shape(checked_b)
    if a_cols != probe_cols or b_rows != probe_rows \
            or a_rows != b_cols:
        raise ValueError(
            "adapter shapes do not fit the probe block: base "
            f"{probe_rows}x{probe_cols}, lora_a {a_rows}x{a_cols}, "
            f"lora_b {b_rows}x{b_cols}")
    merged = []
    for i in range(probe_rows):
        row = []
        for j in range(probe_cols):
            delta = sum(checked_b[i][k] * checked_a[k][j]
                        for k in range(a_rows))
            row.append(checked_base[i][j] + checked_scale * delta)
        merged.append(tuple(row))
    return tuple(merged)


def matrix_rank(matrix: Sequence,
                rank_tolerance: float = 1e-8) -> int:
    """Rank of a probe matrix by Gaussian elimination.

    Partial pivoting, with a pivot counted only when it passes
    ``rank_tolerance`` times the largest absolute element, so
    rounding in the recorded values does not invent directions
    and a genuinely full rank delta still shows every direction
    it carries. An all zero matrix has rank zero.
    """
    checked = _check_matrix("matrix", matrix)
    tolerance = _check_number("rank_tolerance", rank_tolerance)
    if tolerance < 0:
        raise ValueError("rank_tolerance must be at least 0")
    rows = [list(row) for row in checked]
    largest = max(abs(value) for row in rows for value in row)
    if largest == 0.0:
        return 0
    floor = tolerance * largest
    rank = 0
    row_count = len(rows)
    col_count = len(rows[0])
    for col in range(col_count):
        if rank >= row_count:
            break
        pivot = max(range(rank, row_count),
                    key=lambda i: abs(rows[i][col]))
        if abs(rows[pivot][col]) <= floor:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        pivot_value = rows[rank][col]
        for i in range(rank + 1, row_count):
            factor = rows[i][col] / pivot_value
            if factor == 0.0:
                continue
            for j in range(col, col_count):
                rows[i][j] -= factor * rows[rank][j]
        rank += 1
    return rank


def modules_needed_for_floor(
        thresholds: Optional[LoraThresholds] = None) -> int:
    """Targeted modules a clean verdict needs under the floors."""
    limits = thresholds or LoraThresholds()
    return limits.min_targeted_modules


def audit_lora_merge(
        run: str,
        modules: Sequence[LoraModule],
        records: Sequence[LoraMerge],
        rank: Optional[int] = None,
        alpha: Optional[float] = None,
        scaling_mode: Optional[str] = None,
        claimed_trainable_parameters: Optional[int] = None,
        claimed_targeted_modules: Optional[int] = None,
        max_mean_abs_delta: Optional[float] = None,
        max_relative_delta_norm: Optional[float] = None,
        thresholds: Optional[LoraThresholds] = None,
) -> LoraSummary:
    """Audit recorded LoRA merges against the declared recipe.

    The recipe fields declare the adapter; leaving one undeclared
    reads ``unknown`` on a clean record where that field could
    change the recomputation. A record may carry its own alpha,
    which must then match the declared one, and a record set with
    an alpha on every targeted module needs no declared alpha to
    recompute, though the claim itself is still priced against
    any declared value. Claims are gated only when made:
    ``claimed_trainable_parameters`` and
    ``claimed_targeted_modules`` must recompute from the manifest,
    and the two delta bounds price how far the merge moved the
    probe values, in mean absolute terms and as a Frobenius norm
    against the base.
    """
    _check_name("run", run)
    manifest = list(modules)
    if not manifest:
        raise ValueError("modules must not be empty")
    for module in manifest:
        if not isinstance(module, LoraModule):
            raise ValueError("modules must be LoraModule entries")
    rows_in = list(records)
    for record in rows_in:
        if not isinstance(record, LoraMerge):
            raise ValueError("records must be LoraMerge entries")
    declared_rank = None
    if rank is not None:
        declared_rank = _check_int("rank", rank, 1)
    declared_alpha = None
    if alpha is not None:
        declared_alpha = _check_number("alpha", alpha)
        if declared_alpha < 0.0:
            raise ValueError(
                f"alpha must be at least 0, got {alpha!r}")
    if scaling_mode is not None and scaling_mode not in SCALING_MODES:
        raise ValueError(
            f"scaling_mode must be one of {SCALING_MODES}, "
            f"got {scaling_mode!r}")
    if claimed_trainable_parameters is not None:
        _check_int("claimed_trainable_parameters",
                   claimed_trainable_parameters, 0)
    if claimed_targeted_modules is not None:
        _check_int("claimed_targeted_modules",
                   claimed_targeted_modules, 0)
    for name, bound in (("max_mean_abs_delta", max_mean_abs_delta),
                        ("max_relative_delta_norm",
                         max_relative_delta_norm)):
        if bound is not None:
            checked = _check_number(name, bound)
            if checked < 0:
                raise ValueError(f"{name} must be at least 0")
    limits = thresholds or LoraThresholds()
    tolerance = limits.value_tolerance

    faults: list = []
    unknowns: list = []

    by_name: dict = {}
    for module in manifest:
        if module.name in by_name:
            faults.append(
                f"manifest lists module {module.name} twice")
        by_name[module.name] = module
    targeted = [module for module in by_name.values()
                if module.targeted]
    targeted_count = len(targeted)

    record_by_name: dict = {}
    for record in rows_in:
        if record.module not in by_name:
            faults.append(
                f"merge record names module {record.module} "
                "outside the manifest, so it merged outside the "
                "declared module set")
            continue
        if record.module in record_by_name:
            faults.append(
                f"{record.module} has two merge records, so the "
                "module was merged twice or logged twice")
        record_by_name[record.module] = record

    # Recipe fields only block a clean verdict where they could
    # change the recomputation or the claim being priced.
    if declared_rank is None and targeted_count:
        unknowns.append(
            "rank undeclared, so the adapter size and the delta "
            "rank bound cannot be priced against a claim")
    targeted_records = [record_by_name[module.name]
                        for module in targeted
                        if module.name in record_by_name]
    alpha_known_everywhere = targeted_records and all(
        record.recorded_alpha is not None
        for record in targeted_records)
    if declared_alpha is None and targeted_count \
            and not alpha_known_everywhere \
            and scaling_mode != "unit":
        unknowns.append(
            "alpha undeclared and not recorded on every targeted "
            "module, so the scaling cannot be recomputed")
    if scaling_mode is None and targeted_count:
        alpha_for_mode = declared_alpha
        if alpha_for_mode is None and alpha_known_everywhere:
            alpha_for_mode = targeted_records[0].recorded_alpha
        mode_matters = True
        if alpha_for_mode == 0.0 or declared_rank == 1:
            mode_matters = False
        if mode_matters:
            unknowns.append(
                "scaling mode undeclared, so alpha over r and "
                "alpha over sqrt(r) cannot be told apart")

    trainable = None
    if declared_rank is not None:
        trainable = sum(
            adapter_parameter_count(module.rows, module.cols,
                                    declared_rank)
            for module in targeted)
    if claimed_trainable_parameters is not None:
        if trainable is None:
            unknowns.append(
                "trainable parameters claimed but rank "
                "undeclared, so the count cannot be recomputed")
        elif claimed_trainable_parameters != trainable:
            faults.append(
                f"claimed {claimed_trainable_parameters} trainable "
                f"parameters, the manifest recomputes {trainable} "
                f"at rank {declared_rank} over {targeted_count} "
                "targeted modules")
    if claimed_targeted_modules is not None \
            and claimed_targeted_modules != targeted_count:
        faults.append(
            f"claimed {claimed_targeted_modules} targeted "
            f"modules, the manifest holds {targeted_count}")

    scale = None
    if declared_rank is not None and scaling_mode is not None \
            and (declared_alpha is not None
                 or scaling_mode == "unit"):
        scale = lora_scaling(declared_alpha or 0.0, declared_rank,
                             scaling_mode)

    mismatched_modules = 0
    mismatched_elements = 0
    max_merge_error: Optional[float] = None
    delta_sizes: list = []
    delta_norm_sq = 0.0
    base_norm_sq = 0.0
    delta_ranks: list = []
    module_summaries = []
    any_nonzero_delta = False

    for module in manifest:
        record = record_by_name.get(module.name)
        if record is None:
            faults.append(
                f"{module.name} is in the manifest but has no "
                "merge record, so it merged or was dropped "
                "outside the record")
            module_summaries.append(LoraModuleSummary(
                module=module.name, targeted=module.targeted,
                probe_rows=None, probe_cols=None,
                adapter_rank=None, mismatched_elements=0,
                max_merge_error=None, mean_abs_delta=None,
                delta_rank=None))
            continue

        probe_rows, probe_cols = _shape(record.base)
        merged_rows, merged_cols = _shape(record.merged)
        module_mismatched = 0
        module_max_error: Optional[float] = None
        module_deltas: list = []
        adapter_rank = None
        observed_rank = None

        if probe_rows > module.rows or probe_cols > module.cols:
            faults.append(
                f"{module.name} probe block is {probe_rows}x"
                f"{probe_cols} against a declared weight of "
                f"{module.rows}x{module.cols}, so the record "
                "does not describe this module")
        same_shape = (probe_rows, probe_cols) == (merged_rows,
                                                  merged_cols)
        if not same_shape:
            faults.append(
                f"{module.name} merged probe is {merged_rows}x"
                f"{merged_cols} against a base probe of "
                f"{probe_rows}x{probe_cols}, so the merge "
                "changed the weight shape")
        else:
            delta = delta_matrix(record.base, record.merged)
            for base_row, delta_row in zip(record.base, delta):
                for base_value, delta_value in zip(base_row,
                                                   delta_row):
                    module_deltas.append(abs(delta_value))
                    if module.targeted:
                        base_norm_sq += base_value * base_value
                        delta_norm_sq += delta_value * delta_value
            if module.targeted:
                delta_sizes.extend(module_deltas)
                if any(value > tolerance
                       for value in module_deltas):
                    any_nonzero_delta = True
                largest_delta = max(module_deltas) \
                    if module_deltas else 0.0
                # Rounding at the value tolerance on every probe
                # element is a direction of norm at most the
                # tolerance times the root of the element count,
                # so the pivot floor never sits below that: a
                # smaller direction is rounding in the recorded
                # values, not a direction the adapter carried.
                rank_floor = limits.rank_tolerance
                if largest_delta > 0.0:
                    rank_floor = max(
                        rank_floor,
                        tolerance
                        * math.sqrt(probe_rows * probe_cols)
                        / largest_delta)
                observed_rank = matrix_rank(delta, rank_floor)
                delta_ranks.append(observed_rank)
                if declared_rank is not None \
                        and observed_rank > declared_rank:
                    faults.append(
                        f"{module.name} recorded delta has probe "
                        f"rank {observed_rank} past the declared "
                        f"rank {declared_rank}, so the delta was "
                        "not produced by this adapter alone")

        if record.recorded_alpha is not None \
                and declared_alpha is not None \
                and abs(record.recorded_alpha - declared_alpha) \
                > tolerance:
            faults.append(
                f"{module.name} recorded alpha "
                f"{record.recorded_alpha:.6g} against a declared "
                f"alpha of {declared_alpha:.6g}, so the merge "
                "used an undeclared per module override")

        if not module.targeted:
            if record.lora_a is not None \
                    or record.lora_b is not None:
                faults.append(
                    f"{module.name} is outside the target set "
                    "but carries an adapter in the record")
            if same_shape and module_deltas \
                    and max(module_deltas) > tolerance:
                faults.append(
                    f"{module.name} is outside the target set "
                    "but its merged values moved by up to "
                    f"{max(module_deltas):.6g}, so something "
                    "outside the declared recipe changed it")
                module_mismatched = sum(
                    1 for value in module_deltas
                    if value > tolerance)
                module_max_error = max(module_deltas)
        else:
            if record.lora_a is None or record.lora_b is None:
                faults.append(
                    f"{module.name} is a targeted module with no "
                    "adapter in the record, so its adapter was "
                    "dropped on merge or export")
            else:
                a_rows, a_cols = _shape(record.lora_a)
                b_rows, b_cols = _shape(record.lora_b)
                adapter_rank = a_rows
                shapes_fit = True
                if a_cols != probe_cols or b_rows != probe_rows:
                    faults.append(
                        f"{module.name} adapter shapes lora_a "
                        f"{a_rows}x{a_cols} and lora_b "
                        f"{b_rows}x{b_cols} do not fit the "
                        f"{probe_rows}x{probe_cols} probe block, "
                        "so A and B are swapped, transposed, or "
                        "from another module")
                    shapes_fit = False
                if a_rows != b_cols:
                    faults.append(
                        f"{module.name} adapter inner dimensions "
                        f"disagree: lora_a has {a_rows} rows and "
                        f"lora_b has {b_cols} columns, so the "
                        "two halves are not one adapter")
                    shapes_fit = False
                if declared_rank is not None \
                        and a_rows != declared_rank:
                    faults.append(
                        f"{module.name} adapter carries rank "
                        f"{a_rows} against a declared rank of "
                        f"{declared_rank}")
                module_alpha = record.recorded_alpha
                if module_alpha is None:
                    module_alpha = declared_alpha
                module_scale = None
                if scaling_mode == "unit":
                    module_scale = 1.0
                elif scaling_mode is not None \
                        and module_alpha is not None \
                        and a_rows >= 1:
                    module_scale = lora_scaling(
                        module_alpha, a_rows, scaling_mode)
                elif scaling_mode is None \
                        and module_alpha is not None \
                        and a_rows == 1:
                    module_scale = module_alpha
                if shapes_fit and same_shape \
                        and module_scale is not None:
                    expected = expected_merged(
                        record.base, record.lora_a, record.lora_b,
                        module_scale)
                    errors = [
                        abs(recorded - wanted)
                        for recorded_row, wanted_row in zip(
                            record.merged, expected)
                        for recorded, wanted in zip(recorded_row,
                                                    wanted_row)]
                    module_max_error = max(errors) if errors else 0.0
                    module_mismatched = sum(
                        1 for error in errors if error > tolerance)
                    if module_mismatched:
                        faults.append(
                            f"{module.name} recorded merged "
                            "values differ from the recomputed "
                            f"merge at {module_mismatched} of "
                            f"{len(errors)} probe elements, "
                            "largest error "
                            f"{module_max_error:.6g}, so the "
                            "applied scaling, adapter, or base "
                            "was not the declared recipe")

        if module_mismatched:
            mismatched_modules += 1
            mismatched_elements += module_mismatched
        if module_max_error is not None:
            max_merge_error = module_max_error \
                if max_merge_error is None \
                else max(max_merge_error, module_max_error)
        module_summaries.append(LoraModuleSummary(
            module=module.name, targeted=module.targeted,
            probe_rows=probe_rows, probe_cols=probe_cols,
            adapter_rank=adapter_rank,
            mismatched_elements=module_mismatched,
            max_merge_error=module_max_error,
            mean_abs_delta=(sum(module_deltas) / len(module_deltas)
                            if module_deltas else None),
            delta_rank=observed_rank))

    mean_abs_delta = sum(delta_sizes) / len(delta_sizes) \
        if delta_sizes else None
    max_abs_delta = max(delta_sizes) if delta_sizes else None
    relative_delta_norm = None
    if base_norm_sq > 0.0:
        relative_delta_norm = math.sqrt(delta_norm_sq) \
            / math.sqrt(base_norm_sq)
    if max_mean_abs_delta is not None:
        if mean_abs_delta is None:
            unknowns.append(
                "mean delta bound claimed but no targeted delta "
                "could be measured, so the bound cannot be judged")
        elif mean_abs_delta > max_mean_abs_delta:
            faults.append(
                f"mean absolute delta {mean_abs_delta:.6g} "
                "exceeds the claimed bound "
                f"{max_mean_abs_delta:.6g}")
    if max_relative_delta_norm is not None:
        if relative_delta_norm is None:
            unknowns.append(
                "relative delta bound claimed but the base probe "
                "norm is zero or unmeasured, so the bound cannot "
                "be judged")
        elif relative_delta_norm > max_relative_delta_norm:
            faults.append(
                f"relative delta norm {relative_delta_norm:.6g} "
                "exceeds the claimed bound "
                f"{max_relative_delta_norm:.6g}")

    if targeted_count < limits.min_targeted_modules:
        unknowns.append(
            f"manifest holds {targeted_count} targeted modules, "
            f"below the floor of {limits.min_targeted_modules} "
            "for a clean verdict")
    thin_probes = [
        summary.module for summary in module_summaries
        if summary.targeted and summary.probe_rows is not None
        and summary.probe_rows * summary.probe_cols
        < limits.min_probe_elements]
    if thin_probes:
        unknowns.append(
            "probe blocks below the floor of "
            f"{limits.min_probe_elements} elements on "
            f"{', '.join(thin_probes)}, so the merge arithmetic "
            "is checked on too little of each weight")
    if targeted_count and not any_nonzero_delta:
        unknowns.append(
            "recorded delta is zero on every targeted module, "
            "so the merge moved nothing and the scaling claim "
            "is untested by this record")

    reasons = [f"fault: {fault}" for fault in faults]
    reasons += [f"unknown: {item}" for item in unknowns]
    if faults:
        verdict = "unsound"
        reasons.append(
            f"verdict unsound: {len(faults)} invariant breaks "
            f"across {len(rows_in)} merge records")
    elif unknowns:
        verdict = "unknown"
        reasons.append(
            "verdict unknown: no invariant broke, but the record "
            "is too thin or incomplete to call the merge sound")
    else:
        verdict = "sound"
        reasons.append(
            f"verdict sound: {targeted_count} targeted modules "
            f"recompute at rank {declared_rank} alpha "
            f"{declared_alpha if declared_alpha is not None else 'recorded'} "
            f"under {scaling_mode or 'alpha_over_r'} scaling, "
            f"mean absolute delta {mean_abs_delta:.6g}, "
            f"{trainable} trainable parameters")

    return LoraSummary(
        run=run,
        verdict=verdict,
        module_count=len(manifest),
        targeted_count=targeted_count,
        record_count=len(rows_in),
        rank=declared_rank,
        alpha=declared_alpha,
        scaling_mode=scaling_mode,
        scale=scale,
        trainable_parameters=trainable,
        mismatched_modules=mismatched_modules,
        mismatched_elements=mismatched_elements,
        max_merge_error=max_merge_error,
        mean_abs_delta=mean_abs_delta,
        max_abs_delta=max_abs_delta,
        relative_delta_norm=relative_delta_norm,
        max_delta_rank=max(delta_ranks) if delta_ranks else None,
        module_summaries=tuple(module_summaries),
        reasons=reasons)


def lora_markdown(summary: LoraSummary) -> str:
    """Render the audit summary as a short markdown report."""
    if not isinstance(summary, LoraSummary):
        raise ValueError("summary must be a LoraSummary")

    def shown(value: Optional[float]) -> str:
        return "n/a" if value is None else f"{value:.6g}"

    lines = [
        f"# LoRA merge audit: {summary.run}",
        "",
        f"Verdict: **{summary.verdict}**, "
        f"{summary.targeted_count} targeted of "
        f"{summary.module_count} modules, "
        f"{summary.record_count} merge records, rank "
        f"{summary.rank}, alpha {shown(summary.alpha)}, "
        f"scaling {summary.scaling_mode} at scale "
        f"{shown(summary.scale)}, trainable parameters "
        f"{summary.trainable_parameters}.",
        "",
        f"- Mismatched modules: {summary.mismatched_modules} "
        f"({summary.mismatched_elements} probe elements, largest "
        f"error {shown(summary.max_merge_error)})",
        f"- Absolute delta: mean {shown(summary.mean_abs_delta)}, "
        f"largest {shown(summary.max_abs_delta)}, relative norm "
        f"{shown(summary.relative_delta_norm)}",
        f"- Largest recorded delta rank: {summary.max_delta_rank}",
        "",
        *[f"- {reason}" for reason in summary.reasons],
        "",
    ]
    return "\n".join(lines)
