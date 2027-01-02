"""Exponential moving average shadow weight audit.

An EMA claim usually rests on a config line: decay 0.999, shadow
weights swapped in for evaluation. The arithmetic behind that line
fails quietly in ways a loss curve does not announce. A decay
applied per micro step under gradient accumulation averages over a
far shorter horizon than the config says, because the shadow moved
several times per optimiser step. A shadow updated before the
optimiser step averages the previous weights, so it lags one step
behind its own log. A warmup decay schedule left on after warmup,
or a constant decay where the recipe declared warmup, changes the
effective horizon early in training exactly when the shadow is
most sensitive. A shadow initialised at zero and evaluated without
debiasing is shrunk toward zero by the weight still sitting on the
initialisation, and the same debias applied to a shadow initialised
as a copy of the weights inflates it instead. An eval swap that
restores the shadow into the training weights, or never swaps at
all while reporting EMA numbers, corrupts either the run or the
report. And a tensor left out of the shadow set, a buffer or a
newly added layer, is evaluated at its online values under an EMA
headline.

This module audits the claim from caller supplied probe records.
Nothing here runs a trainer or touches a device; online values,
recorded shadow values, and swap records are taken as given.

- Each ``EmaTensor`` in the manifest carries a name, its element
  count, and optionally its initial probe values. Each
  ``EmaUpdate`` carries the optimiser step, the tensor name, the
  online probe values after that step, the recorded shadow values
  after the update, and optionally the recorded decay used and the
  recorded debiased shadow values. Each ``EmaSwap`` carries the
  step, tensor, online and shadow values at swap time, the values
  evaluation actually ran on, the values restored for training,
  and which source evaluation claimed to use.
- The shadow is recomputed update by update per tensor in step
  order: ``shadow = d * shadow + (1 - d) * online``, starting
  from the initial values for a ``copy`` init or zeros for a
  ``zero`` init. The decay at each update recomputes from the
  declared schedule: ``constant`` uses the declared decay at every
  update, ``warmup`` uses ``min(decay, (1 + n) / (10 + n))`` at
  the n-th applied update, the common ramp that keeps the early
  shadow from averaging in the random initialisation. A recorded
  decay or recorded shadow that disagrees with the recomputation
  beyond tolerance is a fault, priced by mismatched updates,
  mismatched elements, and the largest absolute error.
- Cadence is checked against the declared ``update_every``: the
  steps recorded for a tensor must be spaced exactly that far
  apart. A wider gap is a skipped update, a narrower gap is an
  update on a micro step or another step the recipe did not
  declare, and a repeated step is a double update. A manifest
  tensor with no updates at all is a fault, because it would be
  evaluated at online values under an EMA claim. A claimed total
  update count must match the distinct steps recorded.
- Debiasing recomputes from the decays actually applied. A zero
  init shadow carries weight ``prod(d)`` on the zero
  initialisation after the recorded updates, so the debiased
  shadow is the shadow divided by ``1 - prod(d)``. A copy init
  needs no correction, so a recorded debiased value there must
  equal the shadow itself; dividing a copy init shadow by the
  zero init factor is a fault. Recorded debiased values are
  checked against the recomputed shadow, not the recorded one.
- Horizon accounting recomputes from the declared decay: the
  effective horizon is ``1 / (1 - decay)`` updates, and the weight
  still on the initialisation after the recorded updates is the
  product of the applied decays. A claimed horizon that disagrees,
  an initial weight past a claimed bound, and a final shadow to
  online gap past a claimed bound are faults. ``ema_weights``
  exposes the weight each recorded update and the initialisation
  carry in the final shadow, so a claim about how much of the
  shadow is recent can be checked directly.
- The recorded shadow must also lie inside the per element range
  spanned by the initialisation and every online value seen so
  far. A convex average cannot leave that range, so a recorded
  shadow outside it was not produced by averaging the recorded
  online values at any decay in the unit interval.
- Swap records are checked where supplied: evaluation values must
  equal the claimed source, shadow for an EMA claim or online for
  an online claim, and restored values must equal the online
  values, because training that resumes from the shadow is a
  different run. Where a swap step matches a recorded update, its
  shadow values must also match the recomputed shadow at that
  step; a swap that cannot be tied to an update reads ``unknown``
  on that check rather than passing silently.
- Thin evidence reads ``unknown``: fewer manifest tensors than the
  floor, fewer updates per tensor than the floor, a decay,
  schedule, or init kind left undeclared, or initial values
  missing for a copy init. A proven fault reads ``unsound`` at
  any sample size; the floors only gate a clean verdict.

Verdicts: ``sound`` when every invariant holds on enough tensors
and updates with the recipe declared; ``unsound`` when any
invariant breaks or a claim is contradicted; ``unknown`` on thin
evidence or a missing record.

Limits, stated plainly: the audit checks recorded probe values,
not the training run. Online values recorded from the wrong
tensor, a shadow updated on tensors outside the manifest, or an
optimiser step that never happened all pass as long as the
recorded arithmetic is consistent. Probe values cover only the
elements the caller recorded, so a fault touching other elements
of a large tensor is invisible unless probes rotate. The warmup
schedule is the one formula named above; a trainer using a
different ramp must record its decays and declare the schedule it
actually ran, and this audit will call that record unsound under
a warmup claim rather than guessing the variant. Tolerance must
sit above the rounding of the recorded values and below the
smallest fault worth catching, and a shadow kept in half precision
needs a looser tolerance than one kept in float32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

__all__ = [
    "DECAY_SCHEDULES",
    "INIT_KINDS",
    "SWAP_SOURCES",
    "EmaSummary",
    "EmaSwap",
    "EmaTensor",
    "EmaTensorSummary",
    "EmaThresholds",
    "EmaUpdate",
    "audit_ema",
    "debias_factor",
    "effective_decay",
    "effective_horizon",
    "ema_markdown",
    "ema_weights",
    "expected_shadow",
    "updates_needed_for_floor",
]

VERDICTS = ("sound", "unsound", "unknown")
DECAY_SCHEDULES = ("constant", "warmup")
INIT_KINDS = ("copy", "zero")
SWAP_SOURCES = ("ema", "online")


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


def _check_values(name: str, value: Any,
                  required: bool = True) -> Optional[tuple]:
    if value is None:
        if required:
            raise ValueError(f"{name} must be a sequence of numbers")
        return None
    if isinstance(value, (str, bytes)) \
            or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of numbers")
    values = tuple(_check_number(name, item) for item in value)
    if not values:
        raise ValueError(f"{name} must not be empty")
    return values


def _check_decay(value: Any) -> float:
    decay = _check_number("decay", value)
    if decay < 0.0 or decay >= 1.0:
        raise ValueError(
            f"decay must be in [0, 1), got {value!r}; a decay of 1 "
            "never moves the shadow and has no finite horizon")
    return decay


@dataclass(frozen=True)
class EmaTensor:
    """One tensor in the EMA manifest.

    ``numel`` is the element count the probe values are drawn
    from; probe tuples may hold fewer elements than ``numel`` when
    the caller records a slice, but every record for the tensor
    must hold the same number of probe elements. ``initial_values``
    carries the probe values at shadow initialisation, required
    to recompute a ``copy`` init shadow.
    """

    name: str
    numel: int
    initial_values: Optional[tuple] = None

    def __post_init__(self) -> None:
        _check_name("name", self.name)
        _check_int("numel", self.numel, 1)
        values = _check_values(
            "initial_values", self.initial_values, required=False)
        if values is not None and len(values) > self.numel:
            raise ValueError(
                f"initial_values for {self.name} has {len(values)} "
                f"elements, numel is {self.numel}")
        object.__setattr__(self, "initial_values", values)


@dataclass(frozen=True)
class EmaUpdate:
    """One recorded shadow update for one tensor.

    ``step`` is the optimiser step after which the update ran,
    ``online_values`` the probe values of the training weights
    after that step, and ``recorded_shadow`` the probe values of
    the shadow after the update. ``recorded_decay`` is the decay
    the trainer logged for this update, and ``recorded_debiased``
    the debiased shadow values if the trainer computed them.
    """

    step: int
    tensor: str
    online_values: tuple
    recorded_shadow: tuple
    recorded_decay: Optional[float] = None
    recorded_debiased: Optional[tuple] = None

    def __post_init__(self) -> None:
        _check_int("step", self.step, 0)
        _check_name("tensor", self.tensor)
        online = _check_values("online_values", self.online_values)
        shadow = _check_values("recorded_shadow", self.recorded_shadow)
        if len(online) != len(shadow):
            raise ValueError(
                "online_values and recorded_shadow must hold the "
                f"same probe count, got {len(online)} and "
                f"{len(shadow)}")
        object.__setattr__(self, "online_values", online)
        object.__setattr__(self, "recorded_shadow", shadow)
        if self.recorded_decay is not None:
            decay = _check_number("recorded_decay",
                                  self.recorded_decay)
            object.__setattr__(self, "recorded_decay", decay)
        debiased = _check_values(
            "recorded_debiased", self.recorded_debiased,
            required=False)
        if debiased is not None and len(debiased) != len(online):
            raise ValueError(
                "recorded_debiased must hold the same probe count "
                f"as online_values, got {len(debiased)} and "
                f"{len(online)}")
        object.__setattr__(self, "recorded_debiased", debiased)


@dataclass(frozen=True)
class EmaSwap:
    """One recorded eval swap for one tensor.

    ``online_values`` and ``shadow_values`` are the probe values
    at swap time, ``eval_values`` what evaluation actually ran
    on, and ``restored_values`` what training resumed from.
    ``claimed_source`` is ``ema`` when the reported numbers claim
    shadow weights and ``online`` when they claim training
    weights.
    """

    step: int
    tensor: str
    online_values: tuple
    shadow_values: tuple
    eval_values: tuple
    restored_values: tuple
    claimed_source: str = "ema"

    def __post_init__(self) -> None:
        _check_int("step", self.step, 0)
        _check_name("tensor", self.tensor)
        lengths = set()
        for field_name in ("online_values", "shadow_values",
                           "eval_values", "restored_values"):
            values = _check_values(field_name,
                                   getattr(self, field_name))
            object.__setattr__(self, field_name, values)
            lengths.add(len(values))
        if len(lengths) != 1:
            raise ValueError(
                "swap value tuples must hold the same probe count")
        if self.claimed_source not in SWAP_SOURCES:
            raise ValueError(
                f"claimed_source must be one of {SWAP_SOURCES}, "
                f"got {self.claimed_source!r}")


@dataclass(frozen=True)
class EmaThresholds:
    """Floors and tolerances for a clean verdict.

    ``min_tensors`` and ``min_updates_per_tensor`` are the
    manifest size and update count below which clean arithmetic
    proves too little to call sound. ``value_tolerance`` is the
    largest absolute probe error still counted as the same value,
    and ``decay_tolerance`` the same for a recorded decay.
    """

    min_tensors: int = 4
    min_updates_per_tensor: int = 8
    value_tolerance: float = 1e-6
    decay_tolerance: float = 1e-9

    def __post_init__(self) -> None:
        _check_int("min_tensors", self.min_tensors, 1)
        _check_int("min_updates_per_tensor",
                   self.min_updates_per_tensor, 1)
        for name in ("value_tolerance", "decay_tolerance"):
            value = _check_number(name, getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be at least 0")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class EmaTensorSummary:
    """Per tensor update outcome."""

    tensor: str
    numel: int
    updates: int
    first_step: Optional[int]
    last_step: Optional[int]
    mismatched_updates: int
    max_shadow_error: Optional[float]
    final_gap: Optional[float]


@dataclass
class EmaSummary:
    """The audit result: verdict, recomputed totals, and reasons."""

    run: str
    verdict: str
    tensor_count: int
    update_records: int
    distinct_steps: int
    decay: Optional[float]
    schedule: Optional[str]
    init_kind: Optional[str]
    horizon: Optional[float]
    initial_weight: Optional[float]
    mismatched_updates: int
    mismatched_elements: int
    max_shadow_error: Optional[float]
    hull_violations: int
    final_gap_mean: Optional[float]
    final_gap_max: Optional[float]
    swap_count: int
    swap_faults: int
    tensor_summaries: tuple = ()
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "run": self.run,
            "verdict": self.verdict,
            "tensor_count": self.tensor_count,
            "update_records": self.update_records,
            "distinct_steps": self.distinct_steps,
            "decay": self.decay,
            "schedule": self.schedule,
            "init_kind": self.init_kind,
            "horizon": self.horizon,
            "initial_weight": self.initial_weight,
            "mismatched_updates": self.mismatched_updates,
            "mismatched_elements": self.mismatched_elements,
            "max_shadow_error": self.max_shadow_error,
            "hull_violations": self.hull_violations,
            "final_gap_mean": self.final_gap_mean,
            "final_gap_max": self.final_gap_max,
            "swap_count": self.swap_count,
            "swap_faults": self.swap_faults,
            "reasons": list(self.reasons),
        }


def effective_decay(decay: float, schedule: str,
                    update_index: int) -> float:
    """Decay applied at the ``update_index``-th update, 1 based.

    ``constant`` returns the declared decay. ``warmup`` returns
    ``min(decay, (1 + n) / (10 + n))`` at update n, so the first
    update keeps only 2/11 of the initialisation and the applied
    decay rises toward the declared decay as updates accumulate.
    """
    declared = _check_decay(decay)
    if schedule not in DECAY_SCHEDULES:
        raise ValueError(
            f"schedule must be one of {DECAY_SCHEDULES}, "
            f"got {schedule!r}")
    _check_int("update_index", update_index, 1)
    if schedule == "constant":
        return declared
    return min(declared, (1 + update_index) / (10 + update_index))


def effective_horizon(decay: float) -> float:
    """Effective averaging horizon in updates, ``1 / (1 - decay)``."""
    return 1.0 / (1.0 - _check_decay(decay))


def ema_weights(decays: Sequence[float]) -> tuple:
    """Weight of the initialisation and of each update in the shadow.

    ``decays`` holds the applied decay at each update in order.
    Returns ``(initial_weight, update_weights)`` where the update
    weights are in update order and everything sums to 1: update
    i enters with weight ``1 - d_i`` and is then shrunk by every
    later decay.
    """
    applied = [_check_decay(d) for d in decays]
    weights = [0.0] * len(applied)
    suffix = 1.0
    for index in range(len(applied) - 1, -1, -1):
        weights[index] = (1.0 - applied[index]) * suffix
        suffix *= applied[index]
    return suffix, tuple(weights)


def debias_factor(decays: Sequence[float], init_kind: str) -> float:
    """Divisor that debiases a shadow after the given updates.

    A ``zero`` init shadow is the debiased average scaled by
    ``1 - prod(decays)``, so that is the factor. A ``copy`` init
    shadow is already a full convex average and its factor is 1,
    so applying the zero init correction to it inflates the
    weights.
    """
    if init_kind not in INIT_KINDS:
        raise ValueError(
            f"init_kind must be one of {INIT_KINDS}, "
            f"got {init_kind!r}")
    applied = [_check_decay(d) for d in decays]
    if init_kind == "copy":
        return 1.0
    product = 1.0
    for decay in applied:
        product *= decay
    return 1.0 - product


def expected_shadow(initial_values: Sequence[float],
                    online_history: Sequence[Sequence[float]],
                    decays: Sequence[float]) -> tuple:
    """Shadow probe values after applying the updates in order."""
    shadow = list(_check_values("initial_values", initial_values))
    history = list(online_history)
    applied = [_check_decay(d) for d in decays]
    if len(history) != len(applied):
        raise ValueError(
            "online_history and decays must hold the same count, "
            f"got {len(history)} and {len(applied)}")
    for online, decay in zip(history, applied):
        values = _check_values("online_values", online)
        if len(values) != len(shadow):
            raise ValueError(
                "online values must hold the same probe count as "
                "the initial values")
        shadow = [decay * old + (1.0 - decay) * new
                  for old, new in zip(shadow, values)]
    return tuple(shadow)


def updates_needed_for_floor(
        thresholds: Optional[EmaThresholds] = None) -> int:
    """Updates per tensor a clean verdict needs under the floors."""
    limits = thresholds or EmaThresholds()
    return limits.min_updates_per_tensor


def audit_ema(
        run: str,
        tensors: Sequence[EmaTensor],
        updates: Sequence[EmaUpdate],
        decay: Optional[float] = None,
        schedule: Optional[str] = None,
        init_kind: Optional[str] = None,
        update_every: int = 1,
        swaps: Sequence[EmaSwap] = (),
        claimed_update_count: Optional[int] = None,
        claimed_horizon: Optional[float] = None,
        max_initial_weight: Optional[float] = None,
        max_final_gap: Optional[float] = None,
        thresholds: Optional[EmaThresholds] = None,
) -> EmaSummary:
    """Audit recorded EMA shadow updates against the declared recipe.

    ``decay``, ``schedule``, and ``init_kind`` declare the recipe;
    leaving any of them undeclared reads ``unknown`` on a clean
    record, because the shadow cannot be recomputed without them.
    ``update_every`` is the declared cadence in optimiser steps.
    Claims are gated only when made: ``claimed_update_count`` the
    number of distinct update steps, ``claimed_horizon`` the
    effective horizon in updates, and the two bounds cap the
    weight left on the initialisation and the mean final gap
    between shadow and online probe values.
    """
    _check_name("run", run)
    manifest = list(tensors)
    if not manifest:
        raise ValueError("tensors must not be empty")
    for tensor in manifest:
        if not isinstance(tensor, EmaTensor):
            raise ValueError("tensors must be EmaTensor entries")
    rows = list(updates)
    for row in rows:
        if not isinstance(row, EmaUpdate):
            raise ValueError("updates must be EmaUpdate entries")
    swap_rows = list(swaps)
    for swap in swap_rows:
        if not isinstance(swap, EmaSwap):
            raise ValueError("swaps must be EmaSwap entries")
    declared_decay = None if decay is None else _check_decay(decay)
    if schedule is not None and schedule not in DECAY_SCHEDULES:
        raise ValueError(
            f"schedule must be one of {DECAY_SCHEDULES}, "
            f"got {schedule!r}")
    if init_kind is not None and init_kind not in INIT_KINDS:
        raise ValueError(
            f"init_kind must be one of {INIT_KINDS}, "
            f"got {init_kind!r}")
    _check_int("update_every", update_every, 1)
    if claimed_update_count is not None:
        _check_int("claimed_update_count", claimed_update_count, 0)
    for name, bound in (("claimed_horizon", claimed_horizon),
                        ("max_initial_weight", max_initial_weight),
                        ("max_final_gap", max_final_gap)):
        if bound is not None:
            value = _check_number(name, bound)
            if value < 0:
                raise ValueError(f"{name} must be at least 0")
    limits = thresholds or EmaThresholds()
    tolerance = limits.value_tolerance

    faults: list = []
    unknowns: list = []

    by_name: dict = {}
    for tensor in manifest:
        if tensor.name in by_name:
            faults.append(
                f"manifest lists tensor {tensor.name} twice")
        by_name[tensor.name] = tensor

    recipe_declared = declared_decay is not None \
        and schedule is not None and init_kind is not None
    if declared_decay is None:
        unknowns.append(
            "decay undeclared, so the shadow cannot be recomputed")
    if schedule is None:
        unknowns.append(
            "decay schedule undeclared, so the applied decay at "
            "each update cannot be recomputed")
    if init_kind is None:
        unknowns.append(
            "init kind undeclared, so the starting shadow and any "
            "debias cannot be recomputed")

    per_tensor: dict = {name: [] for name in by_name}
    seen_steps: set = set()
    for row in rows:
        if row.tensor not in by_name:
            faults.append(
                f"update at step {row.step} names tensor "
                f"{row.tensor} outside the manifest")
            continue
        key = (row.tensor, row.step)
        if key in seen_steps:
            faults.append(
                f"{row.tensor} has two updates recorded at step "
                f"{row.step}, so the shadow moved twice on one "
                "optimiser step or the step was logged twice")
        seen_steps.add(key)
        per_tensor[row.tensor].append(row)

    distinct_steps = len({row.step for row in rows
                          if row.tensor in by_name})
    if claimed_update_count is not None \
            and claimed_update_count != distinct_steps:
        faults.append(
            f"claimed {claimed_update_count} EMA updates, records "
            f"hold {distinct_steps} distinct update steps")

    mismatched_updates = 0
    mismatched_elements = 0
    max_error: Optional[float] = None
    hull_violations = 0
    final_gaps: list = []
    initial_weights: list = []
    tensor_summaries = []
    recomputed_at: dict = {}

    for tensor in manifest:
        tensor_rows = sorted(per_tensor.get(tensor.name, []),
                             key=lambda row: row.step)
        if not tensor_rows:
            faults.append(
                f"{tensor.name} is in the EMA manifest but has no "
                "recorded update, so it would be evaluated at "
                "online values under an EMA claim")
            tensor_summaries.append(EmaTensorSummary(
                tensor=tensor.name, numel=tensor.numel, updates=0,
                first_step=None, last_step=None,
                mismatched_updates=0, max_shadow_error=None,
                final_gap=None))
            continue

        probe_counts = {len(row.online_values)
                        for row in tensor_rows}
        if tensor.initial_values is not None:
            probe_counts.add(len(tensor.initial_values))
        if len(probe_counts) != 1:
            faults.append(
                f"{tensor.name} records hold probe counts "
                f"{sorted(probe_counts)}, so the records do not "
                "describe the same slice of the tensor")

        steps = [row.step for row in tensor_rows]
        for earlier, later in zip(steps, steps[1:]):
            gap = later - earlier
            if gap > update_every:
                faults.append(
                    f"{tensor.name} updates jump from step "
                    f"{earlier} to {later} at a declared cadence "
                    f"of every {update_every} steps, so "
                    f"{gap // update_every - 1} update(s) were "
                    "skipped or never logged")
            elif 0 < gap < update_every:
                faults.append(
                    f"{tensor.name} updates at steps {earlier} and "
                    f"{later} sit inside the declared cadence of "
                    f"every {update_every} steps, so the shadow "
                    "moved on a step the recipe did not declare, "
                    "for example a gradient accumulation micro step")

        tensor_mismatched = 0
        tensor_max_error: Optional[float] = None
        tensor_final_gap: Optional[float] = None
        if recipe_declared:
            probe_count = len(tensor_rows[0].online_values)
            if init_kind == "zero":
                shadow = [0.0] * probe_count
                hull_lo = [0.0] * probe_count
                hull_hi = [0.0] * probe_count
            elif tensor.initial_values is not None \
                    and len(tensor.initial_values) == probe_count:
                shadow = list(tensor.initial_values)
                hull_lo = list(tensor.initial_values)
                hull_hi = list(tensor.initial_values)
            else:
                shadow = None
                unknowns.append(
                    f"{tensor.name} declares a copy init but "
                    "carries no matching initial probe values, so "
                    "its shadow cannot be recomputed")
            decays = []
            for index, row in enumerate(tensor_rows, start=1):
                applied = effective_decay(
                    declared_decay, schedule, index)
                decays.append(applied)
                if row.recorded_decay is not None and abs(
                        row.recorded_decay - applied) \
                        > limits.decay_tolerance:
                    faults.append(
                        f"{tensor.name} step {row.step} recorded "
                        f"decay {row.recorded_decay:.6g}, the "
                        f"declared {schedule} schedule applies "
                        f"{applied:.6g} at update {index}")
                if shadow is None:
                    continue
                if len(row.online_values) != probe_count:
                    continue
                shadow = [applied * old + (1.0 - applied) * new
                          for old, new in zip(
                              shadow, row.online_values)]
                recomputed_at[(tensor.name, row.step)] = tuple(shadow)
                for position, value in enumerate(row.online_values):
                    hull_lo[position] = min(hull_lo[position], value)
                    hull_hi[position] = max(hull_hi[position], value)
                errors = [abs(a - b) for a, b in zip(
                    row.recorded_shadow, shadow)]
                row_max = max(errors) if errors else 0.0
                tensor_max_error = row_max \
                    if tensor_max_error is None \
                    else max(tensor_max_error, row_max)
                bad = sum(1 for error in errors
                          if error > tolerance)
                if bad:
                    tensor_mismatched += 1
                    mismatched_elements += bad
                    faults.append(
                        f"{tensor.name} step {row.step} recorded "
                        f"shadow differs from the recomputed "
                        f"shadow at {bad} of {len(errors)} probe "
                        f"elements, largest error {row_max:.6g}, "
                        "so the applied decay, the online values, "
                        "or the update timing was not the declared "
                        "recipe")
                outside = sum(
                    1 for position, value in enumerate(
                        row.recorded_shadow)
                    if value < hull_lo[position] - tolerance
                    or value > hull_hi[position] + tolerance)
                if outside:
                    hull_violations += outside
                    faults.append(
                        f"{tensor.name} step {row.step} recorded "
                        f"shadow sits outside the range spanned by "
                        f"the initialisation and online values at "
                        f"{outside} probe elements, which no convex "
                        "average of the recorded values can do")
                if row.recorded_debiased is not None:
                    factor = debias_factor(decays, init_kind)
                    if factor <= 0:
                        faults.append(
                            f"{tensor.name} step {row.step} records "
                            "a debiased shadow before any weight "
                            "has left the initialisation")
                    else:
                        debiased_errors = [
                            abs(recorded - value / factor)
                            for recorded, value in zip(
                                row.recorded_debiased, shadow)]
                        debiased_max = max(debiased_errors) \
                            if debiased_errors else 0.0
                        if debiased_max > tolerance:
                            faults.append(
                                f"{tensor.name} step {row.step} "
                                "recorded debiased shadow differs "
                                "from the recomputed shadow divided "
                                f"by the {init_kind} init factor "
                                f"{factor:.6g}, largest error "
                                f"{debiased_max:.6g}")
            initial_weight, _ = ema_weights(decays)
            initial_weights.append(initial_weight)
            if shadow is not None and tensor_rows:
                last_online = tensor_rows[-1].online_values
                if len(last_online) == len(shadow):
                    gaps = [abs(a - b) for a, b in zip(
                        shadow, last_online)]
                    tensor_final_gap = sum(gaps) / len(gaps) \
                        if gaps else 0.0
                    final_gaps.extend(gaps)

        mismatched_updates += tensor_mismatched
        if tensor_max_error is not None:
            max_error = tensor_max_error if max_error is None \
                else max(max_error, tensor_max_error)
        tensor_summaries.append(EmaTensorSummary(
            tensor=tensor.name, numel=tensor.numel,
            updates=len(tensor_rows),
            first_step=steps[0], last_step=steps[-1],
            mismatched_updates=tensor_mismatched,
            max_shadow_error=tensor_max_error,
            final_gap=tensor_final_gap))

    horizon = None if declared_decay is None \
        else effective_horizon(declared_decay)
    if claimed_horizon is not None:
        if horizon is None:
            unknowns.append(
                "horizon claimed with no decay declared, so the "
                "claim cannot be recomputed")
        elif abs(claimed_horizon - horizon) \
                > max(1e-6, 1e-6 * horizon):
            faults.append(
                f"claimed horizon {claimed_horizon:.6g} updates, "
                f"decay {declared_decay:.6g} recomputes to a "
                f"horizon of {horizon:.6g} updates")

    initial_weight = max(initial_weights) if initial_weights \
        else None
    if max_initial_weight is not None:
        if initial_weight is None:
            unknowns.append(
                "initial weight bound claimed but the recipe is "
                "undeclared, so the weight cannot be recomputed")
        elif initial_weight > max_initial_weight:
            faults.append(
                f"weight still on the initialisation is "
                f"{initial_weight:.6g}, past the claimed bound "
                f"{max_initial_weight:.6g}, so the shadow is "
                "still part initialisation")

    final_gap_mean = sum(final_gaps) / len(final_gaps) \
        if final_gaps else None
    final_gap_max = max(final_gaps) if final_gaps else None
    if max_final_gap is not None:
        if final_gap_mean is None:
            unknowns.append(
                "final gap bound claimed but no shadow could be "
                "recomputed, so the gap cannot be judged")
        elif final_gap_mean > max_final_gap:
            faults.append(
                f"mean final shadow to online gap "
                f"{final_gap_mean:.6g} exceeds the claimed bound "
                f"{max_final_gap:.6g}")

    swap_faults = 0
    for swap in swap_rows:
        if swap.tensor not in by_name:
            swap_faults += 1
            faults.append(
                f"swap at step {swap.step} names tensor "
                f"{swap.tensor} outside the manifest")
            continue
        claimed_values = swap.shadow_values \
            if swap.claimed_source == "ema" else swap.online_values
        eval_error = max(
            (abs(a - b) for a, b in zip(
                swap.eval_values, claimed_values)), default=0.0)
        if eval_error > tolerance:
            swap_faults += 1
            faults.append(
                f"{swap.tensor} step {swap.step} evaluation "
                f"claimed {swap.claimed_source} weights but ran "
                f"on values differing from them by up to "
                f"{eval_error:.6g}")
        restore_error = max(
            (abs(a - b) for a, b in zip(
                swap.restored_values, swap.online_values)),
            default=0.0)
        if restore_error > tolerance:
            swap_faults += 1
            faults.append(
                f"{swap.tensor} step {swap.step} training "
                f"resumed from values differing from the online "
                f"weights by up to {restore_error:.6g}, so the "
                "swap was not undone")
        recomputed = recomputed_at.get((swap.tensor, swap.step))
        if recomputed is None:
            if recipe_declared:
                unknowns.append(
                    f"{swap.tensor} swap at step {swap.step} "
                    "matches no recorded update, so its shadow "
                    "values cannot be tied to the recomputation")
        elif len(recomputed) == len(swap.shadow_values):
            shadow_error = max(
                (abs(a - b) for a, b in zip(
                    swap.shadow_values, recomputed)), default=0.0)
            if shadow_error > tolerance:
                swap_faults += 1
                faults.append(
                    f"{swap.tensor} step {swap.step} swap shadow "
                    f"differs from the recomputed shadow by up "
                    f"to {shadow_error:.6g}")

    if len(manifest) < limits.min_tensors:
        unknowns.append(
            f"manifest holds {len(manifest)} tensors, below the "
            f"floor of {limits.min_tensors} for a clean verdict")
    update_counts = [summary.updates
                     for summary in tensor_summaries]
    if update_counts and min(update_counts) \
            < limits.min_updates_per_tensor:
        unknowns.append(
            f"thinnest tensor holds {min(update_counts)} updates, "
            f"below the floor of "
            f"{limits.min_updates_per_tensor} for a clean verdict")

    reasons = [f"fault: {fault}" for fault in faults]
    reasons += [f"unknown: {item}" for item in unknowns]
    if faults:
        verdict = "unsound"
        reasons.append(
            f"verdict unsound: {len(faults)} invariant breaks "
            f"across {len(rows)} update records")
    elif unknowns:
        verdict = "unknown"
        reasons.append(
            "verdict unknown: no invariant broke, but the record "
            "is too thin or incomplete to call the EMA sound")
    else:
        verdict = "sound"
        reasons.append(
            f"verdict sound: {len(manifest)} tensors recompute "
            f"under decay {declared_decay:.6g} {schedule} from a "
            f"{init_kind} init across {distinct_steps} update "
            f"steps, horizon {horizon:.6g} updates, weight on "
            f"the initialisation {initial_weight:.6g}")

    return EmaSummary(
        run=run,
        verdict=verdict,
        tensor_count=len(manifest),
        update_records=len(rows),
        distinct_steps=distinct_steps,
        decay=declared_decay,
        schedule=schedule,
        init_kind=init_kind,
        horizon=horizon,
        initial_weight=initial_weight,
        mismatched_updates=mismatched_updates,
        mismatched_elements=mismatched_elements,
        max_shadow_error=max_error,
        hull_violations=hull_violations,
        final_gap_mean=final_gap_mean,
        final_gap_max=final_gap_max,
        swap_count=len(swap_rows),
        swap_faults=swap_faults,
        tensor_summaries=tuple(tensor_summaries),
        reasons=reasons)


def ema_markdown(summary: EmaSummary) -> str:
    """Render the audit summary as a short markdown report."""
    if not isinstance(summary, EmaSummary):
        raise ValueError("summary must be an EmaSummary")

    def shown(value: Optional[float]) -> str:
        return "n/a" if value is None else f"{value:.6g}"

    lines = [
        f"# EMA shadow audit: {summary.run}",
        "",
        f"Verdict: **{summary.verdict}**, {summary.tensor_count} "
        f"tensors, {summary.update_records} update records over "
        f"{summary.distinct_steps} steps, decay "
        f"{shown(summary.decay)} {summary.schedule} from a "
        f"{summary.init_kind} init.",
        "",
        f"- Effective horizon: {shown(summary.horizon)} updates",
        f"- Weight on the initialisation: "
        f"{shown(summary.initial_weight)}",
        f"- Mismatched updates: {summary.mismatched_updates} "
        f"({summary.mismatched_elements} probe elements, largest "
        f"error {shown(summary.max_shadow_error)})",
        f"- Hull violations: {summary.hull_violations}",
        f"- Final shadow to online gap: mean "
        f"{shown(summary.final_gap_mean)}, max "
        f"{shown(summary.final_gap_max)}",
        f"- Swaps: {summary.swap_count} recorded, "
        f"{summary.swap_faults} faults",
        "",
        *[f"- {reason}" for reason in summary.reasons],
        "",
    ]
    return "\n".join(lines)
