"""Checkpoint resume equivalence audit: resumed means continued.

A resumed training run is usually declared equivalent to the run
that never stopped because the weights loaded and the loss curve
looks continuous. Weights are the easy part. The state that
decides the next update is mostly invisible: Adam momentum and
variance buffers, the optimiser step count that bias correction
divides by, the learning rate scheduler position, the random
number generator state behind dropout and data shuffling, the
data cursor inside the epoch, and the gradient scaler scale.
Each one has a standard silent failure. Loading weights with a
fresh optimiser zeroes the buffers and resets bias correction,
so the first resumed steps are far larger than the schedule
intends. Rebuilding the scheduler from the config restarts
warmup or replays decay. Reseeding the generator repeats the
same dropout masks and shuffle order the run already saw.
Restarting the data loader at the epoch boundary replays or
skips batches, which quietly changes how many times each example
was trained on. Resetting the scaler to its initial scale invites
the overflow the scaler had already learned to avoid. And a
config edited between checkpoint and resume, a learning rate or
weight decay or warmup length changed in a file nobody diffed,
turns the resumed run into a different run that still reports
the old run's step count.

So the audit compares two snapshots: the checkpoint metadata as
saved, and the resumed state captured immediately after restore,
before any further optimiser step. Equivalence is a conjunction,
not a score. Every check must pass: step position, weights,
optimiser buffers and step count, scheduler position and current
learning rate, generator state, data position, scaler scale, and
config. A measured mismatch fails the verdict. State that was
not measured reads ``unknown``, never equivalent, because an
unlogged buffer is exactly where a silent reset hides. Buffer
counts alone do not clear the optimiser either: buffers that are
present but zeroed pass a count check and still reset the update,
so buffer norms are compared where they are reported.

Two distinctions keep the verdict honest. A config change the
caller declares up front is reported as declared, not silent,
but it still breaks equivalence with the uninterrupted run,
because it does. And the checkpoint itself is checked for
internal consistency, since faithfully restoring a checkpoint
whose data cursor disagrees with its step count, or whose
scheduler position is past the batches consumed, reproduces the
fault faithfully.

Limits, stated plainly: the audit judges caller telemetry, not
checkpoint files, so a hash or count that was recorded wrong
audits wrong. Hash equality proves the recorded state matches,
not that every random stream, worker seed, and library state
was captured in the hash. Buffer norms are a summary; two
different buffer tensors can share a norm, so a norm match is
evidence, not proof, and exact tensor hashes are stronger where
available. The data position arithmetic assumes the checkpoint
sits on an optimiser step boundary with a fixed accumulation
count and a fixed batches per epoch; variable batch sizes,
dropped partial batches, and mid-accumulation checkpoints need
the cursor interpreted by the caller. Nothing here resumes a
run or trains a model; it judges whether the recorded restore
matches the recorded checkpoint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

__all__ = [
    "CheckpointState",
    "ResumeCheck",
    "ResumeConfig",
    "ResumeSummary",
    "ResumeThresholds",
    "audit_resume",
    "config_drift",
    "resume_markdown",
]

VERDICTS = ("equivalent", "not_equivalent", "unknown")
CHECK_STATUSES = ("pass", "fail", "unknown", "declared")

# Optimisers whose per-tensor state buffers are known. An
# optimiser outside this table is judged on checkpoint equality
# alone, because the audit does not guess its state layout.
_BUFFER_LAYOUT = {
    "adam": ("momentum", "variance"),
    "adamw": ("momentum", "variance"),
    "lion": ("momentum",),
    "sgd_momentum": ("momentum",),
    "sgd": (),
}

_CONFIG_FIELDS = (
    "learning_rate", "weight_decay", "warmup_steps",
    "total_steps", "batch_size", "accumulation_steps",
    "optimizer", "mixed_precision",
)


def _check_number(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")


def _check_count(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _check_optional_count(name: str, value: Any, minimum: int) -> None:
    if value is not None:
        _check_count(name, value, minimum)


def _check_optional_positive(name: str, value: Any) -> None:
    if value is not None:
        _check_number(name, value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")


def _check_optional_norm(name: str, value: Any) -> None:
    if value is not None:
        _check_number(name, value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must not be negative")


def _check_optional_hash(name: str, value: Any) -> None:
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError(f"{name} must be a non-empty string or None")


def _close(before: float, after: float, rel_tol: float) -> bool:
    scale = max(abs(before), abs(after), 1e-12)
    return abs(before - after) <= rel_tol * scale


@dataclass(frozen=True)
class ResumeConfig:
    """The training config recorded with a checkpoint or resume.

    ``learning_rate`` is the peak rate the schedule reaches after
    warmup, not the current rate, which lives on the state.
    ``warmup_steps`` and ``total_steps`` count optimiser steps.
    ``total_steps`` and ``batch_size`` may be None when the run
    does not record them; drift in a field recorded on only one
    side reads unknown rather than clean. ``optimizer`` names
    the optimiser family so expected buffer counts can be
    checked; unknown names are judged on equality alone.
    """

    learning_rate: float
    weight_decay: float
    warmup_steps: int
    total_steps: Optional[int] = None
    batch_size: Optional[int] = None
    accumulation_steps: int = 1
    optimizer: str = "adamw"
    mixed_precision: bool = False

    def __post_init__(self) -> None:
        _check_optional_positive("learning_rate", self.learning_rate)
        _check_number("weight_decay", self.weight_decay)
        if not math.isfinite(self.weight_decay) \
                or self.weight_decay < 0:
            raise ValueError("weight_decay must not be negative")
        _check_count("warmup_steps", self.warmup_steps, 0)
        _check_optional_count("total_steps", self.total_steps, 1)
        if self.total_steps is not None \
                and self.warmup_steps > self.total_steps:
            raise ValueError(
                "warmup_steps cannot exceed total_steps: the "
                "schedule would never reach its peak rate")
        _check_optional_count("batch_size", self.batch_size, 1)
        _check_count("accumulation_steps", self.accumulation_steps, 1)
        if not isinstance(self.optimizer, str) or not self.optimizer:
            raise ValueError("optimizer must be a non-empty string")
        if not isinstance(self.mixed_precision, bool):
            raise ValueError("mixed_precision must be a bool")

    @property
    def optimizer_name(self) -> str:
        return self.optimizer.strip().lower().replace("-", "_")


@dataclass(frozen=True)
class CheckpointState:
    """One snapshot: checkpoint metadata, or state after restore.

    ``step`` counts completed optimiser steps. ``data_cursor``
    counts batches consumed inside ``epoch``, so batches consumed
    in total are ``step * accumulation_steps`` and, where
    ``batches_per_epoch`` is known, should also equal
    ``epoch * batches_per_epoch + data_cursor``. Buffer counts
    are per state tensor: an Adam run over 200 parameter tensors
    carries 200 momentum and 200 variance buffers. A count of
    zero is measured absence; None is unmeasured, and the audit
    treats the two differently. ``momentum_norm`` and
    ``variance_norm`` summarise the buffers so present but zeroed
    state is caught. ``current_lr`` is the rate the scheduler
    would apply to the next step. Hashes are caller recorded
    digests of the weights, generator state, and EMA weights.
    """

    step: int
    epoch: int
    data_cursor: int
    config: ResumeConfig
    optimizer_step: Optional[int] = None
    parameter_tensors: Optional[int] = None
    momentum_buffers: Optional[int] = None
    variance_buffers: Optional[int] = None
    momentum_norm: Optional[float] = None
    variance_norm: Optional[float] = None
    scheduler_step: Optional[int] = None
    current_lr: Optional[float] = None
    rng_state_hash: Optional[str] = None
    weights_hash: Optional[str] = None
    ema_hash: Optional[str] = None
    grad_scaler_scale: Optional[float] = None
    batches_per_epoch: Optional[int] = None

    def __post_init__(self) -> None:
        _check_count("step", self.step, 0)
        _check_count("epoch", self.epoch, 0)
        _check_count("data_cursor", self.data_cursor, 0)
        if not isinstance(self.config, ResumeConfig):
            raise ValueError("config must be a ResumeConfig")
        _check_optional_count("optimizer_step", self.optimizer_step, 0)
        _check_optional_count(
            "parameter_tensors", self.parameter_tensors, 1)
        _check_optional_count(
            "momentum_buffers", self.momentum_buffers, 0)
        _check_optional_count(
            "variance_buffers", self.variance_buffers, 0)
        _check_optional_norm("momentum_norm", self.momentum_norm)
        _check_optional_norm("variance_norm", self.variance_norm)
        _check_optional_count("scheduler_step", self.scheduler_step, 0)
        _check_optional_positive("current_lr", self.current_lr)
        _check_optional_hash("rng_state_hash", self.rng_state_hash)
        _check_optional_hash("weights_hash", self.weights_hash)
        _check_optional_hash("ema_hash", self.ema_hash)
        _check_optional_positive(
            "grad_scaler_scale", self.grad_scaler_scale)
        _check_optional_count(
            "batches_per_epoch", self.batches_per_epoch, 1)


@dataclass(frozen=True)
class ResumeThresholds:
    """Relative tolerances, meant to be set before the audit.

    Tolerances exist for float serialisation round trips, not
    for schedule changes: a learning rate that moved by more
    than ``lr_rel_tol`` relative is a different schedule, and a
    scaler scale is a power of two in most implementations, so
    any real reset is orders of magnitude past tolerance.
    """

    config_rel_tol: float = 1e-9
    lr_rel_tol: float = 1e-6
    scaler_rel_tol: float = 1e-9
    buffer_norm_rel_tol: float = 1e-6

    def __post_init__(self) -> None:
        for name in ("config_rel_tol", "lr_rel_tol",
                     "scaler_rel_tol", "buffer_norm_rel_tol"):
            value = getattr(self, name)
            _check_number(name, value)
            if not math.isfinite(value) or not 0.0 <= value < 0.1:
                raise ValueError(
                    f"{name} must be in [0, 0.1): a tolerance "
                    "that wide would clear real drift")


@dataclass
class ResumeCheck:
    """One invariant: pass, fail, unknown, or declared change."""

    name: str
    status: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status,
                "detail": self.detail}


@dataclass
class ResumeSummary:
    """The audit result: verdict, per-check status, drift fields."""

    run: str
    verdict: str
    checkpoint_step: int
    resumed_step: int
    checks: list = field(default_factory=list)
    drifted_fields: list = field(default_factory=list)
    declared_fields: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    @property
    def failed_checks(self) -> int:
        return sum(1 for c in self.checks if c.status == "fail")

    @property
    def unknown_checks(self) -> int:
        return sum(1 for c in self.checks if c.status == "unknown")

    def check(self, name: str) -> Optional[ResumeCheck]:
        for entry in self.checks:
            if entry.name == name:
                return entry
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run": self.run,
            "verdict": self.verdict,
            "checkpoint_step": self.checkpoint_step,
            "resumed_step": self.resumed_step,
            "failed_checks": self.failed_checks,
            "unknown_checks": self.unknown_checks,
            "drifted_fields": list(self.drifted_fields),
            "declared_fields": list(self.declared_fields),
            "checks": [c.to_dict() for c in self.checks],
            "reasons": list(self.reasons),
        }


def config_drift(before: ResumeConfig, after: ResumeConfig,
                 thresholds: Optional[ResumeThresholds] = None
                 ) -> dict[str, tuple]:
    """Fields whose recorded value changed between two configs.

    Returns ``{field: (before, after)}``. A field recorded on
    only one side is drift of a weaker kind, present in the
    result with None on the missing side, because a config that
    stopped recording total steps cannot prove the schedule
    length survived the resume.
    """
    limits = thresholds or ResumeThresholds()
    drift: dict[str, tuple] = {}
    for name in _CONFIG_FIELDS:
        old = getattr(before, name)
        new = getattr(after, name)
        if name == "optimizer":
            old, new = before.optimizer_name, after.optimizer_name
        if old is None and new is None:
            continue
        if old is None or new is None:
            drift[name] = (old, new)
        elif isinstance(old, float) or isinstance(new, float):
            if not _close(old, new, limits.config_rel_tol):
                drift[name] = (old, new)
        elif old != new:
            drift[name] = (old, new)
    return drift


def _worst(statuses: Iterable[str]) -> str:
    order = {"fail": 3, "declared": 2, "unknown": 1, "pass": 0}
    return max(statuses, key=lambda s: order[s], default="pass")


def _hash_check(name: str, label: str, before: Optional[str],
                after: Optional[str], mismatch: str) -> ResumeCheck:
    if before is None or after is None:
        missing = "checkpoint" if before is None else "resumed state"
        return ResumeCheck(
            name, "unknown",
            f"{label} hash not recorded on the {missing}, so "
            "restore of that state is unproven")
    if before != after:
        return ResumeCheck(name, "fail", mismatch)
    return ResumeCheck(
        name, "pass", f"{label} hash matches the checkpoint")


def _buffer_check(before: CheckpointState, after: CheckpointState,
                  limits: ResumeThresholds) -> ResumeCheck:
    statuses: list[str] = []
    notes: list[str] = []
    layout = _BUFFER_LAYOUT.get(before.config.optimizer_name)
    tensors = before.parameter_tensors
    for kind in ("momentum", "variance"):
        old_count = getattr(before, f"{kind}_buffers")
        new_count = getattr(after, f"{kind}_buffers")
        old_norm = getattr(before, f"{kind}_norm")
        new_norm = getattr(after, f"{kind}_norm")
        expected = None
        if layout is not None and tensors is not None:
            expected = tensors if kind in layout else 0
        if expected is not None and old_count is not None \
                and old_count != expected:
            statuses.append("fail")
            notes.append(
                f"checkpoint itself records {old_count} {kind} "
                f"buffers for {tensors} parameter tensors under "
                f"{before.config.optimizer_name}, expected "
                f"{expected}: the saved optimiser state was "
                "already incomplete")
        if expected == 0 and old_count is None \
                and new_count is None:
            notes.append(
                f"no {kind} buffers under "
                f"{before.config.optimizer_name}, nothing to "
                "restore")
        elif old_count is None or new_count is None:
            statuses.append("unknown")
            notes.append(
                f"{kind} buffer count unrecorded on the "
                + ("checkpoint" if old_count is None
                   else "resumed state"))
        elif new_count != old_count:
            statuses.append("fail")
            notes.append(
                f"{kind} buffers {old_count} at checkpoint, "
                f"{new_count} after resume"
                + (": state was dropped, so the update restarts "
                   "from empty buffers" if new_count < old_count
                   else ""))
        elif expected is not None and new_count != expected:
            statuses.append("fail")
            notes.append(
                f"{kind} buffers {new_count} against {expected} "
                "expected")
        else:
            notes.append(f"{kind} buffers {new_count} restored")
        if layout is not None and kind not in layout:
            continue
        if old_norm is None or new_norm is None:
            if old_count:
                statuses.append("unknown")
                notes.append(
                    f"{kind} buffer norm unrecorded, so present "
                    "but zeroed buffers cannot be ruled out")
        elif old_norm > 0 and new_norm == 0:
            statuses.append("fail")
            notes.append(
                f"{kind} buffers present but zeroed: norm "
                f"{old_norm:.4g} at checkpoint, 0 after resume")
        elif not _close(old_norm, new_norm,
                        limits.buffer_norm_rel_tol):
            statuses.append("fail")
            notes.append(
                f"{kind} buffer norm {old_norm:.4g} at "
                f"checkpoint, {new_norm:.4g} after resume")
    return ResumeCheck("optimizer_buffers", _worst(statuses),
                       "; ".join(notes))


def _scheduler_check(before: CheckpointState,
                     after: CheckpointState,
                     limits: ResumeThresholds) -> ResumeCheck:
    statuses: list[str] = []
    notes: list[str] = []
    if before.scheduler_step is None or after.scheduler_step is None:
        statuses.append("unknown")
        notes.append("scheduler step unrecorded on the "
                     + ("checkpoint" if before.scheduler_step is None
                        else "resumed state"))
    elif after.scheduler_step != before.scheduler_step:
        statuses.append("fail")
        notes.append(
            f"scheduler step {before.scheduler_step} at "
            f"checkpoint, {after.scheduler_step} after resume"
            + (": the schedule restarted, so warmup and decay "
               "replay from the beginning"
               if after.scheduler_step < before.scheduler_step
               else ": the schedule jumped ahead of the run"))
    else:
        notes.append(
            f"scheduler step {before.scheduler_step} restored")
    if before.current_lr is None or after.current_lr is None:
        statuses.append("unknown")
        notes.append("current learning rate unrecorded, so the "
                     "rate the next step would use is unproven")
    elif not _close(before.current_lr, after.current_lr,
                    limits.lr_rel_tol):
        statuses.append("fail")
        notes.append(
            f"current learning rate {before.current_lr:.6g} at "
            f"checkpoint, {after.current_lr:.6g} after resume: "
            "the next update runs at a rate the uninterrupted "
            "run would not have used")
    else:
        notes.append(
            f"current learning rate {before.current_lr:.6g} "
            "restored")
    return ResumeCheck("scheduler_position", _worst(statuses),
                       "; ".join(notes))


def _data_check(before: CheckpointState,
                after: CheckpointState) -> ResumeCheck:
    if (after.epoch, after.data_cursor) == \
            (before.epoch, before.data_cursor):
        return ResumeCheck(
            "data_position", "pass",
            f"epoch {before.epoch}, cursor {before.data_cursor} "
            "batches restored")
    detail = (
        f"epoch {before.epoch} cursor {before.data_cursor} at "
        f"checkpoint, epoch {after.epoch} cursor "
        f"{after.data_cursor} after resume")
    batches = before.batches_per_epoch or after.batches_per_epoch
    if batches:
        delta = ((after.epoch - before.epoch) * batches
                 + after.data_cursor - before.data_cursor)
        if delta < 0:
            detail += (
                f": {-delta} batch(es) will be replayed, so "
                "those examples train an extra time")
        elif delta > 0:
            detail += (
                f": {delta} batch(es) will be skipped, so "
                "those examples lose a pass")
    return ResumeCheck("data_position", "fail", detail)


def _consistency_check(before: CheckpointState,
                       after: CheckpointState) -> ResumeCheck:
    problems: list[str] = []
    unknowns: list[str] = []
    batches_consumed = (before.step
                        * before.config.accumulation_steps)
    if before.optimizer_step is not None \
            and before.optimizer_step > before.step:
        problems.append(
            f"checkpoint optimiser step {before.optimizer_step} "
            f"exceeds completed steps {before.step}")
    if before.scheduler_step is not None \
            and before.scheduler_step > batches_consumed \
            and before.scheduler_step > before.epoch:
        problems.append(
            f"checkpoint scheduler step {before.scheduler_step} "
            f"exceeds the {batches_consumed} batches consumed")
    if before.parameter_tensors is not None:
        for kind in ("momentum", "variance"):
            count = getattr(before, f"{kind}_buffers")
            if count is not None \
                    and count > before.parameter_tensors:
                problems.append(
                    f"checkpoint records {count} {kind} buffers "
                    f"for {before.parameter_tensors} parameter "
                    "tensors")
    if before.current_lr is not None and before.current_lr > \
            before.config.learning_rate * (1.0 + 1e-6):
        problems.append(
            f"checkpoint current learning rate "
            f"{before.current_lr:.6g} exceeds the configured "
            f"peak {before.config.learning_rate:.6g}")
    batches = before.batches_per_epoch
    if batches is None:
        unknowns.append(
            "batches per epoch unrecorded, so the data cursor "
            "cannot be cross-checked against the step count")
    else:
        if after.batches_per_epoch is not None \
                and after.batches_per_epoch != batches:
            problems.append(
                f"batches per epoch {batches} at checkpoint, "
                f"{after.batches_per_epoch} after resume: the "
                "dataset or batching changed under the cursor")
        if before.data_cursor >= batches:
            problems.append(
                f"checkpoint cursor {before.data_cursor} is "
                f"past the {batches} batches in an epoch: the "
                "epoch should have rolled over")
        implied = before.epoch * batches + before.data_cursor
        if implied != batches_consumed:
            problems.append(
                f"checkpoint data position implies {implied} "
                f"batches consumed, step count implies "
                f"{batches_consumed}: one of the two records "
                "is wrong, and restoring both reproduces the "
                "disagreement")
    if problems:
        return ResumeCheck("checkpoint_consistency", "fail",
                           "; ".join(problems))
    if unknowns:
        return ResumeCheck("checkpoint_consistency", "unknown",
                           "; ".join(unknowns))
    return ResumeCheck(
        "checkpoint_consistency", "pass",
        "step, epoch, cursor, scheduler, and buffer counts "
        "agree with each other at the checkpoint")


def audit_resume(run: str, checkpoint: CheckpointState,
                 resumed: CheckpointState,
                 thresholds: Optional[ResumeThresholds] = None,
                 declared_changes: Iterable[str] = ()
                 ) -> ResumeSummary:
    """Audit a resume against the checkpoint it claims to continue.

    ``resumed`` is the state captured immediately after restore,
    before any further optimiser step. ``declared_changes`` names
    config fields the caller changed on purpose; those are
    reported as declared rather than silent, and still break
    equivalence. Unknown field names are refused, because a
    mistyped declaration that silently declares nothing is the
    failure this audit exists to catch.
    """
    if not isinstance(run, str) or not run:
        raise ValueError("run must be a non-empty string")
    if not isinstance(checkpoint, CheckpointState) \
            or not isinstance(resumed, CheckpointState):
        raise ValueError(
            "checkpoint and resumed must be CheckpointState")
    limits = thresholds or ResumeThresholds()
    declared = tuple(declared_changes)
    for name in declared:
        if name not in _CONFIG_FIELDS:
            raise ValueError(
                f"declared change {name!r} is not a config "
                f"field; known fields: {', '.join(_CONFIG_FIELDS)}")

    checks: list[ResumeCheck] = []
    if resumed.step == checkpoint.step:
        checks.append(ResumeCheck(
            "step_position", "pass",
            f"resumed at step {checkpoint.step}, the checkpoint "
            "step"))
    else:
        checks.append(ResumeCheck(
            "step_position", "fail",
            f"checkpoint step {checkpoint.step}, resumed state "
            f"at step {resumed.step}: the snapshot was not taken "
            "at restore, or steps were replayed or skipped"))
    checks.append(_hash_check(
        "weights", "weights", checkpoint.weights_hash,
        resumed.weights_hash,
        "weights hash differs from the checkpoint: different "
        "weights were loaded than the ones saved"))
    if checkpoint.ema_hash is not None \
            or resumed.ema_hash is not None:
        checks.append(_hash_check(
            "ema_weights", "EMA weights", checkpoint.ema_hash,
            resumed.ema_hash,
            "EMA weights hash differs from the checkpoint: the "
            "averaged weights that usually ship were reset or "
            "replaced"))
    checks.append(_buffer_check(checkpoint, resumed, limits))
    if checkpoint.optimizer_step is None \
            or resumed.optimizer_step is None:
        checks.append(ResumeCheck(
            "optimizer_step", "unknown",
            "optimiser step count unrecorded on the "
            + ("checkpoint" if checkpoint.optimizer_step is None
               else "resumed state")
            + ", so bias correction continuity is unproven"))
    elif resumed.optimizer_step != checkpoint.optimizer_step:
        checks.append(ResumeCheck(
            "optimizer_step", "fail",
            f"optimiser step {checkpoint.optimizer_step} at "
            f"checkpoint, {resumed.optimizer_step} after resume"
            + (": bias correction restarts, inflating the "
               "first resumed updates"
               if resumed.optimizer_step < checkpoint.optimizer_step
               else "")))
    else:
        checks.append(ResumeCheck(
            "optimizer_step", "pass",
            f"optimiser step {checkpoint.optimizer_step} "
            "restored"))
    checks.append(_scheduler_check(checkpoint, resumed, limits))
    checks.append(_hash_check(
        "rng_state", "generator state", checkpoint.rng_state_hash,
        resumed.rng_state_hash,
        "generator state hash differs from the checkpoint: "
        "dropout masks and shuffle order will not continue the "
        "sequence the uninterrupted run would have drawn"))
    checks.append(_data_check(checkpoint, resumed))

    mixed = (checkpoint.config.mixed_precision
             or resumed.config.mixed_precision)
    if not mixed and checkpoint.grad_scaler_scale is None \
            and resumed.grad_scaler_scale is None:
        checks.append(ResumeCheck(
            "grad_scaler", "pass",
            "no mixed precision and no scaler scale recorded: "
            "nothing to restore"))
    elif checkpoint.grad_scaler_scale is None \
            or resumed.grad_scaler_scale is None:
        checks.append(ResumeCheck(
            "grad_scaler", "unknown",
            "gradient scaler scale unrecorded on the "
            + ("checkpoint"
               if checkpoint.grad_scaler_scale is None
               else "resumed state")
            + ", so a reset to the initial scale cannot be "
            "ruled out"))
    elif not _close(checkpoint.grad_scaler_scale,
                    resumed.grad_scaler_scale,
                    limits.scaler_rel_tol):
        checks.append(ResumeCheck(
            "grad_scaler", "fail",
            f"scaler scale {checkpoint.grad_scaler_scale:.6g} "
            f"at checkpoint, {resumed.grad_scaler_scale:.6g} "
            "after resume: the loss scale the run had adapted "
            "to was not restored"))
    else:
        checks.append(ResumeCheck(
            "grad_scaler", "pass",
            f"scaler scale {checkpoint.grad_scaler_scale:.6g} "
            "restored"))

    drift = config_drift(checkpoint.config, resumed.config, limits)
    drifted = sorted(drift)
    declared_hit = [name for name in drifted if name in declared]
    silent = [name for name in drifted if name not in declared]
    one_sided = [name for name in drifted
                 if drift[name][0] is None
                 or drift[name][1] is None]
    if silent and all(name in one_sided for name in silent):
        config_status = "unknown"
    elif silent:
        config_status = "fail"
    elif declared_hit:
        config_status = "declared"
    else:
        config_status = "pass"
    if drifted:
        rendered = ", ".join(
            f"{name} {drift[name][0]!r} to {drift[name][1]!r}"
            for name in drifted)
        if config_status == "fail":
            detail = (
                f"silent config drift between checkpoint and "
                f"resume: {rendered}. The resumed run trains "
                "under a different config than the one that "
                "produced the checkpoint")
        elif config_status == "declared":
            detail = (
                f"declared config change: {rendered}. Not "
                "silent, but the resumed run is no longer the "
                "uninterrupted run")
        else:
            detail = (
                f"config fields recorded on one side only: "
                f"{rendered}, so drift there is unproven either "
                "way")
    else:
        detail = ("config identical between checkpoint and "
                  "resume, learning rate, weight decay, and "
                  "warmup included")
    checks.append(ResumeCheck("config_drift", config_status, detail))
    checks.append(_consistency_check(checkpoint, resumed))

    reasons = [f"{c.name}: {c.detail}" for c in checks]
    if any(c.status == "fail" for c in checks):
        verdict = "not_equivalent"
        failed = [c.name for c in checks if c.status == "fail"]
        reasons.append(
            "verdict not_equivalent: failed checks "
            + ", ".join(failed)
            + ". The resumed run will not reproduce the "
            "uninterrupted run, and results after the resume "
            "should not be reported as one continuous run")
    elif any(c.status == "declared" for c in checks):
        verdict = "not_equivalent"
        reasons.append(
            "verdict not_equivalent: every restored state "
            "matches, but a declared config change means this "
            "is a new run branching from the checkpoint, not "
            "the uninterrupted run")
    elif any(c.status == "unknown" for c in checks):
        verdict = "unknown"
        unknown = [c.name for c in checks if c.status == "unknown"]
        reasons.append(
            "verdict unknown: unmeasured checks "
            + ", ".join(unknown)
            + ". Equivalence is a conjunction, so unlogged "
            "state cannot be cleared; record it at checkpoint "
            "and restore, then audit again")
    else:
        verdict = "equivalent"
        reasons.append(
            "verdict equivalent: weights, optimiser buffers and "
            "step count, scheduler position and current rate, "
            "generator state, data position, scaler scale, and "
            "config all match the checkpoint, and the "
            "checkpoint records agree with each other")
    return ResumeSummary(
        run=run, verdict=verdict,
        checkpoint_step=checkpoint.step,
        resumed_step=resumed.step,
        checks=checks, drifted_fields=drifted,
        declared_fields=declared_hit, reasons=reasons)


def resume_markdown(summary: ResumeSummary) -> str:
    """Render the audit for a pull request or report."""
    lines = [
        f"## Checkpoint resume audit: {summary.run}",
        "",
        f"Verdict: **{summary.verdict}**, checkpoint step "
        f"{summary.checkpoint_step}, resumed step "
        f"{summary.resumed_step}.",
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
