"""Knowledge distillation audit for post-training runs.

Distillation trains a student model on a teacher distribution
instead of, or alongside, hard labels. The declared recipe has four
moving parts, and each one fails quietly. The temperature softens
both distributions, and the soft loss is scaled by the square of
the temperature so the gradient magnitude does not shrink as the
targets flatten; drop the square and a temperature of two quietly
quarters the soft signal. The direction of the divergence decides
what the student is punished for: forward KL charges the student
wherever the teacher puts mass, reverse KL charges it wherever
the student puts mass the teacher does not, and the two are
different lessons with the same name in a config file. The blend
weight decides how much of the loss is the soft term and how much
is the hard label cross entropy; a blend recorded without the
hard term, or with the weight applied to the wrong side, trains
on a mixture nobody declared. And when only the teacher top-k
candidates are recorded, the tempered target is renormalised over
that support, so a top-k that carries little of the teacher mass
teaches a renormalised distribution that is not the teacher.

This module audits the claim from caller supplied recorded
positions. Nothing here runs a model or a trainer.

- Each ``DistillationPosition`` carries a position id, a sequence
  id, and the teacher and student log probabilities over the same
  candidate tokens in the same order, plus optionally the
  candidate token ids, the recorded loss, the recorded KL, and
  the hard label cross entropy for that position. Log
  probabilities are at temperature one, as recorded by the
  trainer; the audit tempers them itself.
- Recorded losses must match the declared recipe recomputed from
  the recorded log probabilities: temper both distributions over
  the recorded support at the declared ``temperature``, take the
  divergence in the declared ``direction`` (``forward`` is teacher
  against student, ``reverse`` is student against teacher), scale
  by the square of the temperature, weight by ``alpha``, and add
  the hard label term weighted by one minus ``alpha``. A recorded
  KL must equal the unscaled divergence. With ``alpha`` below one
  a position with no recorded hard label cross entropy cannot be
  recomputed, and that reads ``unknown``, not clean.
- A log probability above zero is impossible, candidate
  probabilities summing above one are impossible, a negative hard
  label cross entropy is impossible, and a candidate token id
  recorded twice in one position means the support itself is
  double counted. Each counts as a fault at any sample size. A
  position with a single candidate carries no distributional
  signal, since both tempered distributions are the same point
  mass; such positions are counted but are not informative.
- Top-one agreement between teacher and student, the mean teacher
  mass carried by the recorded support, the mean student mass on
  that support, the mean divergence, and the tempered entropies
  are always reported and gated only when the caller claims a
  bound, because they are recipe claims, not arithmetic ones. A
  low teacher support mass is the top-k truncation warning: the
  renormalised target can be far from the teacher even when every
  recorded number is internally consistent.
- Thin evidence reads ``unknown``: too few informative positions,
  no temperature declared to recompute against, hard label terms
  missing under a blended recipe, or recorded losses and KL
  values missing while required. A proven fault reads
  ``unsound`` at any sample size; the floors only gate a clean
  verdict.

Verdicts: ``sound`` when every invariant holds on enough
informative positions with the needed artifacts recorded;
``unsound`` when any invariant breaks; ``unknown`` on thin
evidence or a missing artifact.

Limits, stated plainly: the audit checks recorded positions, not
the trainer and not the teacher. It sees only the recorded
support, so teacher mass outside the top-k, student mass outside
the recorded candidates, and a teacher that is simply wrong all
pass here as long as the arithmetic is consistent and the claimed
support mass bound, if any, is met. The recomputation assumes the
teacher and student log probabilities name the same candidate
tokens in the same order, at the same position, under the same
prompt; a join that pairs the teacher row for one position with
the student row for another is invisible unless the recorded loss
was computed before the join. One step also says nothing about
whether the recipe converges or whether the student generalises.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

__all__ = [
    "DIRECTIONS",
    "DistillationPosition",
    "DistillationPositionSummary",
    "DistillationSummary",
    "DistillationThresholds",
    "audit_distillation",
    "distillation_kl",
    "distillation_loss",
    "distillation_markdown",
    "positions_needed_for_fault_tolerance",
    "tempered_logprob_distribution",
]

VERDICTS = ("sound", "unsound", "unknown")
DIRECTIONS = ("forward", "reverse")


def _check_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_optional_number(name: str, value: Any) -> Optional[float]:
    if value is None:
        return None
    return _check_number(name, value)


def _check_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


def _check_logps(name: str, value: Any) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(
            value, Sequence):
        raise ValueError(f"{name} must be a sequence of log probabilities")
    rows = tuple(_check_number(name, item) for item in value)
    if not rows:
        raise ValueError(f"{name} must hold at least one candidate")
    return rows


def _plural(count: int, singular: str, plural: str) -> str:
    return singular if count == 1 else plural


@dataclass(frozen=True)
class DistillationPosition:
    """One recorded position with teacher and student log probabilities.

    ``teacher_logps`` and ``student_logps`` are temperature one log
    probabilities over the same candidate tokens in the same
    order, typically the teacher top-k support. ``candidate_ids``
    names those tokens where recorded. ``recorded_loss`` and
    ``recorded_kl`` are what the trainer logged, or ``None`` where
    it logged neither. ``hard_label_ce`` is the hard label cross
    entropy for the position, needed to recompute any blended
    recipe with ``alpha`` below one.
    """

    position_id: str
    sequence_id: str
    teacher_logps: tuple[float, ...]
    student_logps: tuple[float, ...]
    candidate_ids: Optional[tuple[int, ...]] = None
    recorded_loss: Optional[float] = None
    recorded_kl: Optional[float] = None
    hard_label_ce: Optional[float] = None
    slice: str = "all"

    def __post_init__(self) -> None:
        for name in ("position_id", "sequence_id", "slice"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        object.__setattr__(
            self, "teacher_logps",
            _check_logps("teacher_logps", self.teacher_logps))
        object.__setattr__(
            self, "student_logps",
            _check_logps("student_logps", self.student_logps))
        if len(self.teacher_logps) != len(self.student_logps):
            raise ValueError(
                "teacher_logps and student_logps must name the same "
                "number of candidates")
        if self.candidate_ids is not None:
            if isinstance(self.candidate_ids, (str, bytes)) or not \
                    isinstance(self.candidate_ids, Sequence):
                raise ValueError(
                    "candidate_ids must be a sequence of token ids")
            ids = tuple(self.candidate_ids)
            for token_id in ids:
                if isinstance(token_id, bool) or not isinstance(
                        token_id, int) or token_id < 0:
                    raise ValueError(
                        "candidate_ids must hold non-negative ints, "
                        f"got {token_id!r}")
            if len(ids) != len(self.teacher_logps):
                raise ValueError(
                    "candidate_ids must name every candidate")
            object.__setattr__(self, "candidate_ids", ids)
        for name in ("recorded_loss", "recorded_kl", "hard_label_ce"):
            object.__setattr__(
                self, name,
                _check_optional_number(name, getattr(self, name)))

    @property
    def candidates(self) -> int:
        return len(self.teacher_logps)

    @property
    def teacher_mass(self) -> float:
        return sum(math.exp(value) for value in self.teacher_logps)

    @property
    def student_mass(self) -> float:
        return sum(math.exp(value) for value in self.student_logps)


@dataclass(frozen=True)
class DistillationThresholds:
    """Bounds for calling recorded distillation positions sound.

    The gated bounds are unset by default, so top-one agreement,
    support mass, and mean divergence are reported but not gated
    unless the caller claims them. ``min_informative_positions``
    is the evidence floor for a clean verdict; informative
    positions, those with at least two candidates and the
    artifacts the declared recipe needs, are the unit of evidence.
    ``loss_tolerance`` absorbs float32 recording of log
    probabilities, losses, and divergences.
    """

    min_top1_agreement: Optional[float] = None
    min_teacher_support_mass: Optional[float] = None
    max_mean_kl: Optional[float] = None
    min_informative_positions: int = 32
    loss_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        for name in ("min_top1_agreement", "min_teacher_support_mass"):
            value = getattr(self, name)
            if value is not None:
                number = _check_number(name, value)
                if not 0 <= number <= 1:
                    raise ValueError(
                        f"{name} must be in [0, 1], got {value!r}")
                object.__setattr__(self, name, number)
        if self.max_mean_kl is not None:
            number = _check_number("max_mean_kl", self.max_mean_kl)
            if number < 0:
                raise ValueError("max_mean_kl must be at least 0")
            object.__setattr__(self, "max_mean_kl", number)
        _check_positive_int(
            "min_informative_positions", self.min_informative_positions)
        tolerance = _check_number("loss_tolerance", self.loss_tolerance)
        if tolerance < 0:
            raise ValueError("loss_tolerance must be at least 0")
        object.__setattr__(self, "loss_tolerance", tolerance)


@dataclass(frozen=True)
class DistillationPositionSummary:
    """Accounting for one recorded distillation position."""

    position_id: str
    sequence_id: str
    slice: str
    candidates: int
    kl: Optional[float]
    loss: Optional[float]
    teacher_mass: float
    student_mass: float
    top1_agree: bool
    loss_mismatch: bool
    kl_mismatch: bool
    invalid_values: int
    duplicate_candidates: bool

    @property
    def faults(self) -> int:
        return (
            (1 if self.loss_mismatch else 0)
            + (1 if self.kl_mismatch else 0)
            + self.invalid_values
            + (1 if self.duplicate_candidates else 0))


@dataclass(frozen=True)
class DistillationSummary:
    name: str
    verdict: str
    direction: str
    temperature: Optional[float]
    alpha: float
    positions: int
    informative_positions: int
    single_candidate_positions: int
    missing_hard_label: int
    missing_recorded: int
    invalid_values: int
    duplicate_candidate_positions: int
    loss_mismatches: int
    max_loss_error: float
    kl_mismatches: int
    max_kl_error: float
    mean_kl: Optional[float]
    mean_loss: Optional[float]
    top1_agreement: Optional[float]
    mean_teacher_support_mass: Optional[float]
    mean_student_support_mass: Optional[float]
    mean_teacher_entropy: Optional[float]
    mean_student_entropy: Optional[float]
    positions_with_faults: int
    worst_positions: tuple[DistillationPositionSummary, ...]
    reasons: tuple[str, ...]


def _check_recipe(
        temperature: Optional[float], direction: str,
        alpha: float) -> tuple[Optional[float], float]:
    if direction not in DIRECTIONS:
        raise ValueError(
            f"direction must be one of {DIRECTIONS}, got {direction!r}")
    checked_temperature = _check_optional_number(
        "temperature", temperature)
    if checked_temperature is not None and checked_temperature <= 0:
        raise ValueError("temperature must be above 0")
    checked_alpha = _check_number("alpha", alpha)
    if not 0 <= checked_alpha <= 1:
        raise ValueError(
            f"alpha must be in [0, 1], got {alpha!r}")
    return checked_temperature, checked_alpha


def tempered_logprob_distribution(
        logps: Sequence[float], temperature: float) -> tuple[float, ...]:
    """Distribution over the recorded support at one temperature.

    Log probabilities at temperature one are logits up to a shared
    constant, so tempering divides them by the temperature and
    renormalises over the recorded support. Mass outside the
    support is not invented; the support mass fields in the
    summary state how much of the original distribution the
    support carried.
    """
    return tuple(
        math.exp(value)
        for value in _tempered_log_distribution(logps, temperature))


def _tempered_log_distribution(
        logps: Sequence[float], temperature: float) -> tuple[float, ...]:
    checked = _check_logps("logps", logps)
    temperature_value, _ = _check_recipe(temperature, "forward", 1.0)
    scaled = [value / temperature_value for value in checked]
    peak = max(scaled)
    log_total = peak + math.log(
        sum(math.exp(value - peak) for value in scaled))
    return tuple(value - log_total for value in scaled)


def _entropy(distribution: Sequence[float]) -> float:
    return -sum(
        value * math.log(value) for value in distribution if value > 0)


def distillation_kl(
        position: DistillationPosition,
        temperature: float,
        direction: str = "forward",
) -> float:
    """Divergence one recorded position produces under a recipe.

    ``forward`` is the teacher distribution against the student
    distribution, both tempered over the recorded support.
    ``reverse`` swaps the two. The value is unscaled: the square
    of the temperature and the blend weight belong to the loss,
    not to the divergence.
    """
    if not isinstance(position, DistillationPosition):
        raise ValueError("position must be a DistillationPosition")
    checked_temperature, _ = _check_recipe(temperature, direction, 1.0)
    teacher = _tempered_log_distribution(
        position.teacher_logps, checked_temperature)
    student = _tempered_log_distribution(
        position.student_logps, checked_temperature)
    first, second = (teacher, student) if direction == "forward" \
        else (student, teacher)
    return sum(
        math.exp(log_p) * (log_p - log_q)
        for log_p, log_q in zip(first, second))


def distillation_loss(
        position: DistillationPosition,
        temperature: float,
        direction: str = "forward",
        alpha: float = 1.0,
) -> float:
    """Loss one recorded position produces under a declared recipe.

    The soft term is ``alpha`` times the square of the temperature
    times the tempered divergence. The hard term is one minus
    ``alpha`` times the recorded hard label cross entropy, and a
    blended recipe with no hard label term recorded raises rather
    than guessing it.
    """
    if not isinstance(position, DistillationPosition):
        raise ValueError("position must be a DistillationPosition")
    checked_temperature, checked_alpha = _check_recipe(
        temperature, direction, alpha)
    soft = checked_alpha * checked_temperature ** 2 * distillation_kl(
        position, checked_temperature, direction)
    if checked_alpha == 1.0:
        return soft
    if position.hard_label_ce is None:
        raise ValueError(
            "a blended distillation loss needs the hard label "
            "cross entropy")
    return soft + (1.0 - checked_alpha) * position.hard_label_ce


def positions_needed_for_fault_tolerance(
        tolerance: float, confidence: float = 0.95) -> int:
    """Informative positions to inspect with zero faults to bound
    the fault rate.

    With no faults in ``n`` independent informative positions, the
    fault rate is below ``tolerance`` at the stated confidence
    when ``(1 - tolerance) ** n <= 1 - confidence``. Positions
    inside one sequence share a teacher row pipeline and a prompt,
    so treat the result as a floor across sequences, not a
    guarantee within one.
    """
    for name, value in (("tolerance", tolerance),
                        ("confidence", confidence)):
        number = _check_number(name, value)
        if not 0 < number < 1:
            raise ValueError(
                f"{name} must be in (0, 1), got {value!r}")
    return math.ceil(
        math.log(1.0 - confidence) / math.log(1.0 - tolerance))


def audit_distillation(
        name: str,
        positions: Sequence[DistillationPosition],
        temperature: Optional[float] = None,
        direction: str = "forward",
        alpha: float = 1.0,
        require_recorded: bool = True,
        thresholds: Optional[DistillationThresholds] = None,
) -> DistillationSummary:
    """Audit whether recorded positions carry the declared signal.

    ``temperature`` states the recipe the recorded losses are
    recomputed against; leaving it unset reads ``unknown`` on
    otherwise clean positions, because losses cannot be checked
    against a recipe nobody stated. ``require_recorded=False``
    scopes the verdict to position structure and the recomputed
    statistics alone for callers who record log probabilities but
    not losses.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    checked_temperature, checked_alpha = _check_recipe(
        temperature, direction, alpha)
    if isinstance(positions, (str, bytes)) or not positions:
        raise ValueError("positions must be a non-empty sequence")
    rows = list(positions)
    for row in rows:
        if not isinstance(row, DistillationPosition):
            raise ValueError(
                "positions must hold DistillationPosition rows")
    ids = [row.position_id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("position_id values must be unique")
    bounds = thresholds if thresholds is not None \
        else DistillationThresholds()
    if not isinstance(bounds, DistillationThresholds):
        raise ValueError(
            "thresholds must be a DistillationThresholds")
    tolerance = bounds.loss_tolerance

    per_position: list[DistillationPositionSummary] = []
    informative = 0
    single_candidate = 0
    missing_hard_label = 0
    missing_recorded = 0
    invalid_values = 0
    duplicate_positions = 0
    loss_mismatches = 0
    max_loss_error = 0.0
    kl_mismatches = 0
    max_kl_error = 0.0
    kls: list[float] = []
    losses: list[float] = []
    teacher_masses: list[float] = []
    student_masses: list[float] = []
    teacher_entropies: list[float] = []
    student_entropies: list[float] = []
    top1_agree = 0
    top1_known = 0

    for position in rows:
        position_invalid = sum(
            1 for value in position.teacher_logps
            + position.student_logps if value > tolerance)
        teacher_mass = position.teacher_mass
        student_mass = position.student_mass
        if teacher_mass > 1.0 + tolerance:
            position_invalid += 1
        if student_mass > 1.0 + tolerance:
            position_invalid += 1
        if position.hard_label_ce is not None and \
                position.hard_label_ce < -tolerance:
            position_invalid += 1
        if position.recorded_kl is not None and \
                position.recorded_kl < -tolerance:
            position_invalid += 1
        invalid_values += position_invalid
        duplicate = position.candidate_ids is not None and len(
            set(position.candidate_ids)) != len(position.candidate_ids)
        if duplicate:
            duplicate_positions += 1
        if position.candidates < 2:
            single_candidate += 1
        has_hard_label = position.hard_label_ce is not None
        if checked_alpha < 1.0 and not has_hard_label:
            missing_hard_label += 1
        artifacts_ready = checked_alpha == 1.0 or has_hard_label
        if artifacts_ready and position.candidates >= 2:
            informative += 1
        if position.recorded_loss is None and \
                position.recorded_kl is None:
            missing_recorded += 1
        teacher_top = max(
            range(position.candidates),
            key=lambda index: position.teacher_logps[index])
        student_top = max(
            range(position.candidates),
            key=lambda index: position.student_logps[index])
        agree = teacher_top == student_top
        if position.candidates >= 2:
            top1_known += 1
            if agree:
                top1_agree += 1
            teacher_masses.append(teacher_mass)
            student_masses.append(student_mass)

        kl = None
        loss = None
        loss_mismatch = False
        kl_mismatch = False
        if checked_temperature is not None:
            kl = distillation_kl(
                position, checked_temperature, direction)
            if position.candidates >= 2:
                kls.append(kl)
                teacher_entropies.append(_entropy(tempered_logprob_distribution(
                    position.teacher_logps, checked_temperature)))
                student_entropies.append(_entropy(tempered_logprob_distribution(
                    position.student_logps, checked_temperature)))
            if position.recorded_kl is not None:
                error = abs(position.recorded_kl - kl)
                max_kl_error = max(max_kl_error, error)
                if error > tolerance:
                    kl_mismatch = True
                    kl_mismatches += 1
            if artifacts_ready:
                loss = distillation_loss(
                    position, checked_temperature, direction,
                    checked_alpha)
                if position.candidates >= 2:
                    losses.append(loss)
                if position.recorded_loss is not None:
                    error = abs(position.recorded_loss - loss)
                    max_loss_error = max(max_loss_error, error)
                    if error > tolerance:
                        loss_mismatch = True
                        loss_mismatches += 1
        per_position.append(DistillationPositionSummary(
            position_id=position.position_id,
            sequence_id=position.sequence_id,
            slice=position.slice,
            candidates=position.candidates,
            kl=kl,
            loss=loss,
            teacher_mass=teacher_mass,
            student_mass=student_mass,
            top1_agree=agree,
            loss_mismatch=loss_mismatch,
            kl_mismatch=kl_mismatch,
            invalid_values=position_invalid,
            duplicate_candidates=duplicate))

    def mean(values: list[float]) -> Optional[float]:
        return sum(values) / len(values) if values else None

    mean_kl = mean(kls)
    top1_agreement = top1_agree / top1_known if top1_known else None
    mean_teacher_mass = mean(teacher_masses)

    faults = (
        loss_mismatches + kl_mismatches + invalid_values
        + duplicate_positions)
    gated_failures: list[str] = []
    if bounds.min_top1_agreement is not None and \
            top1_agreement is not None and \
            top1_agreement < bounds.min_top1_agreement:
        gated_failures.append(
            f"top-one agreement {top1_agreement:.4f} is below the "
            f"claimed bound {bounds.min_top1_agreement:.4f}, so the "
            f"student argmax disagrees with the teacher more often "
            f"than claimed")
    if bounds.min_teacher_support_mass is not None and \
            mean_teacher_mass is not None and \
            mean_teacher_mass < bounds.min_teacher_support_mass:
        gated_failures.append(
            f"mean teacher support mass {mean_teacher_mass:.4f} is "
            f"below the claimed bound "
            f"{bounds.min_teacher_support_mass:.4f}, so the "
            f"renormalised top-k target leaves that much of the "
            f"teacher distribution outside the recorded support")
    if bounds.max_mean_kl is not None and mean_kl is not None and \
            mean_kl > bounds.max_mean_kl:
        gated_failures.append(
            f"mean {direction} KL {mean_kl:.4f} exceeds the "
            f"claimed bound {bounds.max_mean_kl:.4f}")

    reasons: list[str] = []
    if loss_mismatches:
        reasons.append(
            f"{loss_mismatches} recorded "
            f"{_plural(loss_mismatches, 'loss', 'losses')} "
            f"disagreeing with the declared {direction} recipe at "
            f"temperature {checked_temperature} and alpha "
            f"{checked_alpha} recomputed from the recorded log "
            f"probabilities, largest error {max_loss_error:.4f}")
    if kl_mismatches:
        reasons.append(
            f"{kl_mismatches} recorded KL "
            f"{_plural(kl_mismatches, 'value', 'values')} "
            f"disagreeing with the tempered {direction} divergence "
            f"recomputed from the recorded log probabilities, "
            f"largest error {max_kl_error:.4f}")
    if invalid_values:
        reasons.append(
            f"{invalid_values} recorded "
            f"{_plural(invalid_values, 'value', 'values')} that no "
            f"log probability, support mass, hard label cross "
            f"entropy, or divergence can take")
    if duplicate_positions:
        reasons.append(
            f"{duplicate_positions} "
            f"{_plural(duplicate_positions, 'position', 'positions')} "
            f"recording the same candidate token twice in one "
            f"support, which double counts that candidate")
    reasons.extend(gated_failures)

    unknown_reasons: list[str] = []
    if checked_temperature is None:
        unknown_reasons.append(
            "no temperature declared, so recorded losses cannot be "
            "recomputed against a stated recipe")
    if missing_hard_label:
        unknown_reasons.append(
            f"{missing_hard_label} positions carry no hard label "
            f"cross entropy, so the blended loss at alpha "
            f"{checked_alpha} cannot be recomputed for them")
    if require_recorded and missing_recorded:
        unknown_reasons.append(
            f"{missing_recorded} positions carry neither a "
            f"recorded loss nor a recorded KL, so the applied "
            f"signal cannot be checked")
    if informative < bounds.min_informative_positions:
        unknown_reasons.append(
            f"only {informative} informative "
            f"{_plural(informative, 'position', 'positions')} with "
            f"at least two candidates and the artifacts the "
            f"declared recipe needs, below the floor of "
            f"{bounds.min_informative_positions} for a clean verdict")

    if faults or gated_failures:
        verdict = "unsound"
    elif unknown_reasons:
        verdict = "unknown"
        reasons.extend(unknown_reasons)
    else:
        verdict = "sound"
        suffix = " (recorded losses not required)" \
            if not require_recorded else ""
        agreement_text = (
            f"{top1_agreement:.4f}"
            if top1_agreement is not None else "not recorded")
        reasons.append(
            f"recorded losses match the declared {direction} "
            f"recipe at temperature {checked_temperature} and "
            f"alpha {checked_alpha} across {informative} "
            f"informative positions, top-one agreement "
            f"{agreement_text}{suffix}")

    worst = tuple(sorted(
        (row for row in per_position if row.faults),
        key=lambda row: (-row.faults, row.position_id))[:5])
    return DistillationSummary(
        name=name,
        verdict=verdict,
        direction=direction,
        temperature=checked_temperature,
        alpha=checked_alpha,
        positions=len(rows),
        informative_positions=informative,
        single_candidate_positions=single_candidate,
        missing_hard_label=missing_hard_label,
        missing_recorded=missing_recorded,
        invalid_values=invalid_values,
        duplicate_candidate_positions=duplicate_positions,
        loss_mismatches=loss_mismatches,
        max_loss_error=max_loss_error,
        kl_mismatches=kl_mismatches,
        max_kl_error=max_kl_error,
        mean_kl=mean_kl,
        mean_loss=mean(losses),
        top1_agreement=top1_agreement,
        mean_teacher_support_mass=mean_teacher_mass,
        mean_student_support_mass=mean(student_masses),
        mean_teacher_entropy=mean(teacher_entropies),
        mean_student_entropy=mean(student_entropies),
        positions_with_faults=sum(
            1 for row in per_position if row.faults),
        worst_positions=worst,
        reasons=tuple(reasons))


def distillation_markdown(summary: DistillationSummary) -> str:
    """Render a distillation audit summary as a markdown table."""
    def number(value: Optional[float]) -> str:
        return f"{value:.4f}" if value is not None else "not recorded"

    lines = [
        f"## Distillation audit: {summary.name}",
        "",
        f"Verdict: **{summary.verdict}**",
        "",
        "| measure | value |",
        "| --- | --- |",
        f"| direction | {summary.direction} |",
        f"| temperature | {number(summary.temperature)} |",
        f"| alpha | {summary.alpha:.4f} |",
        f"| positions | {summary.positions} |",
        f"| informative positions | {summary.informative_positions} |",
        f"| single candidate positions | "
        f"{summary.single_candidate_positions} |",
        f"| loss mismatches | {summary.loss_mismatches} |",
        f"| largest loss error | {summary.max_loss_error:.4f} |",
        f"| KL mismatches | {summary.kl_mismatches} |",
        f"| largest KL error | {summary.max_kl_error:.4f} |",
        f"| mean KL | {number(summary.mean_kl)} |",
        f"| mean loss | {number(summary.mean_loss)} |",
        f"| top-one agreement | {number(summary.top1_agreement)} |",
        f"| mean teacher support mass | "
        f"{number(summary.mean_teacher_support_mass)} |",
        f"| mean student support mass | "
        f"{number(summary.mean_student_support_mass)} |",
        f"| mean teacher entropy | "
        f"{number(summary.mean_teacher_entropy)} |",
        f"| mean student entropy | "
        f"{number(summary.mean_student_entropy)} |",
        "",
    ]
    for reason in summary.reasons:
        lines.append(f"- {reason}")
    return "\n".join(lines) + "\n"
