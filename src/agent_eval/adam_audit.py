"""Adam and AdamW optimiser step audit.

An Adam claim usually rests on a config line: AdamW, betas 0.9 and
0.95, weight decay 0.1. The arithmetic behind that line fails
quietly in ways a loss curve does not announce. Weight decay folded
into the gradient is Adam with an L2 penalty, not AdamW, and the
decay a parameter actually feels then depends on its gradient
history instead of its own value. Bias correction dropped, or
restarted from step one after a resume that restored the moments,
scales the early updates by the wrong factor exactly when the
moments are least settled. Epsilon inside the square root and
epsilon outside it are different optimisers once the second moment
is small, which is where sparse and late training gradients live.
Decay applied to biases and norm gains, the tensors most recipes
exclude, shrinks them toward zero a little every step. And a step
count that resets while the moments survive makes every later bias
correction wrong while the log still reads AdamW.

This module audits the claim from caller supplied probe records.
Nothing here runs a trainer or touches a device; gradients,
recorded parameters, and recorded moments are taken as given.

- Each ``AdamParameter`` in the manifest carries a name, its
  element count, initial probe values, whether weight decay
  applies to it, and optionally the initial first and second
  moments, for a run resumed with optimiser state restored. Each
  ``AdamStep`` carries the step number, the parameter name, the
  gradient probe values at that step, the recorded parameter
  values after the step, and optionally the recorded moments and
  the learning rate the step actually used, for schedules that
  move the rate between steps.
- The step is recomputed parameter by parameter in step order.
  The moments follow ``m = beta1 * m + (1 - beta1) * g`` and
  ``v = beta2 * v + (1 - beta2) * g * g``, bias correction divides
  by ``1 - beta1 ** t`` and ``1 - beta2 ** t`` at optimiser step
  ``t``, and the update divides the corrected first moment by the
  square root of the corrected second moment with epsilon placed
  as declared: ``outside_sqrt`` adds epsilon after the root,
  ``inside_sqrt`` adds it to the second moment before the root.
  The exponent ``t`` is ``initial_step`` plus the recorded step
  number, so a resumed run declares the steps already taken
  instead of restarting the correction.
- Weight decay is where the variants split. Under ``adamw`` the
  decay is decoupled: a decay parameter first shrinks by
  ``learning_rate * weight_decay * value`` and the moments see the
  recorded gradient unchanged. Under ``adam`` the decay is coupled
  through the gradient: the moments see ``gradient +
  weight_decay * value`` and there is no separate shrink. A
  parameter declared outside the decay set must feel neither, so
  decay leaking onto a bias or a norm gain is a fault priced by
  the mismatched steps it touches. With weight decay declared at
  zero the two variants coincide and the variant stops mattering;
  with no decay parameters in the manifest the decay value itself
  stops mattering. Undeclared recipe fields read ``unknown`` only
  where they could change the recomputation.
- Recorded parameters and recorded moments that disagree with the
  recomputation beyond tolerance are faults, priced by mismatched
  steps, mismatched probe elements, and the largest absolute
  error. A recorded second moment below zero is a fault at any
  recipe, because no average of squares produces it. Steps for a
  parameter must be consecutive: a gap is a skipped or unlogged
  update, a repeated step is a double update, and a manifest
  parameter with no steps is a fault, because it trained, or
  decayed, outside the record. A claimed step count must match
  the distinct steps recorded.
- The normalised update carries its own bound. From zero moments,
  the ratio of corrected first moment to root corrected second
  moment cannot exceed ``max_normalized_update(beta1, beta2, t)``
  for any gradient history, by Cauchy-Schwarz on the two moment
  averages, and epsilon only shrinks it. A recorded step whose
  update, net of the decoupled decay shrink, passes that bound
  was not produced by the declared betas from zero moments at the
  recorded learning rate, whatever the gradients were. The bound
  is checked only where it holds: zero initial moments, no steps
  before the record, and a consecutive record from step one.
- Update sizes are priced as recorded: mean and largest absolute
  parameter change per probe element, gated when a bound on the
  mean is claimed. ``decay_shrinkage`` exposes the factor a decay
  parameter keeps after a run of steps at a fixed rate with no
  gradient at all, so a claim about how much decay alone moved a
  weight can be checked directly.
- Thin evidence reads ``unknown``: fewer manifest parameters than
  the floor, fewer steps per parameter than the floor, a recipe
  field left undeclared where it matters, or a step with neither a
  recorded learning rate nor a declared one. A proven fault reads
  ``unsound`` at any sample size; the floors only gate a clean
  verdict.

Verdicts: ``sound`` when every invariant holds on enough
parameters and steps with the recipe declared; ``unsound`` when
any invariant breaks or a claim is contradicted; ``unknown`` on
thin evidence or a missing record.

Limits, stated plainly: the audit checks recorded probe values,
not the training run. Gradients recorded from the wrong parameter,
a learning rate schedule misreported in every record, or a fault
touching probe elements the caller did not record all pass as
long as the recorded arithmetic is consistent. Only the two named
variants and the two named epsilon placements are recomputed:
AMSGrad, Adafactor, fused and foreach kernels that reorder the
arithmetic, and weight decay that is not scaled by the learning
rate must be declared as what they are rather than borrowed under
an Adam or AdamW claim, and this audit will call such a record
unsound instead of guessing the variant. Epsilon placement is
only observable once the corrected second moment is comparable to
epsilon, so a record with large gradients cannot prove which
placement ran. Tolerance must sit above the rounding of the
recorded values and below the smallest fault worth catching: a
parameter kept in float32, or a learning rate near 1e-5 where a
whole update is near 1e-5, needs the tolerance chosen with that
scale in mind, because an absolute tolerance wider than one
update cannot see a wrong update at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

__all__ = [
    "ADAM_VARIANTS",
    "EPSILON_PLACEMENTS",
    "AdamParameter",
    "AdamStep",
    "AdamSummary",
    "AdamTensorSummary",
    "AdamThresholds",
    "audit_adam",
    "adam_markdown",
    "bias_correction",
    "decay_shrinkage",
    "expected_adam_step",
    "max_normalized_update",
    "steps_needed_for_floor",
]

VERDICTS = ("sound", "unsound", "unknown")
ADAM_VARIANTS = ("adam", "adamw")
EPSILON_PLACEMENTS = ("outside_sqrt", "inside_sqrt")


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


def _check_beta(name: str, value: Any) -> float:
    beta = _check_number(name, value)
    if beta < 0.0 or beta >= 1.0:
        raise ValueError(
            f"{name} must be in [0, 1), got {value!r}; a beta of 1 "
            "never moves the moment and has no bias correction")
    return beta


@dataclass(frozen=True)
class AdamParameter:
    """One parameter in the optimiser manifest.

    ``numel`` is the element count the probe values are drawn
    from; probe tuples may hold fewer elements than ``numel`` when
    the caller records a slice, but every record for the parameter
    must hold the same number of probe elements. ``decay`` says
    whether weight decay applies to this parameter; biases and
    norm gains are usually declared outside the decay set.
    ``initial_exp_avg`` and ``initial_exp_avg_sq`` carry the
    moments a resumed run restored, and default to zero moments
    when left unset.
    """

    name: str
    numel: int
    initial_values: tuple
    decay: bool = True
    initial_exp_avg: Optional[tuple] = None
    initial_exp_avg_sq: Optional[tuple] = None

    def __post_init__(self) -> None:
        _check_name("name", self.name)
        _check_int("numel", self.numel, 1)
        if not isinstance(self.decay, bool):
            raise ValueError(
                f"decay must be a bool, got {self.decay!r}")
        initial = _check_values("initial_values",
                                self.initial_values)
        if len(initial) > self.numel:
            raise ValueError(
                f"initial_values for {self.name} has "
                f"{len(initial)} elements, numel is {self.numel}")
        object.__setattr__(self, "initial_values", initial)
        for field_name in ("initial_exp_avg",
                           "initial_exp_avg_sq"):
            values = _check_values(field_name,
                                   getattr(self, field_name),
                                   required=False)
            if values is not None and len(values) != len(initial):
                raise ValueError(
                    f"{field_name} for {self.name} must hold the "
                    f"same probe count as initial_values, got "
                    f"{len(values)} and {len(initial)}")
            object.__setattr__(self, field_name, values)


@dataclass(frozen=True)
class AdamStep:
    """One recorded optimiser step for one parameter.

    ``step`` is the step number within the record, ``gradient``
    the probe values of the gradient at that step, and
    ``recorded_values`` the probe values of the parameter after
    the step. ``recorded_exp_avg`` and ``recorded_exp_avg_sq``
    carry the moments after the step where the trainer logged
    them, and ``recorded_learning_rate`` the rate the step
    actually used, for schedules that move the rate.
    """

    step: int
    tensor: str
    gradient: tuple
    recorded_values: tuple
    recorded_exp_avg: Optional[tuple] = None
    recorded_exp_avg_sq: Optional[tuple] = None
    recorded_learning_rate: Optional[float] = None

    def __post_init__(self) -> None:
        _check_int("step", self.step, 1)
        _check_name("tensor", self.tensor)
        gradient = _check_values("gradient", self.gradient)
        recorded = _check_values("recorded_values",
                                 self.recorded_values)
        if len(gradient) != len(recorded):
            raise ValueError(
                "gradient and recorded_values must hold the same "
                f"probe count, got {len(gradient)} and "
                f"{len(recorded)}")
        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "recorded_values", recorded)
        for field_name in ("recorded_exp_avg",
                           "recorded_exp_avg_sq"):
            values = _check_values(field_name,
                                   getattr(self, field_name),
                                   required=False)
            if values is not None and len(values) != len(gradient):
                raise ValueError(
                    f"{field_name} must hold the same probe count "
                    f"as gradient, got {len(values)} and "
                    f"{len(gradient)}")
            object.__setattr__(self, field_name, values)
        if self.recorded_learning_rate is not None:
            rate = _check_number("recorded_learning_rate",
                                 self.recorded_learning_rate)
            if rate <= 0.0:
                raise ValueError(
                    "recorded_learning_rate must be positive, got "
                    f"{self.recorded_learning_rate!r}")
            object.__setattr__(self, "recorded_learning_rate", rate)


@dataclass(frozen=True)
class AdamThresholds:
    """Floors and tolerances for a clean verdict.

    ``min_tensors`` and ``min_steps_per_tensor`` are the manifest
    size and step count below which clean arithmetic proves too
    little to call sound. ``value_tolerance`` is the largest
    absolute probe error still counted as the same value, for
    parameters and moments alike, and ``learning_rate_tolerance``
    the same for a recorded learning rate against a declared one.
    """

    min_tensors: int = 4
    min_steps_per_tensor: int = 8
    value_tolerance: float = 1e-6
    learning_rate_tolerance: float = 1e-12

    def __post_init__(self) -> None:
        _check_int("min_tensors", self.min_tensors, 1)
        _check_int("min_steps_per_tensor",
                   self.min_steps_per_tensor, 1)
        for name in ("value_tolerance",
                     "learning_rate_tolerance"):
            value = _check_number(name, getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be at least 0")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class AdamTensorSummary:
    """Per parameter step outcome."""

    tensor: str
    numel: int
    decay: bool
    steps: int
    first_step: Optional[int]
    last_step: Optional[int]
    mismatched_steps: int
    max_param_error: Optional[float]
    mean_abs_update: Optional[float]


@dataclass
class AdamSummary:
    """The audit result: verdict, recomputed totals, and reasons."""

    run: str
    verdict: str
    tensor_count: int
    decay_tensor_count: int
    step_records: int
    distinct_steps: int
    variant: Optional[str]
    beta1: Optional[float]
    beta2: Optional[float]
    epsilon: Optional[float]
    epsilon_placement: Optional[str]
    weight_decay: Optional[float]
    learning_rate: Optional[float]
    mismatched_steps: int
    mismatched_elements: int
    max_param_error: Optional[float]
    mismatched_moment_steps: int
    max_moment_error: Optional[float]
    mean_abs_update: Optional[float]
    max_abs_update: Optional[float]
    max_normalized_update_observed: Optional[float]
    tensor_summaries: tuple = ()
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "run": self.run,
            "verdict": self.verdict,
            "tensor_count": self.tensor_count,
            "decay_tensor_count": self.decay_tensor_count,
            "step_records": self.step_records,
            "distinct_steps": self.distinct_steps,
            "variant": self.variant,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
            "epsilon_placement": self.epsilon_placement,
            "weight_decay": self.weight_decay,
            "learning_rate": self.learning_rate,
            "mismatched_steps": self.mismatched_steps,
            "mismatched_elements": self.mismatched_elements,
            "max_param_error": self.max_param_error,
            "mismatched_moment_steps": self.mismatched_moment_steps,
            "max_moment_error": self.max_moment_error,
            "mean_abs_update": self.mean_abs_update,
            "max_abs_update": self.max_abs_update,
            "max_normalized_update_observed":
                self.max_normalized_update_observed,
            "reasons": list(self.reasons),
        }


def bias_correction(beta: float, step: int) -> float:
    """Bias correction divisor ``1 - beta ** step`` at a step.

    ``step`` is the optimiser step count the correction is taken
    at, counting every step since the moments were zero, so a
    resumed run passes its restored step count, not the count
    since the resume.
    """
    checked = _check_beta("beta", beta)
    _check_int("step", step, 1)
    return 1.0 - checked ** step


def max_normalized_update(beta1: float, beta2: float,
                          step: int) -> float:
    """Largest normalised update the declared betas can produce.

    From zero moments at optimiser step ``step``, the ratio of
    bias corrected first moment to root bias corrected second
    moment is at most this value for any gradient history, by
    Cauchy-Schwarz across the two moment averages. Epsilon in
    either placement only shrinks the ratio, so a recorded update
    past the bound, net of decoupled decay, did not come from
    these betas at the recorded learning rate. The bound is exact
    at step one, where every gradient gives a ratio of one, and
    loosens as the moment windows separate.
    """
    first = _check_beta("beta1", beta1)
    second = _check_beta("beta2", beta2)
    _check_int("step", step, 1)
    if second == 0.0:
        raise ValueError(
            "beta2 of 0 keeps no second moment history, so the "
            "normalised update has no finite bound")
    ratio = (first * first) / second
    series = sum(ratio ** k for k in range(step))
    return ((1.0 - first) / math.sqrt(1.0 - second)
            * math.sqrt(series)
            * math.sqrt(bias_correction(second, step))
            / bias_correction(first, step))


def decay_shrinkage(learning_rate: float, weight_decay: float,
                    steps: int) -> float:
    """Factor a decay parameter keeps from decoupled decay alone.

    Each AdamW step multiplies a decay parameter by ``1 -
    learning_rate * weight_decay`` before the gradient update, so
    after ``steps`` steps at a fixed rate the decay alone leaves
    this fraction of the starting value, whatever the gradients
    did in between.
    """
    rate = _check_number("learning_rate", learning_rate)
    if rate <= 0.0:
        raise ValueError(
            f"learning_rate must be positive, got {learning_rate!r}")
    decay = _check_number("weight_decay", weight_decay)
    if decay < 0.0:
        raise ValueError(
            f"weight_decay must be at least 0, got {weight_decay!r}")
    _check_int("steps", steps, 0)
    return (1.0 - rate * decay) ** steps


def expected_adam_step(values: Sequence[float],
                       exp_avg: Sequence[float],
                       exp_avg_sq: Sequence[float],
                       gradient: Sequence[float],
                       step: int,
                       variant: str,
                       beta1: float,
                       beta2: float,
                       epsilon: float,
                       epsilon_placement: str,
                       weight_decay: float,
                       learning_rate: float,
                       decay: bool = True) -> tuple:
    """One recomputed step: ``(values, exp_avg, exp_avg_sq)``.

    ``step`` is the optimiser step count for bias correction,
    counting from the zero moments. Under ``adamw`` a decay
    parameter shrinks by ``learning_rate * weight_decay * value``
    and the moments see the gradient as recorded; under ``adam``
    the moments see ``gradient + weight_decay * value`` instead.
    A parameter outside the decay set feels neither.
    """
    if variant not in ADAM_VARIANTS:
        raise ValueError(
            f"variant must be one of {ADAM_VARIANTS}, "
            f"got {variant!r}")
    if epsilon_placement not in EPSILON_PLACEMENTS:
        raise ValueError(
            "epsilon_placement must be one of "
            f"{EPSILON_PLACEMENTS}, got {epsilon_placement!r}")
    first = _check_beta("beta1", beta1)
    second = _check_beta("beta2", beta2)
    eps = _check_number("epsilon", epsilon)
    if eps < 0.0:
        raise ValueError(f"epsilon must be at least 0, got {epsilon!r}")
    decay_value = _check_number("weight_decay", weight_decay)
    if decay_value < 0.0:
        raise ValueError(
            f"weight_decay must be at least 0, got {weight_decay!r}")
    rate = _check_number("learning_rate", learning_rate)
    if rate <= 0.0:
        raise ValueError(
            f"learning_rate must be positive, got {learning_rate!r}")
    _check_int("step", step, 1)
    if not isinstance(decay, bool):
        raise ValueError(f"decay must be a bool, got {decay!r}")
    params = _check_values("values", values)
    moment = _check_values("exp_avg", exp_avg)
    moment_sq = _check_values("exp_avg_sq", exp_avg_sq)
    grads = _check_values("gradient", gradient)
    if not (len(params) == len(moment) == len(moment_sq)
            == len(grads)):
        raise ValueError(
            "values, exp_avg, exp_avg_sq, and gradient must hold "
            "the same probe count")
    applied_decay = decay_value if decay else 0.0
    new_moment = []
    new_moment_sq = []
    new_values = []
    correction1 = bias_correction(first, step)
    correction2 = bias_correction(second, step)
    for value, old_m, old_v, grad in zip(
            params, moment, moment_sq, grads):
        effective = grad
        if variant == "adam":
            effective = grad + applied_decay * value
        m = first * old_m + (1.0 - first) * effective
        v = second * old_v + (1.0 - second) * effective * effective
        m_hat = m / correction1
        v_hat = v / correction2
        if epsilon_placement == "outside_sqrt":
            denominator = math.sqrt(v_hat) + eps
        else:
            denominator = math.sqrt(v_hat + eps)
        updated = value
        if variant == "adamw":
            updated -= rate * applied_decay * value
        updated -= rate * m_hat / denominator
        new_values.append(updated)
        new_moment.append(m)
        new_moment_sq.append(v)
    return tuple(new_values), tuple(new_moment), tuple(new_moment_sq)


def steps_needed_for_floor(
        thresholds: Optional[AdamThresholds] = None) -> int:
    """Steps per parameter a clean verdict needs under the floors."""
    limits = thresholds or AdamThresholds()
    return limits.min_steps_per_tensor


def audit_adam(
        run: str,
        parameters: Sequence[AdamParameter],
        steps: Sequence[AdamStep],
        variant: Optional[str] = None,
        beta1: Optional[float] = None,
        beta2: Optional[float] = None,
        epsilon: Optional[float] = None,
        epsilon_placement: Optional[str] = None,
        weight_decay: Optional[float] = None,
        learning_rate: Optional[float] = None,
        initial_step: int = 0,
        claimed_step_count: Optional[int] = None,
        max_mean_abs_update: Optional[float] = None,
        thresholds: Optional[AdamThresholds] = None,
) -> AdamSummary:
    """Audit recorded Adam or AdamW steps against the declared recipe.

    The recipe fields declare the optimiser; leaving one undeclared
    reads ``unknown`` on a clean record where that field could
    change the recomputation. ``learning_rate`` declares a fixed
    rate: a step may instead carry its own recorded rate, which
    must then match the declared one, and a record with a rate on
    every step needs no declared rate. ``initial_step`` counts the
    optimiser steps already taken before the record, for bias
    correction after a resume. Claims are gated only when made:
    ``claimed_step_count`` the number of distinct steps recorded,
    and ``max_mean_abs_update`` a bound on the mean absolute
    parameter change per probe element.
    """
    _check_name("run", run)
    manifest = list(parameters)
    if not manifest:
        raise ValueError("parameters must not be empty")
    for parameter in manifest:
        if not isinstance(parameter, AdamParameter):
            raise ValueError(
                "parameters must be AdamParameter entries")
    rows = list(steps)
    for row in rows:
        if not isinstance(row, AdamStep):
            raise ValueError("steps must be AdamStep entries")
    if variant is not None and variant not in ADAM_VARIANTS:
        raise ValueError(
            f"variant must be one of {ADAM_VARIANTS}, "
            f"got {variant!r}")
    if epsilon_placement is not None \
            and epsilon_placement not in EPSILON_PLACEMENTS:
        raise ValueError(
            "epsilon_placement must be one of "
            f"{EPSILON_PLACEMENTS}, got {epsilon_placement!r}")
    declared_beta1 = None if beta1 is None \
        else _check_beta("beta1", beta1)
    declared_beta2 = None if beta2 is None \
        else _check_beta("beta2", beta2)
    declared_epsilon = None
    if epsilon is not None:
        declared_epsilon = _check_number("epsilon", epsilon)
        if declared_epsilon < 0.0:
            raise ValueError(
                f"epsilon must be at least 0, got {epsilon!r}")
    declared_decay = None
    if weight_decay is not None:
        declared_decay = _check_number("weight_decay", weight_decay)
        if declared_decay < 0.0:
            raise ValueError(
                "weight_decay must be at least 0, "
                f"got {weight_decay!r}")
    declared_rate = None
    if learning_rate is not None:
        declared_rate = _check_number("learning_rate", learning_rate)
        if declared_rate <= 0.0:
            raise ValueError(
                "learning_rate must be positive, "
                f"got {learning_rate!r}")
    _check_int("initial_step", initial_step, 0)
    if claimed_step_count is not None:
        _check_int("claimed_step_count", claimed_step_count, 0)
    if max_mean_abs_update is not None:
        bound = _check_number("max_mean_abs_update",
                              max_mean_abs_update)
        if bound < 0:
            raise ValueError(
                "max_mean_abs_update must be at least 0")
    limits = thresholds or AdamThresholds()
    tolerance = limits.value_tolerance

    faults: list = []
    unknowns: list = []

    by_name: dict = {}
    for parameter in manifest:
        if parameter.name in by_name:
            faults.append(
                f"manifest lists parameter {parameter.name} twice")
        by_name[parameter.name] = parameter
    decay_tensor_count = sum(
        1 for parameter in by_name.values() if parameter.decay)

    # Recipe fields only block a clean verdict where they could
    # change the recomputation.
    if declared_beta1 is None:
        unknowns.append(
            "beta1 undeclared, so the first moment cannot be "
            "recomputed")
    if declared_beta2 is None:
        unknowns.append(
            "beta2 undeclared, so the second moment cannot be "
            "recomputed")
    if declared_epsilon is None:
        unknowns.append(
            "epsilon undeclared, so the update denominator "
            "cannot be recomputed")
    elif declared_epsilon > 0.0 and epsilon_placement is None:
        unknowns.append(
            "epsilon placement undeclared, so the update "
            "denominator cannot be recomputed")
    if declared_decay is None and decay_tensor_count:
        unknowns.append(
            "weight decay undeclared with decay parameters in "
            "the manifest, so the decay each step applied cannot "
            "be recomputed")
    if variant is None and declared_decay not in (None, 0.0) \
            and decay_tensor_count:
        unknowns.append(
            "variant undeclared with nonzero weight decay, so "
            "coupled and decoupled decay cannot be told apart")

    per_tensor: dict = {name: [] for name in by_name}
    seen_steps: set = set()
    for row in rows:
        if row.tensor not in by_name:
            faults.append(
                f"step {row.step} names parameter {row.tensor} "
                "outside the manifest")
            continue
        key = (row.tensor, row.step)
        if key in seen_steps:
            faults.append(
                f"{row.tensor} has two steps recorded at step "
                f"{row.step}, so the parameter moved twice on "
                "one optimiser step or the step was logged twice")
        seen_steps.add(key)
        per_tensor[row.tensor].append(row)

    distinct_steps = len({row.step for row in rows
                          if row.tensor in by_name})
    if claimed_step_count is not None \
            and claimed_step_count != distinct_steps:
        faults.append(
            f"claimed {claimed_step_count} optimiser steps, "
            f"records hold {distinct_steps} distinct steps")

    mismatched_steps = 0
    mismatched_elements = 0
    max_param_error: Optional[float] = None
    mismatched_moment_steps = 0
    max_moment_error: Optional[float] = None
    update_sizes: list = []
    normalized_observed: list = []
    tensor_summaries = []

    for parameter in manifest:
        tensor_rows = sorted(per_tensor.get(parameter.name, []),
                             key=lambda row: row.step)
        if not tensor_rows:
            faults.append(
                f"{parameter.name} is in the manifest but has no "
                "recorded step, so it trained or decayed outside "
                "the record")
            tensor_summaries.append(AdamTensorSummary(
                tensor=parameter.name, numel=parameter.numel,
                decay=parameter.decay, steps=0, first_step=None,
                last_step=None, mismatched_steps=0,
                max_param_error=None, mean_abs_update=None))
            continue

        probe_count = len(parameter.initial_values)
        for row in tensor_rows:
            if len(row.gradient) != probe_count:
                faults.append(
                    f"{parameter.name} step {row.step} records "
                    f"{len(row.gradient)} probe elements against "
                    f"{probe_count} initial values, so the records "
                    "do not describe the same slice")
        step_numbers = [row.step for row in tensor_rows]
        for earlier, later in zip(step_numbers, step_numbers[1:]):
            gap = later - earlier
            if gap > 1:
                faults.append(
                    f"{parameter.name} steps jump from {earlier} "
                    f"to {later}, so {gap - 1} update(s) were "
                    "skipped or never logged, and the moments "
                    "and bias correction after the gap cannot "
                    "match a consecutive record")

        initial_moment = parameter.initial_exp_avg \
            or (0.0,) * probe_count
        initial_moment_sq = parameter.initial_exp_avg_sq \
            or (0.0,) * probe_count
        if any(value < -tolerance
               for value in initial_moment_sq):
            faults.append(
                f"{parameter.name} initial second moment holds a "
                "negative value, which no average of squared "
                "gradients produces")
        zero_moments = all(value == 0.0 for value in initial_moment) \
            and all(value == 0.0 for value in initial_moment_sq)
        bound_applies = zero_moments and initial_step == 0 \
            and step_numbers[0] == 1 \
            and declared_beta1 is not None \
            and declared_beta2 not in (None, 0.0)

        # Effective recipe for this parameter. A field that cannot
        # change this parameter's step is filled with the value
        # that makes it inert instead of blocking recomputation.
        effective_decay = declared_decay
        if effective_decay is None and not parameter.decay:
            effective_decay = 0.0
        effective_variant = variant
        if effective_variant is None and (
                effective_decay == 0.0 or not parameter.decay):
            effective_variant = "adamw"
        effective_placement = epsilon_placement
        if effective_placement is None and declared_epsilon == 0.0:
            effective_placement = "outside_sqrt"
        recipe_complete = None not in (
            declared_beta1, declared_beta2, declared_epsilon,
            effective_placement, effective_decay, effective_variant)

        values = list(parameter.initial_values)
        moment = list(initial_moment)
        moment_sq = list(initial_moment_sq)
        recorded_before = list(parameter.initial_values)
        tensor_mismatched = 0
        tensor_max_error: Optional[float] = None
        tensor_updates: list = []
        recomputable = recipe_complete
        previous_step = None
        for row in tensor_rows:
            rate = row.recorded_learning_rate
            if rate is not None and declared_rate is not None \
                    and abs(rate - declared_rate) \
                    > limits.learning_rate_tolerance:
                faults.append(
                    f"{parameter.name} step {row.step} recorded "
                    f"learning rate {rate:.6g} against a declared "
                    f"fixed rate of {declared_rate:.6g}")
            if rate is None:
                rate = declared_rate
            if len(row.gradient) != probe_count:
                recomputable = False
                recorded_before = list(row.recorded_values) \
                    if len(row.recorded_values) == probe_count \
                    else recorded_before
                previous_step = row.step
                continue
            changes = [abs(new - old) for new, old in zip(
                row.recorded_values, recorded_before)]
            tensor_updates.extend(changes)
            update_sizes.extend(changes)
            if row.recorded_exp_avg_sq is not None and any(
                    value < -tolerance
                    for value in row.recorded_exp_avg_sq):
                faults.append(
                    f"{parameter.name} step {row.step} recorded "
                    "second moment holds a negative value, which "
                    "no average of squared gradients produces")
            consecutive = previous_step is None \
                or row.step == previous_step + 1
            # The bound prices the update net of decoupled decay,
            # so it only applies where that component is known:
            # a coupled variant folds decay into the gradient and
            # needs no separate term.
            decay_known = not parameter.decay \
                or effective_variant == "adam" \
                or (effective_variant == "adamw"
                    and effective_decay is not None)
            if bound_applies and consecutive and decay_known \
                    and rate is not None:
                shrink = 0.0
                if effective_variant == "adamw" \
                        and parameter.decay \
                        and effective_decay is not None:
                    shrink = rate * effective_decay
                bound = max_normalized_update(
                    declared_beta1, declared_beta2,
                    initial_step + row.step)
                slack = 2.0 * tolerance / rate
                for position, (new, old) in enumerate(zip(
                        row.recorded_values, recorded_before)):
                    net = abs((new - old) + shrink * old) / rate
                    normalized_observed.append(net)
                    if net > bound + slack:
                        faults.append(
                            f"{parameter.name} step {row.step} "
                            f"probe {position} moved by a "
                            f"normalised update of {net:.6g}, past "
                            f"the bound of {bound:.6g} the declared "
                            "betas allow from zero moments at "
                            "this step, so the step was not "
                            "produced by the declared recipe")
                        break
            if recomputable and rate is None:
                unknowns.append(
                    f"{parameter.name} step {row.step} carries no "
                    "recorded learning rate and none is declared, "
                    "so its update cannot be recomputed")
                recomputable = False
            if recomputable:
                values, moment, moment_sq = expected_adam_step(
                    values, moment, moment_sq, row.gradient,
                    initial_step + row.step,
                    effective_variant, declared_beta1,
                    declared_beta2, declared_epsilon,
                    effective_placement, effective_decay, rate,
                    decay=parameter.decay)
                values = list(values)
                moment = list(moment)
                moment_sq = list(moment_sq)
                errors = [abs(a - b) for a, b in zip(
                    row.recorded_values, values)]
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
                        f"{parameter.name} step {row.step} "
                        "recorded values differ from the "
                        f"recomputed step at {bad} of "
                        f"{len(errors)} probe elements, largest "
                        f"error {row_max:.6g}, so the applied "
                        "betas, bias correction, epsilon, decay, "
                        "or learning rate was not the declared "
                        "recipe")
                moment_errors = []
                if row.recorded_exp_avg is not None:
                    moment_errors.extend(
                        abs(a - b) for a, b in zip(
                            row.recorded_exp_avg, moment))
                if row.recorded_exp_avg_sq is not None:
                    moment_errors.extend(
                        abs(a - b) for a, b in zip(
                            row.recorded_exp_avg_sq, moment_sq))
                if moment_errors:
                    moment_max = max(moment_errors)
                    max_moment_error = moment_max \
                        if max_moment_error is None \
                        else max(max_moment_error, moment_max)
                    if moment_max > tolerance:
                        mismatched_moment_steps += 1
                        faults.append(
                            f"{parameter.name} step {row.step} "
                            "recorded moments differ from the "
                            "recomputed moments, largest error "
                            f"{moment_max:.6g}, so the moments "
                            "were not updated from the recorded "
                            "gradients under the declared betas")
            recorded_before = list(row.recorded_values)
            previous_step = row.step

        mismatched_steps += tensor_mismatched
        if tensor_max_error is not None:
            max_param_error = tensor_max_error \
                if max_param_error is None \
                else max(max_param_error, tensor_max_error)
        tensor_summaries.append(AdamTensorSummary(
            tensor=parameter.name, numel=parameter.numel,
            decay=parameter.decay, steps=len(tensor_rows),
            first_step=step_numbers[0], last_step=step_numbers[-1],
            mismatched_steps=tensor_mismatched,
            max_param_error=tensor_max_error,
            mean_abs_update=(sum(tensor_updates)
                             / len(tensor_updates)
                             if tensor_updates else None)))

    mean_abs_update = sum(update_sizes) / len(update_sizes) \
        if update_sizes else None
    max_abs_update = max(update_sizes) if update_sizes else None
    if max_mean_abs_update is not None:
        if mean_abs_update is None:
            unknowns.append(
                "mean update bound claimed but no step could be "
                "measured, so the bound cannot be judged")
        elif mean_abs_update > max_mean_abs_update:
            faults.append(
                f"mean absolute update {mean_abs_update:.6g} "
                "exceeds the claimed bound "
                f"{max_mean_abs_update:.6g}")

    if len(manifest) < limits.min_tensors:
        unknowns.append(
            f"manifest holds {len(manifest)} parameters, below "
            f"the floor of {limits.min_tensors} for a clean "
            "verdict")
    step_counts = [summary.steps for summary in tensor_summaries]
    if step_counts and min(step_counts) \
            < limits.min_steps_per_tensor:
        unknowns.append(
            f"thinnest parameter holds {min(step_counts)} steps, "
            f"below the floor of {limits.min_steps_per_tensor} "
            "for a clean verdict")

    reasons = [f"fault: {fault}" for fault in faults]
    reasons += [f"unknown: {item}" for item in unknowns]
    if faults:
        verdict = "unsound"
        reasons.append(
            f"verdict unsound: {len(faults)} invariant breaks "
            f"across {len(rows)} step records")
    elif unknowns:
        verdict = "unknown"
        reasons.append(
            "verdict unknown: no invariant broke, but the record "
            "is too thin or incomplete to call the optimiser "
            "steps sound")
    else:
        verdict = "sound"
        reasons.append(
            f"verdict sound: {len(manifest)} parameters "
            f"recompute under {variant or 'adam'} "
            f"betas {declared_beta1:.6g} and "
            f"{declared_beta2:.6g} across {distinct_steps} "
            f"steps, mean absolute update {mean_abs_update:.6g}")

    return AdamSummary(
        run=run,
        verdict=verdict,
        tensor_count=len(manifest),
        decay_tensor_count=decay_tensor_count,
        step_records=len(rows),
        distinct_steps=distinct_steps,
        variant=variant,
        beta1=declared_beta1,
        beta2=declared_beta2,
        epsilon=declared_epsilon,
        epsilon_placement=epsilon_placement,
        weight_decay=declared_decay,
        learning_rate=declared_rate,
        mismatched_steps=mismatched_steps,
        mismatched_elements=mismatched_elements,
        max_param_error=max_param_error,
        mismatched_moment_steps=mismatched_moment_steps,
        max_moment_error=max_moment_error,
        mean_abs_update=mean_abs_update,
        max_abs_update=max_abs_update,
        max_normalized_update_observed=(
            max(normalized_observed) if normalized_observed
            else None),
        tensor_summaries=tuple(tensor_summaries),
        reasons=reasons)


def adam_markdown(summary: AdamSummary) -> str:
    """Render the audit summary as a short markdown report."""
    if not isinstance(summary, AdamSummary):
        raise ValueError("summary must be an AdamSummary")

    def shown(value: Optional[float]) -> str:
        return "n/a" if value is None else f"{value:.6g}"

    lines = [
        f"# Adam optimiser audit: {summary.run}",
        "",
        f"Verdict: **{summary.verdict}**, "
        f"{summary.tensor_count} parameters "
        f"({summary.decay_tensor_count} in the decay set), "
        f"{summary.step_records} step records over "
        f"{summary.distinct_steps} steps, {summary.variant} "
        f"betas {shown(summary.beta1)} and "
        f"{shown(summary.beta2)}, epsilon "
        f"{shown(summary.epsilon)} {summary.epsilon_placement}, "
        f"weight decay {shown(summary.weight_decay)}.",
        "",
        f"- Mismatched steps: {summary.mismatched_steps} "
        f"({summary.mismatched_elements} probe elements, largest "
        f"error {shown(summary.max_param_error)})",
        f"- Mismatched moment steps: "
        f"{summary.mismatched_moment_steps} (largest error "
        f"{shown(summary.max_moment_error)})",
        f"- Absolute update: mean {shown(summary.mean_abs_update)}, "
        f"largest {shown(summary.max_abs_update)}",
        "- Largest normalised update observed: "
        f"{shown(summary.max_normalized_update_observed)}",
        "",
        *[f"- {reason}" for reason in summary.reasons],
        "",
    ]
    return "\n".join(lines)
