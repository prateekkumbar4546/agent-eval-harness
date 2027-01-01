"""PPO audit for RL post-training runs.

Proximal Policy Optimization updates a policy from a recorded
batch of steps, and the declared recipe has five moving parts,
each of which fails quietly. The importance ratio compares the
new log probability of the taken action against the old one, and
the clipped surrogate takes the pessimistic side of the raw and
clipped ratio times the advantage; drop the clipping, or swap the
old and new columns, and the update still trains, just without
the trust region the run claims. The advantage itself usually
comes from generalised advantage estimation, a backwards recursion
over rewards, values, the discount, and the trace decay, cut at
episode ends; bootstrap through a terminal step, or swap the
discount and the decay, and every advantage in the trajectory
shifts while the loss curve still falls. Advantage normalisation
is a batch statistic, so normalising inside each trajectory under
a batch claim rescales some trajectories against others. The
value loss may be clipped around the old value, in which case the
recorded loss is the pessimistic side of the plain and clipped
squared errors, not whichever is smaller. And the approximate KL
that gates early stopping is an estimator with a sign convention:
the first order estimator can be negative on one step, the third
order estimator cannot, and recording one under a claim of the
other misstates how far the policy moved.

This module audits the claim from caller supplied recorded steps.
Nothing here runs a model, an environment, or a trainer.

- Each ``PPOStep`` carries a step id, a trajectory id, the step
  index inside its trajectory, the old and new log probabilities
  of the taken action, the advantage the update used, the reward,
  the old value estimate, the new value estimate, whether the
  episode ended after this step, and optionally the bootstrap
  value of the next state, the entropy, and the recorded ratio,
  policy loss, GAE advantage, value loss, and approximate KL.
- The recorded ratio must equal the exponential of new minus old
  log probability. The recorded policy loss must equal the
  negative clipped surrogate at the declared ``clip_epsilon``:
  the smaller of ratio times advantage and clipped ratio times
  advantage, negated. A step whose ratio sits outside the clip
  range on the side the advantage rewards is where clipping
  binds; if no recorded step ever leaves the clip range, the
  clipping arithmetic was never exercised and a clean verdict
  reads ``unknown`` unless the caller opts out of that gate.
- GAE is recomputed per trajectory in step index order. The
  temporal difference residual is reward plus discounted next
  value, zeroed at a terminal step, minus the old value; the
  advantage accumulates residuals backwards with discount times
  trace decay, also cut at a terminal step. A recorded GAE value
  must match that recursion at the declared ``gamma`` and
  ``gae_lambda``, and the advantage the update used must match
  the GAE value, or its batch normalisation when
  ``normalize_advantages`` is declared. Normalisation here means
  subtract the batch mean and divide by the sample standard
  deviation of the whole supplied batch plus 1e-8, the convention
  common trainers use; a batch whose GAE values are all equal
  normalises to zero. A non-terminal last step with no bootstrap
  value recorded, and no next step to take it from, leaves its
  whole trajectory unverifiable and reads ``unknown``. A recorded
  bootstrap value that disagrees with the next step old value in
  the same trajectory is a join fault. Step indices inside one
  trajectory must be consecutive; a gap means the recursion would
  step over a missing transition.
- The return a step is scored against is its GAE advantage plus
  its old value. The recorded value loss must equal the squared
  error of the new value against that return, or, when
  ``value_clip_epsilon`` is declared, the larger of that error
  and the error of the value clipped to within the epsilon of
  the old value. As with the policy clip, a declared value clip
  that no step exercises reads ``unknown`` unless opted out.
- The recorded approximate KL must match the declared estimator:
  ``k1`` is old minus new log probability, ``k3`` is the
  exponential of old minus new, minus one, minus old minus new.
  Both estimate the KL from the old policy to the new one on the
  taken action. Mean approximate KL, the clip fraction, the
  fraction of steps where clipping binds, mean entropy, mean
  advantage, and mean policy and value losses are always
  reported and gated only when the caller claims a bound.
- A log probability above zero is impossible, a negative entropy
  is impossible, a non-positive recorded ratio is impossible, a
  negative recorded value loss is impossible, and an importance
  ratio too large to represent means the taken action had
  essentially no probability under the old policy. Each counts as
  a fault at any sample size. Thin evidence reads ``unknown``:
  too few steps, no clip epsilon declared to recompute against,
  bootstrap values missing, clip ranges never exercised, or
  recorded ratios and policy losses missing while required. A
  proven fault reads ``unsound`` at any sample size; the floors
  only gate a clean verdict.

Verdicts: ``sound`` when every invariant holds on enough steps
with the needed artifacts recorded; ``unsound`` when any
invariant breaks; ``unknown`` on thin evidence or a missing
artifact.

Limits, stated plainly: the audit checks recorded steps, not the
trainer, not the reward, and not the environment. It sees one
batch, so whether the old log probabilities really came from the
behaviour policy, whether rewards were shaped or scaled before
recording, whether the value bootstrap at a time limit truncation
should have been kept rather than cut, and whether the advantage
normalisation batch in the trainer was larger than the batch
supplied here all pass as long as the arithmetic is consistent.
The recomputation assumes the old and new log probabilities name
the same taken action at the same step under the same prompt; a
join that pairs one step with another step log probabilities is
invisible unless the recorded losses were computed before the
join. One batch also says nothing about whether the recipe
converges, whether the reward is the right one, or whether the
policy generalises. The GRPO audit covers group relative
advantages; this audit covers the value based PPO update, and the
two share only the ratio clipping idea.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

__all__ = [
    "KL_ESTIMATORS",
    "PPOStep",
    "PPOStepSummary",
    "PPOSummary",
    "PPOThresholds",
    "approx_kl",
    "audit_ppo",
    "clipped_surrogate_loss",
    "gae_advantages",
    "ppo_markdown",
    "ppo_ratio",
    "steps_needed_for_fault_tolerance",
    "value_loss",
]

VERDICTS = ("sound", "unsound", "unknown")
KL_ESTIMATORS = ("k1", "k3")
_MAX_LOG_RATIO = 700.0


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


def _plural(count: int, singular: str, plural: str) -> str:
    return singular if count == 1 else plural


@dataclass(frozen=True)
class PPOStep:
    """One recorded PPO step from one trajectory.

    ``old_logprob`` and ``new_logprob`` are the log probabilities
    of the taken action under the behaviour policy and the policy
    being updated. ``advantage`` is the advantage the update
    actually used, after any normalisation. ``old_value`` is the
    value estimate recorded at rollout time and ``value`` the one
    being trained; ``next_value`` is the bootstrap value of the
    next state where recorded, and may be left unset when the
    next step in the trajectory carries it or the episode ended.
    The ``recorded_*`` fields are what the trainer logged, or
    ``None`` where it logged nothing.
    """

    step_id: str
    trajectory_id: str
    step_index: int
    old_logprob: float
    new_logprob: float
    advantage: float
    reward: float
    old_value: float
    value: float
    done: bool = False
    next_value: Optional[float] = None
    entropy: Optional[float] = None
    recorded_ratio: Optional[float] = None
    recorded_policy_loss: Optional[float] = None
    recorded_gae: Optional[float] = None
    recorded_value_loss: Optional[float] = None
    recorded_approx_kl: Optional[float] = None
    slice: str = "all"

    def __post_init__(self) -> None:
        for name in ("step_id", "trajectory_id", "slice"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.step_index, bool) or not isinstance(
                self.step_index, int):
            raise ValueError("step_index must be an int")
        if self.step_index < 0:
            raise ValueError("step_index must be at least 0")
        if not isinstance(self.done, bool):
            raise ValueError("done must be a bool")
        for name in ("old_logprob", "new_logprob", "advantage",
                     "reward", "old_value", "value"):
            object.__setattr__(
                self, name, _check_number(name, getattr(self, name)))
        for name in ("next_value", "entropy", "recorded_ratio",
                     "recorded_policy_loss", "recorded_gae",
                     "recorded_value_loss", "recorded_approx_kl"):
            object.__setattr__(
                self, name,
                _check_optional_number(name, getattr(self, name)))


@dataclass(frozen=True)
class PPOThresholds:
    """Bounds for calling recorded PPO steps sound.

    The gated bounds are unset by default, so mean approximate
    KL, clip fraction, and mean entropy are reported but not
    gated unless the caller claims them. ``min_steps`` is the
    evidence floor for a clean verdict. ``require_clip_exercised``
    keeps a clean verdict from claiming clipping arithmetic that
    no recorded step ever exercised; turn it off for batches
    where a small update legitimately never reaches the clip
    range and only the other invariants are being claimed.
    ``loss_tolerance`` absorbs float32 recording of log
    probabilities, advantages, and losses.
    """

    max_mean_approx_kl: Optional[float] = None
    max_clip_fraction: Optional[float] = None
    min_mean_entropy: Optional[float] = None
    min_steps: int = 32
    require_clip_exercised: bool = True
    loss_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        if self.max_mean_approx_kl is not None:
            number = _check_number(
                "max_mean_approx_kl", self.max_mean_approx_kl)
            if number < 0:
                raise ValueError("max_mean_approx_kl must be at least 0")
            object.__setattr__(self, "max_mean_approx_kl", number)
        if self.max_clip_fraction is not None:
            number = _check_number(
                "max_clip_fraction", self.max_clip_fraction)
            if not 0 <= number <= 1:
                raise ValueError(
                    f"max_clip_fraction must be in [0, 1], "
                    f"got {self.max_clip_fraction!r}")
            object.__setattr__(self, "max_clip_fraction", number)
        if self.min_mean_entropy is not None:
            number = _check_number(
                "min_mean_entropy", self.min_mean_entropy)
            if number < 0:
                raise ValueError("min_mean_entropy must be at least 0")
            object.__setattr__(self, "min_mean_entropy", number)
        _check_positive_int("min_steps", self.min_steps)
        if not isinstance(self.require_clip_exercised, bool):
            raise ValueError("require_clip_exercised must be a bool")
        tolerance = _check_number("loss_tolerance", self.loss_tolerance)
        if tolerance < 0:
            raise ValueError("loss_tolerance must be at least 0")
        object.__setattr__(self, "loss_tolerance", tolerance)


@dataclass(frozen=True)
class PPOStepSummary:
    """Accounting for one recorded PPO step."""

    step_id: str
    trajectory_id: str
    step_index: int
    slice: str
    ratio: Optional[float]
    gae: Optional[float]
    policy_loss: Optional[float]
    value_loss: Optional[float]
    approx_kl: float
    outside_clip: bool
    clip_binds: bool
    ratio_mismatch: bool
    policy_loss_mismatch: bool
    gae_mismatch: bool
    advantage_mismatch: bool
    value_loss_mismatch: bool
    approx_kl_mismatch: bool
    bootstrap_mismatch: bool
    invalid_values: int

    @property
    def faults(self) -> int:
        return (
            (1 if self.ratio_mismatch else 0)
            + (1 if self.policy_loss_mismatch else 0)
            + (1 if self.gae_mismatch else 0)
            + (1 if self.advantage_mismatch else 0)
            + (1 if self.value_loss_mismatch else 0)
            + (1 if self.approx_kl_mismatch else 0)
            + (1 if self.bootstrap_mismatch else 0)
            + self.invalid_values)


@dataclass(frozen=True)
class PPOSummary:
    name: str
    verdict: str
    clip_epsilon: Optional[float]
    gamma: float
    gae_lambda: float
    normalize_advantages: bool
    value_clip_epsilon: Optional[float]
    kl_estimator: str
    steps: int
    trajectories: int
    terminal_steps: int
    missing_bootstrap_trajectories: int
    trajectory_gaps: int
    missing_recorded: int
    invalid_values: int
    ratio_mismatches: int
    max_ratio_error: float
    policy_loss_mismatches: int
    max_policy_loss_error: float
    gae_mismatches: int
    max_gae_error: float
    advantage_mismatches: int
    max_advantage_error: float
    value_loss_mismatches: int
    max_value_loss_error: float
    approx_kl_mismatches: int
    max_approx_kl_error: float
    bootstrap_mismatches: int
    steps_outside_clip: int
    steps_clip_binds: int
    steps_outside_value_clip: int
    clip_fraction: Optional[float]
    mean_approx_kl: Optional[float]
    mean_entropy: Optional[float]
    mean_advantage: Optional[float]
    mean_policy_loss: Optional[float]
    mean_value_loss: Optional[float]
    steps_with_faults: int
    worst_steps: tuple[PPOStepSummary, ...]
    reasons: tuple[str, ...]


def _check_recipe(
        clip_epsilon: Optional[float], gamma: float,
        gae_lambda: float, value_clip_epsilon: Optional[float],
        kl_estimator: str,
) -> tuple[Optional[float], float, float, Optional[float]]:
    if kl_estimator not in KL_ESTIMATORS:
        raise ValueError(
            f"kl_estimator must be one of {KL_ESTIMATORS}, "
            f"got {kl_estimator!r}")
    checked_clip = _check_optional_number("clip_epsilon", clip_epsilon)
    if checked_clip is not None and not 0 < checked_clip < 1:
        raise ValueError("clip_epsilon must be in (0, 1)")
    checked_gamma = _check_number("gamma", gamma)
    if not 0 <= checked_gamma <= 1:
        raise ValueError(f"gamma must be in [0, 1], got {gamma!r}")
    checked_lambda = _check_number("gae_lambda", gae_lambda)
    if not 0 <= checked_lambda <= 1:
        raise ValueError(
            f"gae_lambda must be in [0, 1], got {gae_lambda!r}")
    checked_value_clip = _check_optional_number(
        "value_clip_epsilon", value_clip_epsilon)
    if checked_value_clip is not None and checked_value_clip <= 0:
        raise ValueError("value_clip_epsilon must be above 0")
    return checked_clip, checked_gamma, checked_lambda, checked_value_clip


def _check_step(step: PPOStep) -> PPOStep:
    if not isinstance(step, PPOStep):
        raise ValueError("step must be a PPOStep")
    return step


def ppo_ratio(step: PPOStep) -> float:
    """Importance ratio of one recorded step, new against old."""
    _check_step(step)
    log_ratio = step.new_logprob - step.old_logprob
    if log_ratio > _MAX_LOG_RATIO:
        raise ValueError(
            "importance ratio is too large to represent; the taken "
            "action had essentially no probability under the old "
            "policy")
    return math.exp(log_ratio)


def clipped_surrogate_loss(step: PPOStep, clip_epsilon: float) -> float:
    """Policy loss one recorded step produces under a clip claim.

    The loss is the negated pessimistic surrogate: the smaller of
    ratio times advantage and clipped ratio times advantage,
    negated, so a step the clip protects against still records
    the clipped value.
    """
    _check_step(step)
    checked_clip, _, _, _ = _check_recipe(
        clip_epsilon, 1.0, 1.0, None, "k3")
    ratio = ppo_ratio(step)
    clipped = min(max(ratio, 1.0 - checked_clip), 1.0 + checked_clip)
    return -min(ratio * step.advantage, clipped * step.advantage)


def approx_kl(step: PPOStep, estimator: str = "k3") -> float:
    """Approximate KL from the old policy to the new one.

    ``k1`` is old minus new log probability and can be negative
    on one step. ``k3`` adds the exponential term, is never
    negative, and is the lower variance estimator trainers
    usually gate early stopping on.
    """
    _check_step(step)
    _check_recipe(0.2, 1.0, 1.0, None, estimator)
    log_ratio_old = step.old_logprob - step.new_logprob
    if estimator == "k1":
        return log_ratio_old
    if log_ratio_old > _MAX_LOG_RATIO:
        raise ValueError(
            "approximate KL is too large to represent; the taken "
            "action had essentially no probability under the new "
            "policy")
    return math.exp(log_ratio_old) - 1.0 - log_ratio_old


def value_loss(
        step: PPOStep, return_value: float,
        value_clip_epsilon: Optional[float] = None) -> float:
    """Value loss one recorded step produces against its return.

    Without a value clip this is the squared error of the new
    value. With one it is the larger of that error and the error
    of the value clipped to within the epsilon of the old value,
    the pessimistic form, so moving the value a long way toward
    the return in one update still records the clipped error.
    """
    _check_step(step)
    checked_return = _check_number("return_value", return_value)
    _, _, _, checked_clip = _check_recipe(
        0.2, 1.0, 1.0, value_clip_epsilon, "k3")
    plain = (step.value - checked_return) ** 2
    if checked_clip is None:
        return plain
    clipped_value = step.old_value + min(
        max(step.value - step.old_value, -checked_clip), checked_clip)
    return max(plain, (clipped_value - checked_return) ** 2)


def _group_trajectories(
        steps: Sequence[PPOStep],
) -> dict[str, list[PPOStep]]:
    grouped: dict[str, list[PPOStep]] = {}
    for step in steps:
        grouped.setdefault(step.trajectory_id, []).append(step)
    for trajectory in grouped.values():
        trajectory.sort(key=lambda step: step.step_index)
    return grouped


def _trajectory_gae(
        trajectory: Sequence[PPOStep], gamma: float,
        gae_lambda: float) -> Optional[list[float]]:
    """GAE per step in index order, or None if unverifiable.

    A non-terminal last step with no bootstrap value recorded
    makes the whole backwards recursion unverifiable, because
    every earlier advantage accumulates through it.
    """
    advantages = [0.0] * len(trajectory)
    running = 0.0
    for position in range(len(trajectory) - 1, -1, -1):
        step = trajectory[position]
        if step.done:
            next_value = 0.0
        elif step.next_value is not None:
            next_value = step.next_value
        elif position + 1 < len(trajectory):
            next_value = trajectory[position + 1].old_value
        else:
            return None
        delta = step.reward + gamma * next_value - step.old_value
        if step.done:
            running = delta
        else:
            running = delta + gamma * gae_lambda * running
        advantages[position] = running
    return advantages


def gae_advantages(
        steps: Sequence[PPOStep], gamma: float = 0.99,
        gae_lambda: float = 0.95) -> dict[str, float]:
    """Recomputed GAE advantage per step id for recorded steps.

    Steps from a trajectory whose bootstrap value is missing are
    left out of the mapping rather than guessed.
    """
    _, checked_gamma, checked_lambda, _ = _check_recipe(
        0.2, gamma, gae_lambda, None, "k3")
    if isinstance(steps, (str, bytes)) or not steps:
        raise ValueError("steps must be a non-empty sequence")
    rows = [_check_step(step) for step in steps]
    result: dict[str, float] = {}
    for trajectory in _group_trajectories(rows).values():
        advantages = _trajectory_gae(
            trajectory, checked_gamma, checked_lambda)
        if advantages is None:
            continue
        for step, advantage in zip(trajectory, advantages):
            result[step.step_id] = advantage
    return result


def steps_needed_for_fault_tolerance(
        tolerance: float, confidence: float = 0.95) -> int:
    """Steps to inspect with zero faults to bound the fault rate.

    With no faults in ``n`` independent steps, the fault rate is
    below ``tolerance`` at the stated confidence when
    ``(1 - tolerance) ** n <= 1 - confidence``. Steps inside one
    trajectory share a rollout and a value function, so treat the
    result as a floor across trajectories, not a guarantee within
    one.
    """
    for name, value in (("tolerance", tolerance),
                        ("confidence", confidence)):
        number = _check_number(name, value)
        if not 0 < number < 1:
            raise ValueError(
                f"{name} must be in (0, 1), got {value!r}")
    return math.ceil(
        math.log(1.0 - confidence) / math.log(1.0 - tolerance))


def audit_ppo(
        name: str,
        steps: Sequence[PPOStep],
        clip_epsilon: Optional[float] = None,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        normalize_advantages: bool = False,
        value_clip_epsilon: Optional[float] = None,
        kl_estimator: str = "k3",
        require_recorded: bool = True,
        thresholds: Optional[PPOThresholds] = None,
) -> PPOSummary:
    """Audit whether recorded steps carry the declared PPO signal.

    ``clip_epsilon`` states the recipe the recorded policy losses
    are recomputed against; leaving it unset reads ``unknown`` on
    otherwise clean steps, because losses cannot be checked
    against a trust region nobody stated. ``require_recorded``
    scopes the verdict to step structure and the recomputed
    statistics alone for callers who record log probabilities and
    advantages but not losses.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    checked_clip, checked_gamma, checked_lambda, checked_value_clip = \
        _check_recipe(
            clip_epsilon, gamma, gae_lambda, value_clip_epsilon,
            kl_estimator)
    if not isinstance(normalize_advantages, bool):
        raise ValueError("normalize_advantages must be a bool")
    if isinstance(steps, (str, bytes)) or not steps:
        raise ValueError("steps must be a non-empty sequence")
    rows = list(steps)
    for row in rows:
        _check_step(row)
    ids = [row.step_id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("step_id values must be unique")
    grouped = _group_trajectories(rows)
    for trajectory_id, trajectory in grouped.items():
        indices = [step.step_index for step in trajectory]
        if len(set(indices)) != len(indices):
            raise ValueError(
                f"step_index values inside trajectory "
                f"{trajectory_id!r} must be unique")
    bounds = thresholds if thresholds is not None else PPOThresholds()
    if not isinstance(bounds, PPOThresholds):
        raise ValueError("thresholds must be a PPOThresholds")
    tolerance = bounds.loss_tolerance

    gae_by_step: dict[str, float] = {}
    missing_bootstrap = 0
    trajectory_gaps = 0
    bootstrap_mismatch_ids: set[str] = set()
    for trajectory in grouped.values():
        indices = [step.step_index for step in trajectory]
        if indices != list(range(indices[0], indices[0] + len(indices))):
            trajectory_gaps += 1
        advantages = _trajectory_gae(
            trajectory, checked_gamma, checked_lambda)
        if advantages is None:
            missing_bootstrap += 1
        else:
            for step, advantage in zip(trajectory, advantages):
                gae_by_step[step.step_id] = advantage
        for position, step in enumerate(trajectory[:-1]):
            if step.done or step.next_value is None:
                continue
            following = trajectory[position + 1]
            if abs(step.next_value - following.old_value) > tolerance:
                bootstrap_mismatch_ids.add(step.step_id)

    expected_advantage: dict[str, float] = {}
    if len(gae_by_step) == len(rows):
        if normalize_advantages and len(rows) >= 2:
            values = [gae_by_step[row.step_id] for row in rows]
            mean_value = sum(values) / len(values)
            variance = sum(
                (value - mean_value) ** 2 for value in values) / (
                    len(values) - 1)
            spread = math.sqrt(variance)
            for row in rows:
                expected_advantage[row.step_id] = (
                    (gae_by_step[row.step_id] - mean_value)
                    / (spread + 1e-8) if spread > 0 else 0.0)
        elif not normalize_advantages:
            expected_advantage = dict(gae_by_step)

    per_step: list[PPOStepSummary] = []
    counts = {
        "invalid": 0, "ratio": 0, "policy": 0, "gae": 0,
        "advantage": 0, "value": 0, "kl": 0,
    }
    max_errors = {key: 0.0 for key in counts}
    missing_recorded = 0
    terminal_steps = 0
    steps_outside_clip = 0
    steps_clip_binds = 0
    steps_outside_value_clip = 0
    kl_values: list[float] = []
    entropies: list[float] = []
    policy_losses: list[float] = []
    value_losses: list[float] = []

    for step in rows:
        invalid = 0
        if step.old_logprob > tolerance:
            invalid += 1
        if step.new_logprob > tolerance:
            invalid += 1
        if step.entropy is not None and step.entropy < -tolerance:
            invalid += 1
        if step.recorded_ratio is not None and \
                step.recorded_ratio <= 0:
            invalid += 1
        if step.recorded_value_loss is not None and \
                step.recorded_value_loss < -tolerance:
            invalid += 1
        log_ratio = step.new_logprob - step.old_logprob
        ratio = None
        if log_ratio > _MAX_LOG_RATIO:
            invalid += 1
        else:
            ratio = math.exp(log_ratio)
        counts["invalid"] += invalid
        if step.done:
            terminal_steps += 1
        if step.recorded_ratio is None and \
                step.recorded_policy_loss is None:
            missing_recorded += 1
        if step.entropy is not None:
            entropies.append(step.entropy)
        if checked_value_clip is not None and abs(
                step.value - step.old_value) > checked_value_clip:
            steps_outside_value_clip += 1

        step_kl = approx_kl(step, kl_estimator) \
            if step.old_logprob - step.new_logprob <= _MAX_LOG_RATIO \
            else float("inf")
        if math.isfinite(step_kl):
            kl_values.append(step_kl)
        else:
            invalid += 1
            counts["invalid"] += 1

        outside_clip = False
        clip_binds = False
        policy_loss = None
        if checked_clip is not None and ratio is not None:
            outside_clip = ratio < 1.0 - checked_clip or \
                ratio > 1.0 + checked_clip
            clipped = min(
                max(ratio, 1.0 - checked_clip), 1.0 + checked_clip)
            clip_binds = outside_clip and (
                clipped * step.advantage < ratio * step.advantage)
            policy_loss = -min(
                ratio * step.advantage, clipped * step.advantage)
            policy_losses.append(policy_loss)
        if outside_clip:
            steps_outside_clip += 1
        if clip_binds:
            steps_clip_binds += 1

        gae = gae_by_step.get(step.step_id)
        step_value_loss = None
        if gae is not None:
            step_value_loss = value_loss(
                step, gae + step.old_value, checked_value_clip)
            value_losses.append(step_value_loss)

        def mismatch(recorded: Optional[float],
                     expected: Optional[float],
                     key: str) -> bool:
            if recorded is None or expected is None:
                return False
            error = abs(recorded - expected)
            max_errors[key] = max(max_errors[key], error)
            if error > tolerance:
                counts[key] += 1
                return True
            return False

        ratio_mismatch = mismatch(step.recorded_ratio, ratio, "ratio")
        policy_mismatch = mismatch(
            step.recorded_policy_loss, policy_loss, "policy")
        gae_mismatch = mismatch(step.recorded_gae, gae, "gae")
        advantage_mismatch = mismatch(
            step.advantage,
            expected_advantage.get(step.step_id), "advantage")
        value_mismatch = mismatch(
            step.recorded_value_loss, step_value_loss, "value")
        kl_mismatch = mismatch(
            step.recorded_approx_kl,
            step_kl if math.isfinite(step_kl) else None, "kl")

        per_step.append(PPOStepSummary(
            step_id=step.step_id,
            trajectory_id=step.trajectory_id,
            step_index=step.step_index,
            slice=step.slice,
            ratio=ratio,
            gae=gae,
            policy_loss=policy_loss,
            value_loss=step_value_loss,
            approx_kl=step_kl,
            outside_clip=outside_clip,
            clip_binds=clip_binds,
            ratio_mismatch=ratio_mismatch,
            policy_loss_mismatch=policy_mismatch,
            gae_mismatch=gae_mismatch,
            advantage_mismatch=advantage_mismatch,
            value_loss_mismatch=value_mismatch,
            approx_kl_mismatch=kl_mismatch,
            bootstrap_mismatch=step.step_id in bootstrap_mismatch_ids,
            invalid_values=invalid))

    def mean(values: list[float]) -> Optional[float]:
        return sum(values) / len(values) if values else None

    mean_kl = mean(kl_values)
    mean_entropy = mean(entropies)
    clip_fraction = steps_outside_clip / len(rows) \
        if checked_clip is not None else None

    faults = (
        counts["ratio"] + counts["policy"] + counts["gae"]
        + counts["advantage"] + counts["value"] + counts["kl"]
        + counts["invalid"] + len(bootstrap_mismatch_ids)
        + trajectory_gaps)
    gated_failures: list[str] = []
    if bounds.max_mean_approx_kl is not None and mean_kl is not None \
            and mean_kl > bounds.max_mean_approx_kl:
        gated_failures.append(
            f"mean approximate KL {mean_kl:.4f} exceeds the "
            f"claimed bound {bounds.max_mean_approx_kl:.4f}, so "
            f"the policy moved further from the behaviour policy "
            f"than claimed")
    if bounds.max_clip_fraction is not None and \
            clip_fraction is not None and \
            clip_fraction > bounds.max_clip_fraction:
        gated_failures.append(
            f"clip fraction {clip_fraction:.4f} exceeds the "
            f"claimed bound {bounds.max_clip_fraction:.4f}")
    if bounds.min_mean_entropy is not None and \
            mean_entropy is not None and \
            mean_entropy < bounds.min_mean_entropy:
        gated_failures.append(
            f"mean entropy {mean_entropy:.4f} is below the "
            f"claimed bound {bounds.min_mean_entropy:.4f}")

    reasons: list[str] = []
    if counts["policy"]:
        reasons.append(
            f"{counts['policy']} recorded policy "
            f"{_plural(counts['policy'], 'loss', 'losses')} "
            f"disagreeing with the clipped surrogate at clip "
            f"epsilon {checked_clip} recomputed from the recorded "
            f"log probabilities and advantages, largest error "
            f"{max_errors['policy']:.4f}")
    if counts["ratio"]:
        reasons.append(
            f"{counts['ratio']} recorded importance "
            f"{_plural(counts['ratio'], 'ratio', 'ratios')} "
            f"disagreeing with the recorded log probabilities, "
            f"largest error {max_errors['ratio']:.4f}")
    if counts["gae"]:
        reasons.append(
            f"{counts['gae']} recorded GAE "
            f"{_plural(counts['gae'], 'value', 'values')} "
            f"disagreeing with the recursion at gamma "
            f"{checked_gamma} and lambda {checked_lambda} "
            f"recomputed from the recorded rewards and values, "
            f"largest error {max_errors['gae']:.4f}")
    if counts["advantage"]:
        normalisation = "batch normalised " if normalize_advantages \
            else ""
        reasons.append(
            f"{counts['advantage']} recorded "
            f"{_plural(counts['advantage'], 'advantage', 'advantages')} "
            f"disagreeing with the {normalisation}GAE advantage "
            f"recomputed from the recorded rewards and values, "
            f"largest error {max_errors['advantage']:.4f}")
    if counts["value"]:
        clip_text = (
            f" with value clip epsilon {checked_value_clip}"
            if checked_value_clip is not None else "")
        reasons.append(
            f"{counts['value']} recorded value "
            f"{_plural(counts['value'], 'loss', 'losses')} "
            f"disagreeing with the squared error against the GAE "
            f"return{clip_text}, largest error "
            f"{max_errors['value']:.4f}")
    if counts["kl"]:
        reasons.append(
            f"{counts['kl']} recorded approximate KL "
            f"{_plural(counts['kl'], 'value', 'values')} "
            f"disagreeing with the {kl_estimator} estimator "
            f"recomputed from the recorded log probabilities, "
            f"largest error {max_errors['kl']:.4f}")
    if bootstrap_mismatch_ids:
        count = len(bootstrap_mismatch_ids)
        reasons.append(
            f"{count} recorded bootstrap "
            f"{_plural(count, 'value', 'values')} disagreeing "
            f"with the next step old value in the same trajectory, "
            f"so the GAE recursion and the recorded values name "
            f"different next states")
    if trajectory_gaps:
        reasons.append(
            f"{trajectory_gaps} "
            f"{_plural(trajectory_gaps, 'trajectory', 'trajectories')} "
            f"with non-consecutive step indices, so the GAE "
            f"recursion would step over a missing transition")
    if counts["invalid"]:
        reasons.append(
            f"{counts['invalid']} recorded "
            f"{_plural(counts['invalid'], 'value', 'values')} that "
            f"no log probability, entropy, importance ratio, or "
            f"value loss can take")
    reasons.extend(gated_failures)

    unknown_reasons: list[str] = []
    if checked_clip is None:
        unknown_reasons.append(
            "no clip epsilon declared, so recorded policy losses "
            "cannot be recomputed against a stated trust region")
    if missing_bootstrap:
        unknown_reasons.append(
            f"{missing_bootstrap} "
            f"{_plural(missing_bootstrap, 'trajectory', 'trajectories')} "
            f"end without a terminal step or a recorded bootstrap "
            f"value, so their GAE advantages cannot be recomputed")
    if normalize_advantages and len(gae_by_step) != len(rows):
        unknown_reasons.append(
            "advantages are claimed batch normalised but some GAE "
            "values cannot be recomputed, so the batch mean and "
            "spread cannot be checked")
    if require_recorded and missing_recorded:
        unknown_reasons.append(
            f"{missing_recorded} steps carry neither a recorded "
            f"ratio nor a recorded policy loss, so the applied "
            f"signal cannot be checked")
    if bounds.require_clip_exercised and checked_clip is not None \
            and steps_outside_clip == 0:
        unknown_reasons.append(
            "no recorded step leaves the clip range, so the "
            "clipping arithmetic the claim rests on was never "
            "exercised")
    if bounds.require_clip_exercised and \
            checked_value_clip is not None and \
            steps_outside_value_clip == 0:
        unknown_reasons.append(
            "no recorded step leaves the value clip range, so "
            "the value clipping arithmetic was never exercised")
    if len(rows) < bounds.min_steps:
        unknown_reasons.append(
            f"only {len(rows)} recorded "
            f"{_plural(len(rows), 'step', 'steps')}, below the "
            f"floor of {bounds.min_steps} for a clean verdict")

    if faults or gated_failures:
        verdict = "unsound"
    elif unknown_reasons:
        verdict = "unknown"
        reasons.extend(unknown_reasons)
    else:
        verdict = "sound"
        suffix = " (recorded losses not required)" \
            if not require_recorded else ""
        reasons.append(
            f"recorded losses match the declared recipe at clip "
            f"epsilon {checked_clip}, gamma {checked_gamma}, and "
            f"lambda {checked_lambda} across {len(rows)} steps in "
            f"{len(grouped)} trajectories, with clipping binding "
            f"on {steps_clip_binds} steps{suffix}")

    worst = tuple(sorted(
        (row for row in per_step if row.faults),
        key=lambda row: (-row.faults, row.step_id))[:5])
    return PPOSummary(
        name=name,
        verdict=verdict,
        clip_epsilon=checked_clip,
        gamma=checked_gamma,
        gae_lambda=checked_lambda,
        normalize_advantages=normalize_advantages,
        value_clip_epsilon=checked_value_clip,
        kl_estimator=kl_estimator,
        steps=len(rows),
        trajectories=len(grouped),
        terminal_steps=terminal_steps,
        missing_bootstrap_trajectories=missing_bootstrap,
        trajectory_gaps=trajectory_gaps,
        missing_recorded=missing_recorded,
        invalid_values=counts["invalid"],
        ratio_mismatches=counts["ratio"],
        max_ratio_error=max_errors["ratio"],
        policy_loss_mismatches=counts["policy"],
        max_policy_loss_error=max_errors["policy"],
        gae_mismatches=counts["gae"],
        max_gae_error=max_errors["gae"],
        advantage_mismatches=counts["advantage"],
        max_advantage_error=max_errors["advantage"],
        value_loss_mismatches=counts["value"],
        max_value_loss_error=max_errors["value"],
        approx_kl_mismatches=counts["kl"],
        max_approx_kl_error=max_errors["kl"],
        bootstrap_mismatches=len(bootstrap_mismatch_ids),
        steps_outside_clip=steps_outside_clip,
        steps_clip_binds=steps_clip_binds,
        steps_outside_value_clip=steps_outside_value_clip,
        clip_fraction=clip_fraction,
        mean_approx_kl=mean_kl,
        mean_entropy=mean_entropy,
        mean_advantage=mean([row.advantage for row in rows]),
        mean_policy_loss=mean(policy_losses),
        mean_value_loss=mean(value_losses),
        steps_with_faults=sum(1 for row in per_step if row.faults),
        worst_steps=worst,
        reasons=tuple(reasons))


def ppo_markdown(summary: PPOSummary) -> str:
    """Render a PPO audit summary as a markdown table."""
    def number(value: Optional[float]) -> str:
        return f"{value:.4f}" if value is not None else "not recorded"

    lines = [
        f"## PPO audit: {summary.name}",
        "",
        f"Verdict: **{summary.verdict}**",
        "",
        "| measure | value |",
        "| --- | --- |",
        f"| clip epsilon | {number(summary.clip_epsilon)} |",
        f"| gamma | {summary.gamma:.4f} |",
        f"| GAE lambda | {summary.gae_lambda:.4f} |",
        f"| advantages normalised | "
        f"{'yes' if summary.normalize_advantages else 'no'} |",
        f"| value clip epsilon | "
        f"{number(summary.value_clip_epsilon)} |",
        f"| KL estimator | {summary.kl_estimator} |",
        f"| steps | {summary.steps} |",
        f"| trajectories | {summary.trajectories} |",
        f"| policy loss mismatches | "
        f"{summary.policy_loss_mismatches} |",
        f"| largest policy loss error | "
        f"{summary.max_policy_loss_error:.4f} |",
        f"| GAE mismatches | {summary.gae_mismatches} |",
        f"| advantage mismatches | {summary.advantage_mismatches} |",
        f"| value loss mismatches | {summary.value_loss_mismatches} |",
        f"| approximate KL mismatches | "
        f"{summary.approx_kl_mismatches} |",
        f"| steps outside clip | {summary.steps_outside_clip} |",
        f"| steps where clipping binds | {summary.steps_clip_binds} |",
        f"| clip fraction | {number(summary.clip_fraction)} |",
        f"| mean approximate KL | {number(summary.mean_approx_kl)} |",
        f"| mean entropy | {number(summary.mean_entropy)} |",
        f"| mean policy loss | {number(summary.mean_policy_loss)} |",
        f"| mean value loss | {number(summary.mean_value_loss)} |",
        "",
    ]
    for reason in summary.reasons:
        lines.append(f"- {reason}")
    return "\n".join(lines) + "\n"
