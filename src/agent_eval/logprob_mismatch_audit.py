"""Training and inference logprob mismatch audit for RL rollouts.

In RL post-training the rollout engine samples completions and logs a
per token log probability for each sampled token. The trainer then
recomputes log probabilities for the same tokens under its own copy of
the policy, and the policy gradient ratio is built from the gap. When
the two engines agree, the gap is numeric noise. When they disagree,
because of a stale weight sync, a different temperature or top-p in the
sampler than the trainer assumes, a quantised or differently batched
inference stack, or a masking bug, the ratio quietly stops being the
ratio the algorithm thinks it is. Tokens clip that should not, stale
behaviour data is trained on as if it were current, and the run still
produces a falling loss.

This module audits that claim from caller supplied paired logprobs.
Nothing here runs a model or trains one.

- Each ``RolloutSequence`` carries the sampled token logprobs the
  rollout engine reported, the trainer recomputed logprobs for the
  same tokens in the same order, the policy version and step that
  produced the rollout, and the sampling temperature and top-p the
  rollout actually used. The audit call carries what the trainer
  believes: its policy version and step, and the temperature and
  top-p it assumes when it builds ratios.
- Per token, ``delta`` is trainer minus rollout logprob, so
  ``exp(delta)`` is the importance ratio of trainer policy to
  behaviour policy. The audit reports the mean, mean absolute, p95
  absolute, and maximum absolute delta, plus two KL approximations
  from sampled tokens only. The k1 estimator is the mean of
  ``-delta``. The k3 estimator is the mean of ``exp(delta) - 1 -
  delta``, which is never negative per token and has lower variance.
  Both estimate KL from the behaviour distribution to the trainer
  distribution under the sampled tokens. Neither is the true KL over
  the full vocabulary, which sampled logprobs alone cannot identify.
- The clipping fraction is the share of tokens whose ratio falls
  outside ``[1 - clip_epsilon, 1 + clip_epsilon]``, split into the
  share above the band and the share below it, because a one sided
  clip pattern points at a systematic shift rather than noise.
- Sequence level drift is reported per sequence: summed delta (the
  log of the sequence level ratio), mean delta, mean absolute delta,
  and the sequence clipping fraction. The summary names the worst
  sequences by mean absolute delta and the share of sequences whose
  mean absolute delta exceeds the drift bound, so one long drifted
  completion cannot hide inside a healthy token average, and a
  healthy average built from half the sequences shifted up and half
  shifted down does not read as agreement.
- Stale policy detection compares rollout version and step against
  the trainer version and step. A version mismatch, or a step lag
  beyond the allowed bound, fails the claim however small the
  logprob gap looks, because a small gap on old data is still old
  data. Missing version or step on either side reads ``unknown``:
  freshness that is not recorded cannot be proven from logprobs.
- Temperature and top-p mismatch flags compare the sampling config
  the rollout used against the config the trainer assumes, per
  sequence. A mismatch fails the claim, because ratios built under
  the wrong sampling distribution are wrong even when every logprob
  was copied faithfully. Missing config on either side reads
  ``unknown`` for the same reason as missing versions.
- Thin evidence reads ``unknown``: too few sequences or too few
  tokens to speak for a rollout batch. A handful of agreeing tokens
  is not an aligned pipeline.

Verdicts: ``aligned`` when every bound holds on enough evidence with
versions and sampling config recorded and matching; ``mismatched``
when any bound breaks, a version or step lag fails, or sampling
config disagrees; ``unknown`` on thin evidence or missing provenance.

Limits, stated plainly: the audit sees sampled token logprobs only,
so it cannot recover the full distribution, prove which engine is
right when they disagree, or detect a fault that corrupts both
logprob streams identically. KL numbers are sampled token estimates,
not vocabulary level divergences. Temperature and top-p are compared
as recorded config, not inferred from logprobs, because sampled
logprobs do not identify the sampler settings that produced them.
Thresholds are the caller claim about how much numeric disagreement
their stack tolerates; the defaults are starting points, not physics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

__all__ = [
    "LogprobMismatchSummary",
    "LogprobMismatchThresholds",
    "RolloutSequence",
    "SequenceDrift",
    "audit_logprob_mismatch",
    "clipping_fraction",
    "kl_estimates",
    "logprob_mismatch_markdown",
    "sequence_drift",
    "tokens_needed_for_delta_tolerance",
]

VERDICTS = ("aligned", "mismatched", "unknown")


def _check_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_optional_step(name: str, value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int or None, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} cannot be negative, got {value}")
    return value


def _check_optional_version(name: str, value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string or None")
    return value


def _check_temperature(name: str, value: Any) -> Optional[float]:
    if value is None:
        return None
    number = _check_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _check_top_p(name: str, value: Any) -> Optional[float]:
    if value is None:
        return None
    number = _check_number(name, value)
    if not 0 < number <= 1:
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    return number


def _check_logprobs(name: str, values: Any) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of numbers")
    out = tuple(_check_number(name, value) for value in values)
    if not out:
        raise ValueError(f"{name} must be non-empty")
    for value in out:
        if value > 0:
            raise ValueError(
                f"{name} entries are log probabilities and cannot "
                f"exceed 0, got {value!r}")
    return out


@dataclass(frozen=True)
class RolloutSequence:
    """One sampled completion with paired per token logprobs.

    ``rollout_logprobs`` are the log probabilities the inference
    engine reported for the sampled tokens. ``trainer_logprobs`` are
    the trainer recomputed log probabilities for the same tokens in
    the same order. ``policy_version`` and ``policy_step`` identify
    the weights that produced the rollout. ``temperature`` and
    ``top_p`` are the sampling settings the rollout actually used.
    ``slice`` names the traffic slice (a task family, a prompt
    source); the default is the whole stream.
    """

    sequence_id: str
    rollout_logprobs: tuple[float, ...]
    trainer_logprobs: tuple[float, ...]
    policy_version: Optional[str] = None
    policy_step: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    slice: str = "all"

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id:
            raise ValueError("sequence_id must be a non-empty string")
        if not isinstance(self.slice, str) or not self.slice:
            raise ValueError("slice must be a non-empty string")
        rollout = _check_logprobs("rollout_logprobs", self.rollout_logprobs)
        trainer = _check_logprobs("trainer_logprobs", self.trainer_logprobs)
        if len(rollout) != len(trainer):
            raise ValueError(
                "rollout_logprobs and trainer_logprobs must cover the "
                f"same tokens, got {len(rollout)} and {len(trainer)}")
        object.__setattr__(self, "rollout_logprobs", rollout)
        object.__setattr__(self, "trainer_logprobs", trainer)
        object.__setattr__(
            self, "policy_version",
            _check_optional_version("policy_version", self.policy_version))
        object.__setattr__(
            self, "policy_step",
            _check_optional_step("policy_step", self.policy_step))
        object.__setattr__(
            self, "temperature",
            _check_temperature("temperature", self.temperature))
        object.__setattr__(
            self, "top_p", _check_top_p("top_p", self.top_p))

    @property
    def tokens(self) -> int:
        return len(self.rollout_logprobs)

    @property
    def deltas(self) -> tuple[float, ...]:
        """Trainer minus rollout logprob, per sampled token."""
        return tuple(
            trainer - rollout
            for rollout, trainer in zip(
                self.rollout_logprobs, self.trainer_logprobs))


@dataclass(frozen=True)
class LogprobMismatchThresholds:
    """Bounds for calling rollout and trainer logprobs aligned.

    ``max_mean_abs_delta`` and ``max_p95_abs_delta`` cap typical and
    tail per token disagreement. ``max_abs_mean_delta`` caps the
    signed mean, which catches a systematic shift that symmetric
    noise would not produce. ``max_mean_kl_k3`` caps the sampled
    token KL estimate. ``clip_epsilon`` is the ratio band half width
    and ``max_clipping_fraction`` caps the share of tokens outside
    it. ``max_sequence_mean_abs_delta`` is the per sequence drift
    bound and ``max_drifted_sequence_fraction`` caps how many
    sequences may cross it. ``max_step_lag`` is how many trainer
    steps a rollout may trail. ``config_tolerance`` is how far
    temperature or top-p may differ before it counts as a mismatch.
    ``min_sequences`` and ``min_tokens`` are the evidence floors.
    """

    max_mean_abs_delta: float = 0.02
    max_p95_abs_delta: float = 0.05
    max_abs_mean_delta: float = 0.01
    max_mean_kl_k3: float = 0.005
    clip_epsilon: float = 0.2
    max_clipping_fraction: float = 0.01
    max_sequence_mean_abs_delta: float = 0.05
    max_drifted_sequence_fraction: float = 0.05
    max_step_lag: int = 1
    config_tolerance: float = 1e-6
    min_sequences: int = 8
    min_tokens: int = 256

    def __post_init__(self) -> None:
        for name in ("max_mean_abs_delta", "max_p95_abs_delta",
                     "max_abs_mean_delta", "max_mean_kl_k3",
                     "max_sequence_mean_abs_delta", "config_tolerance"):
            value = _check_number(name, getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} cannot be negative")
            object.__setattr__(self, name, value)
        clip = _check_number("clip_epsilon", self.clip_epsilon)
        if not 0 < clip < 1:
            raise ValueError("clip_epsilon must be in (0, 1)")
        object.__setattr__(self, "clip_epsilon", clip)
        for name in ("max_clipping_fraction",
                     "max_drifted_sequence_fraction"):
            value = _check_number(name, getattr(self, name))
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
            object.__setattr__(self, name, value)
        lag = _check_optional_step("max_step_lag", self.max_step_lag)
        if lag is None:
            raise ValueError("max_step_lag must be an int")
        for name in ("min_sequences", "min_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int")
            if value < 1:
                raise ValueError(f"{name} must be at least 1")


@dataclass(frozen=True)
class SequenceDrift:
    """Drift of one sequence: summed delta is the log of the
    sequence level importance ratio."""

    sequence_id: str
    slice: str
    tokens: int
    summed_delta: float
    mean_delta: float
    mean_abs_delta: float
    max_abs_delta: float
    clipping_fraction: float
    policy_version: Optional[str]
    policy_step: Optional[int]
    step_lag: Optional[int]


@dataclass(frozen=True)
class LogprobMismatchSummary:
    name: str
    verdict: str
    sequences: int
    tokens: int
    mean_delta: float
    mean_abs_delta: float
    p95_abs_delta: float
    max_abs_delta: float
    mean_kl_k1: float
    mean_kl_k3: float
    max_kl_k3: float
    clipping_fraction: float
    clipping_above_fraction: float
    clipping_below_fraction: float
    drifted_sequence_fraction: float
    stale_sequences: int
    version_mismatch_sequences: int
    max_step_lag_observed: Optional[int]
    temperature_mismatch_sequences: int
    top_p_mismatch_sequences: int
    missing_provenance_sequences: int
    worst_sequences: tuple[SequenceDrift, ...]
    reasons: tuple[str, ...]


def _validate_sequences(
        sequences: Sequence[RolloutSequence]) -> list[RolloutSequence]:
    if isinstance(sequences, (str, bytes)) or not sequences:
        raise ValueError("sequences must be a non-empty sequence")
    rows = list(sequences)
    for row in rows:
        if not isinstance(row, RolloutSequence):
            raise ValueError("sequences must hold RolloutSequence rows")
    ids = [row.sequence_id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("sequence_id values must be unique")
    return rows


def kl_estimates(deltas: Sequence[float]) -> tuple[float, float, float]:
    """Sampled token KL estimates from paired logprob deltas.

    Returns ``(mean_k1, mean_k3, max_k3)`` where delta is trainer
    minus rollout logprob. k1 is the mean of ``-delta`` and can be
    negative on finite samples. k3 is the mean of ``exp(delta) - 1 -
    delta`` and is never negative per token. Both estimate KL from
    the behaviour distribution to the trainer distribution on sampled
    tokens; neither recovers the full vocabulary divergence.
    """
    values = [_check_number("deltas", delta) for delta in deltas]
    if not values:
        raise ValueError("deltas must be non-empty")
    k3 = [math.expm1(delta) - delta for delta in values]
    return (-sum(values) / len(values),
            sum(k3) / len(k3),
            max(k3))


def clipping_fraction(
        deltas: Sequence[float],
        clip_epsilon: float = 0.2) -> tuple[float, float, float]:
    """Share of tokens whose importance ratio leaves the clip band.

    Returns ``(outside, above, below)`` fractions for the band
    ``[1 - clip_epsilon, 1 + clip_epsilon]`` on ``exp(delta)``.
    """
    epsilon = _check_number("clip_epsilon", clip_epsilon)
    if not 0 < epsilon < 1:
        raise ValueError("clip_epsilon must be in (0, 1)")
    values = [_check_number("deltas", delta) for delta in deltas]
    if not values:
        raise ValueError("deltas must be non-empty")
    high = math.log1p(epsilon)
    low = math.log1p(-epsilon)
    above = sum(1 for delta in values if delta > high)
    below = sum(1 for delta in values if delta < low)
    total = len(values)
    return ((above + below) / total, above / total, below / total)


def sequence_drift(
        sequence: RolloutSequence,
        clip_epsilon: float = 0.2,
        trainer_step: Optional[int] = None) -> SequenceDrift:
    """Per sequence drift summary for one rollout sequence."""
    if not isinstance(sequence, RolloutSequence):
        raise ValueError("sequence must be a RolloutSequence")
    step = _check_optional_step("trainer_step", trainer_step)
    deltas = sequence.deltas
    outside, _, _ = clipping_fraction(deltas, clip_epsilon)
    lag = None
    if step is not None and sequence.policy_step is not None:
        lag = step - sequence.policy_step
    return SequenceDrift(
        sequence_id=sequence.sequence_id,
        slice=sequence.slice,
        tokens=sequence.tokens,
        summed_delta=sum(deltas),
        mean_delta=sum(deltas) / len(deltas),
        mean_abs_delta=sum(abs(d) for d in deltas) / len(deltas),
        max_abs_delta=max(abs(d) for d in deltas),
        clipping_fraction=outside,
        policy_version=sequence.policy_version,
        policy_step=sequence.policy_step,
        step_lag=lag)


def tokens_needed_for_delta_tolerance(
        delta_std: float, tolerance: float, z: float = 1.96) -> int:
    """Tokens needed to pin the mean delta within ``tolerance``.

    Normal approximation: ``ceil((z * delta_std / tolerance) ** 2)``.
    Tokens inside one sequence are correlated, so treat the result
    as a floor across sequences, not a guarantee within one.
    """
    std = _check_number("delta_std", delta_std)
    tol = _check_number("tolerance", tolerance)
    z_value = _check_number("z", z)
    if std < 0:
        raise ValueError("delta_std cannot be negative")
    if tol <= 0:
        raise ValueError("tolerance must be positive")
    if z_value <= 0:
        raise ValueError("z must be positive")
    if std == 0:
        return 1
    return max(1, math.ceil((z_value * std / tol) ** 2))


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("values must be non-empty")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = fraction * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[int(rank)]
    weight = rank - low
    return (sorted_values[low] * (1 - weight)
            + sorted_values[high] * weight)


def audit_logprob_mismatch(
        name: str,
        sequences: Sequence[RolloutSequence],
        trainer_policy_version: Optional[str] = None,
        trainer_policy_step: Optional[int] = None,
        assumed_temperature: Optional[float] = None,
        assumed_top_p: Optional[float] = None,
        thresholds: Optional[LogprobMismatchThresholds] = None,
) -> LogprobMismatchSummary:
    """Judge whether rollout and trainer logprobs are aligned.

    The trainer arguments state what the trainer believes it is
    training: the policy version and step its weights are at, and the
    temperature and top-p it assumes the rollouts were sampled with.
    Leave them ``None`` only when the run genuinely did not record
    them; the verdict then reads ``unknown`` rather than aligned.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    rows = _validate_sequences(sequences)
    bounds = thresholds or LogprobMismatchThresholds()
    if not isinstance(bounds, LogprobMismatchThresholds):
        raise ValueError(
            "thresholds must be a LogprobMismatchThresholds")
    trainer_version = _check_optional_version(
        "trainer_policy_version", trainer_policy_version)
    trainer_step = _check_optional_step(
        "trainer_policy_step", trainer_policy_step)
    assumed_temp = _check_temperature(
        "assumed_temperature", assumed_temperature)
    assumed_p = _check_top_p("assumed_top_p", assumed_top_p)

    deltas = [delta for row in rows for delta in row.deltas]
    tokens = len(deltas)
    mean_delta = sum(deltas) / tokens
    abs_deltas = sorted(abs(delta) for delta in deltas)
    mean_abs = sum(abs_deltas) / tokens
    p95_abs = _percentile(abs_deltas, 0.95)
    max_abs = abs_deltas[-1]
    mean_k1, mean_k3, max_k3 = kl_estimates(deltas)
    clip_out, clip_above, clip_below = clipping_fraction(
        deltas, bounds.clip_epsilon)

    drifts = [sequence_drift(row, bounds.clip_epsilon, trainer_step)
              for row in rows]
    drifted = sum(
        1 for drift in drifts
        if drift.mean_abs_delta > bounds.max_sequence_mean_abs_delta)
    drifted_fraction = drifted / len(rows)
    worst = tuple(sorted(
        drifts, key=lambda d: d.mean_abs_delta, reverse=True)[:5])

    stale = 0
    version_mismatch = 0
    temperature_mismatch = 0
    top_p_mismatch = 0
    missing_provenance = 0
    lags = []
    for row in rows:
        missing = (
            row.policy_version is None or row.policy_step is None
            or row.temperature is None or row.top_p is None
            or trainer_version is None or trainer_step is None
            or assumed_temp is None or assumed_p is None)
        if missing:
            missing_provenance += 1
        if (row.policy_version is not None
                and trainer_version is not None
                and row.policy_version != trainer_version):
            version_mismatch += 1
        if row.policy_step is not None and trainer_step is not None:
            lag = trainer_step - row.policy_step
            lags.append(lag)
            if lag > bounds.max_step_lag or lag < 0:
                stale += 1
        if (row.temperature is not None and assumed_temp is not None
                and abs(row.temperature - assumed_temp)
                > bounds.config_tolerance):
            temperature_mismatch += 1
        if (row.top_p is not None and assumed_p is not None
                and abs(row.top_p - assumed_p)
                > bounds.config_tolerance):
            top_p_mismatch += 1
    max_lag = max(lags) if lags else None

    failures: list[str] = []
    if mean_abs > bounds.max_mean_abs_delta:
        failures.append(
            f"mean absolute delta {mean_abs:.4f} exceeds bound "
            f"{bounds.max_mean_abs_delta:.4f}")
    if abs(mean_delta) > bounds.max_abs_mean_delta:
        failures.append(
            f"signed mean delta {mean_delta:+.4f} exceeds bound "
            f"{bounds.max_abs_mean_delta:.4f}, a systematic shift "
            "rather than symmetric numeric noise")
    if p95_abs > bounds.max_p95_abs_delta:
        failures.append(
            f"p95 absolute delta {p95_abs:.4f} exceeds bound "
            f"{bounds.max_p95_abs_delta:.4f}")
    if mean_k3 > bounds.max_mean_kl_k3:
        failures.append(
            f"mean sampled token KL estimate (k3) {mean_k3:.6f} "
            f"exceeds bound {bounds.max_mean_kl_k3:.6f}")
    if clip_out > bounds.max_clipping_fraction:
        failures.append(
            f"clipping fraction {clip_out:.4f} at epsilon "
            f"{bounds.clip_epsilon:g} exceeds bound "
            f"{bounds.max_clipping_fraction:.4f} "
            f"({clip_above:.4f} above the band, "
            f"{clip_below:.4f} below it)")
    if drifted_fraction > bounds.max_drifted_sequence_fraction:
        failures.append(
            f"{drifted} of {len(rows)} sequences drift past mean "
            f"absolute delta {bounds.max_sequence_mean_abs_delta:.4f} "
            f"(fraction {drifted_fraction:.4f} exceeds bound "
            f"{bounds.max_drifted_sequence_fraction:.4f}); worst is "
            f"{worst[0].sequence_id} at "
            f"{worst[0].mean_abs_delta:.4f}")
    if version_mismatch:
        failures.append(
            f"{version_mismatch} of {len(rows)} sequences carry a "
            "policy version different from the trainer version, "
            "stale rollout data")
    if stale:
        failures.append(
            f"{stale} of {len(rows)} sequences sit outside the "
            f"allowed step lag of {bounds.max_step_lag} "
            f"(largest lag {max_lag})")
    if temperature_mismatch:
        failures.append(
            f"{temperature_mismatch} of {len(rows)} sequences were "
            "sampled at a temperature different from the one the "
            "trainer assumes")
    if top_p_mismatch:
        failures.append(
            f"{top_p_mismatch} of {len(rows)} sequences were "
            "sampled at a top-p different from the one the trainer "
            "assumes")

    unknowns: list[str] = []
    if len(rows) < bounds.min_sequences:
        unknowns.append(
            f"only {len(rows)} sequences, below the evidence floor "
            f"of {bounds.min_sequences}")
    if tokens < bounds.min_tokens:
        unknowns.append(
            f"only {tokens} tokens, below the evidence floor of "
            f"{bounds.min_tokens}")
    if missing_provenance:
        unknowns.append(
            f"{missing_provenance} of {len(rows)} sequences lack "
            "recorded policy version, step, temperature, or top-p "
            "on one side, so freshness and sampling config cannot "
            "be proven")

    if failures:
        verdict = "mismatched"
        reasons = tuple(failures + unknowns)
    elif unknowns:
        verdict = "unknown"
        reasons = tuple(unknowns)
    else:
        verdict = "aligned"
        reasons = (
            f"mean absolute delta {mean_abs:.4f}, p95 "
            f"{p95_abs:.4f}, mean k3 KL estimate {mean_k3:.6f}, "
            f"clipping fraction {clip_out:.4f}, largest step lag "
            f"{max_lag}, versions and sampling config match on all "
            f"{len(rows)} sequences",)

    return LogprobMismatchSummary(
        name=name,
        verdict=verdict,
        sequences=len(rows),
        tokens=tokens,
        mean_delta=mean_delta,
        mean_abs_delta=mean_abs,
        p95_abs_delta=p95_abs,
        max_abs_delta=max_abs,
        mean_kl_k1=mean_k1,
        mean_kl_k3=mean_k3,
        max_kl_k3=max_k3,
        clipping_fraction=clip_out,
        clipping_above_fraction=clip_above,
        clipping_below_fraction=clip_below,
        drifted_sequence_fraction=drifted_fraction,
        stale_sequences=stale,
        version_mismatch_sequences=version_mismatch,
        max_step_lag_observed=max_lag,
        temperature_mismatch_sequences=temperature_mismatch,
        top_p_mismatch_sequences=top_p_mismatch,
        missing_provenance_sequences=missing_provenance,
        worst_sequences=worst,
        reasons=reasons)


def logprob_mismatch_markdown(summary: LogprobMismatchSummary) -> str:
    """Markdown table for one audit summary."""
    if not isinstance(summary, LogprobMismatchSummary):
        raise ValueError("summary must be a LogprobMismatchSummary")
    lines = [
        f"## Logprob mismatch audit: {summary.name}",
        "",
        f"Verdict: **{summary.verdict}** over {summary.sequences} "
        f"sequences and {summary.tokens} tokens.",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| mean delta | {summary.mean_delta:+.4f} |",
        f"| mean absolute delta | {summary.mean_abs_delta:.4f} |",
        f"| p95 absolute delta | {summary.p95_abs_delta:.4f} |",
        f"| max absolute delta | {summary.max_abs_delta:.4f} |",
        f"| mean KL estimate k1 | {summary.mean_kl_k1:.6f} |",
        f"| mean KL estimate k3 | {summary.mean_kl_k3:.6f} |",
        f"| max KL estimate k3 | {summary.max_kl_k3:.6f} |",
        f"| clipping fraction | {summary.clipping_fraction:.4f} |",
        f"| clipping above band | "
        f"{summary.clipping_above_fraction:.4f} |",
        f"| clipping below band | "
        f"{summary.clipping_below_fraction:.4f} |",
        f"| drifted sequence fraction | "
        f"{summary.drifted_sequence_fraction:.4f} |",
        f"| stale sequences | {summary.stale_sequences} |",
        f"| version mismatch sequences | "
        f"{summary.version_mismatch_sequences} |",
        f"| temperature mismatch sequences | "
        f"{summary.temperature_mismatch_sequences} |",
        f"| top-p mismatch sequences | "
        f"{summary.top_p_mismatch_sequences} |",
        "",
        "Worst sequences by mean absolute delta:",
        "",
        "| sequence | slice | tokens | summed delta | "
        "mean absolute delta | clipping fraction | step lag |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for drift in summary.worst_sequences:
        lag = "unknown" if drift.step_lag is None else str(drift.step_lag)
        lines.append(
            f"| {drift.sequence_id} | {drift.slice} | "
            f"{drift.tokens} | {drift.summed_delta:+.4f} | "
            f"{drift.mean_abs_delta:.4f} | "
            f"{drift.clipping_fraction:.4f} | {lag} |")
    lines.extend(["", "Reasons:", ""])
    lines.extend(f"- {reason}" for reason in summary.reasons)
    lines.append("")
    return "\n".join(lines)
