"""Loss reduction audit: the denominator is part of the objective.

Fine-tuning code rarely argues about the per token loss. It argues,
usually by accident, about the reduction. Dividing the summed token
loss by the number of supervised tokens weights every token equally.
Averaging per sequence means first weights every sequence equally, so
a token in a short completion carries many times the gradient of a
token in a long one. Averaging microbatch means during gradient
accumulation weights a microbatch with few supervised tokens the same
as a full one. Dividing by padded length keeps the relative token
weights and quietly shrinks the gradient scale. None of these is
wrong in isolation. Each one optimises a different objective, and the
failure is claiming one objective while the denominator implements
another, which matters most when sequence length correlates with the
slice that matters: short answers, one language, one task format.

This module audits that claim from caller supplied batches. Nothing
here trains a model.

- Each ``LossSequence`` carries its supervised token count (labels
  that are not masked), its summed token loss, an optional padded
  token count, and a slice name. Each ``LossBatch`` is one
  microbatch, so gradient accumulation is visible instead of assumed.
- Weights are exact rationals. For a declared objective (``token``
  or ``sequence``) and an implemented policy, the audit computes the
  exact per token and per sequence weight of every sequence, the
  total variation distance between the implemented and ideal sequence
  weight distributions, the ratio between the largest and smallest
  per token weights, the gradient scale (total token weight, which
  is 1 for a normalised reduction), and the weight share each slice
  receives against the share the declared objective promises it.
- When the caller reports the reduced loss the run actually logged,
  the audit recomputes the expected loss under every known policy
  and names which policies the reported number matches. A reported
  loss that matches a different policy than the one claimed is
  biased however clean the claimed weights look, and a reported loss
  matching no known policy reads ``unknown``, never unbiased.
- Thin evidence reads ``unknown``: too few sequences to speak for a
  length distribution, or every sequence the same supervised length,
  where the policies coincide and no reported number can tell them
  apart. A padded policy without padded counts also reads
  ``unknown``.

Limits, stated plainly: the audit judges weighting against the
declared objective, not whether that objective is the right one for
the task. Equal weight per sequence is a legitimate choice when each
example counts once, and it reads unbiased here when declared as
such. The weights describe one accumulation window; a length grouped
sampler can still skew which lengths share a step over time, and
that schedule is outside these batches. Summed token losses must
come from the same forward pass as the reported loss, or the policy
matching judges a different number than the one that ran.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Optional, Sequence, Union

__all__ = [
    "LossBatch",
    "LossReductionSummary",
    "LossReductionThresholds",
    "LossSequence",
    "POLICIES",
    "SequenceWeight",
    "SliceWeightSummary",
    "audit_loss_reduction",
    "expected_reduced_loss",
    "loss_reduction_markdown",
    "policy_weights",
    "weight_skew",
]

VERDICTS = ("unbiased", "biased", "unknown")
OBJECTIVES = ("token", "sequence")
POLICIES = (
    "token_mean",
    "sequence_mean",
    "microbatch_mean",
    "padded_token_mean",
    "sequence_sum_mean",
)

LossValue = Union[int, float, str, Fraction]


def _check_int(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def _to_fraction(name: str, value: Any) -> Fraction:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return Fraction(str(value))
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise ValueError(
                f"{name} must be a number, got {value!r}") from None
    raise ValueError(f"{name} must be a number, got {value!r}")


@dataclass(frozen=True)
class LossSequence:
    """One sequence in a fine-tuning batch.

    ``supervised_tokens`` counts labels that contribute to the loss.
    ``token_loss_sum`` is the summed per token loss over those
    labels, before any reduction. ``padded_tokens`` is the length
    the sequence occupies after padding, when the stack pads.
    ``slice`` names the traffic slice (a task, a language, a length
    band); the default is the whole stream.
    """

    sequence_id: str
    supervised_tokens: int
    token_loss_sum: LossValue
    padded_tokens: Optional[int] = None
    slice: str = "all"

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id:
            raise ValueError("sequence_id must be a non-empty string")
        if not isinstance(self.slice, str) or not self.slice:
            raise ValueError("slice must be a non-empty string")
        _check_int("supervised_tokens", self.supervised_tokens, 1)
        loss = _to_fraction("token_loss_sum", self.token_loss_sum)
        if loss < 0:
            raise ValueError("token_loss_sum cannot be negative")
        object.__setattr__(self, "token_loss_sum", loss)
        if self.padded_tokens is not None:
            _check_int("padded_tokens", self.padded_tokens, 1)
            if self.padded_tokens < self.supervised_tokens:
                raise ValueError(
                    "padded_tokens cannot be below supervised_tokens")


@dataclass(frozen=True)
class LossBatch:
    """One microbatch. ``reported_loss`` belongs on the audit call,
    not here, because the logged number usually covers the whole
    accumulation window rather than one microbatch."""

    batch_id: str
    sequences: tuple[LossSequence, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.batch_id, str) or not self.batch_id:
            raise ValueError("batch_id must be a non-empty string")
        if not isinstance(self.sequences, tuple) or not self.sequences:
            raise ValueError("sequences must be a non-empty tuple")
        for sequence in self.sequences:
            if not isinstance(sequence, LossSequence):
                raise ValueError("sequences must hold LossSequence rows")
        ids = [s.sequence_id for s in self.sequences]
        if len(set(ids)) != len(ids):
            raise ValueError("sequence_id values must be unique in a batch")


@dataclass(frozen=True)
class LossReductionThresholds:
    """Bounds for calling a reduction unbiased for its objective.

    ``max_weight_tv`` caps the total variation distance between the
    implemented and ideal sequence weight distributions.
    ``max_token_weight_ratio`` caps how much more gradient the most
    weighted token carries than the least weighted one, relative to
    the same ratio under the declared objective. ``scale_tolerance``
    caps how far the total token weight may sit from 1.
    ``min_sequences`` is the evidence floor. ``loss_rel_tolerance``
    is how close a reported loss must sit to a policy expectation,
    relative to that expectation, to count as matching it.
    """

    max_weight_tv: float = 0.02
    max_token_weight_ratio: float = 1.25
    scale_tolerance: float = 0.02
    min_sequences: int = 8
    loss_rel_tolerance: float = 1e-4

    def __post_init__(self) -> None:
        for name in ("max_weight_tv", "scale_tolerance",
                     "loss_rel_tolerance"):
            value = getattr(self, name)
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be a non-negative number")
        if (isinstance(self.max_token_weight_ratio, bool)
                or not isinstance(self.max_token_weight_ratio, (int, float))
                or not math.isfinite(self.max_token_weight_ratio)
                or self.max_token_weight_ratio < 1):
            raise ValueError("max_token_weight_ratio must be at least 1")
        _check_int("min_sequences", self.min_sequences, 1)


@dataclass(frozen=True)
class SequenceWeight:
    """Exact weights for one sequence under one policy."""

    batch_id: str
    sequence_id: str
    slice: str
    supervised_tokens: int
    sequence_weight: Fraction
    token_weight: Fraction
    ideal_sequence_weight: Fraction
    ideal_token_weight: Fraction

    @property
    def token_weight_ratio(self) -> Fraction:
        """Implemented per token weight over the ideal one."""
        return self.token_weight / self.ideal_token_weight


@dataclass(frozen=True)
class SliceWeightSummary:
    slice: str
    sequences: int
    supervised_tokens: int
    weight_share: float
    ideal_share: float

    @property
    def share_ratio(self) -> float:
        if self.ideal_share == 0:
            return math.inf if self.weight_share > 0 else 1.0
        return self.weight_share / self.ideal_share


@dataclass(frozen=True)
class LossReductionSummary:
    name: str
    verdict: str
    objective: str
    policy: str
    batches: int
    sequences: int
    supervised_tokens: int
    distinct_lengths: int
    weight_tv: float
    token_weight_ratio: float
    gradient_scale: float
    expected_loss: Optional[float]
    reported_loss: Optional[float]
    matching_policies: tuple[str, ...]
    weights: tuple[SequenceWeight, ...]
    slices: tuple[SliceWeightSummary, ...]
    reasons: tuple[str, ...]


def _flatten(
        batches: Sequence[LossBatch]) -> list[tuple[str, LossSequence]]:
    if isinstance(batches, (str, bytes)) or not batches:
        raise ValueError("batches must be a non-empty sequence")
    rows: list[tuple[str, LossSequence]] = []
    batch_ids = set()
    for batch in batches:
        if not isinstance(batch, LossBatch):
            raise ValueError("batches must hold LossBatch rows")
        if batch.batch_id in batch_ids:
            raise ValueError("batch_id values must be unique")
        batch_ids.add(batch.batch_id)
        rows.extend((batch.batch_id, s) for s in batch.sequences)
    return rows


def _check_policy(policy: str) -> None:
    if policy not in POLICIES:
        raise ValueError(
            f"policy must be one of {POLICIES}, got {policy!r}")


def _check_objective(objective: str) -> None:
    if objective not in OBJECTIVES:
        raise ValueError(
            f"objective must be one of {OBJECTIVES}, got {objective!r}")


def _token_weights(
        batches: Sequence[LossBatch],
        policy: str) -> Optional[list[Fraction]]:
    """Per token weight for each sequence, in flattened order.

    Returns ``None`` only for ``padded_token_mean`` when padded
    counts are missing, so callers can read that as unknown rather
    than guessing a denominator.
    """
    _check_policy(policy)
    rows = _flatten(batches)
    total_tokens = sum(s.supervised_tokens for _, s in rows)
    count = len(rows)
    if policy == "token_mean":
        return [Fraction(1, total_tokens)] * count
    if policy == "sequence_mean":
        return [Fraction(1, count * s.supervised_tokens)
                for _, s in rows]
    if policy == "sequence_sum_mean":
        return [Fraction(1, count)] * count
    if policy == "padded_token_mean":
        if any(s.padded_tokens is None for _, s in rows):
            return None
        total_padded = sum(s.padded_tokens or 0 for _, s in rows)
        return [Fraction(1, total_padded)] * count
    # microbatch_mean: equal mean of per microbatch token means.
    weights: list[Fraction] = []
    microbatches = len(batches)
    for batch in batches:
        batch_tokens = sum(s.supervised_tokens for s in batch.sequences)
        weights.extend(
            [Fraction(1, microbatches * batch_tokens)]
            * len(batch.sequences))
    return weights


def policy_weights(
        batches: Sequence[LossBatch], policy: str,
        objective: str = "token") -> tuple[SequenceWeight, ...]:
    """Exact per sequence and per token weights under ``policy``,
    next to the ideal weights for the declared ``objective``.

    Raises ``ValueError`` for a padded policy without padded counts;
    the audit entry point turns that case into ``unknown`` instead.
    """
    _check_objective(objective)
    rows = _flatten(batches)
    token_weights = _token_weights(batches, policy)
    if token_weights is None:
        raise ValueError(
            "padded_token_mean needs padded_tokens on every sequence")
    total_tokens = sum(s.supervised_tokens for _, s in rows)
    count = len(rows)
    out = []
    for (batch_id, sequence), token_weight in zip(rows, token_weights):
        if objective == "token":
            ideal_token = Fraction(1, total_tokens)
        else:
            ideal_token = Fraction(1, count * sequence.supervised_tokens)
        out.append(SequenceWeight(
            batch_id=batch_id,
            sequence_id=sequence.sequence_id,
            slice=sequence.slice,
            supervised_tokens=sequence.supervised_tokens,
            sequence_weight=token_weight * sequence.supervised_tokens,
            token_weight=token_weight,
            ideal_sequence_weight=ideal_token * sequence.supervised_tokens,
            ideal_token_weight=ideal_token))
    return tuple(out)


def expected_reduced_loss(
        batches: Sequence[LossBatch], policy: str) -> Optional[Fraction]:
    """Exact reduced loss the policy produces on these batches.

    ``None`` only for a padded policy without padded counts.
    """
    rows = _flatten(batches)
    token_weights = _token_weights(batches, policy)
    if token_weights is None:
        return None
    return sum(
        (weight * sequence.token_loss_sum
         for (_, sequence), weight in zip(rows, token_weights)),
        Fraction(0))


def weight_skew(weights: Sequence[SequenceWeight]) -> Fraction:
    """Total variation distance between the implemented and ideal
    sequence weight distributions, after normalising each to sum
    to 1 so a pure scale error does not read as skew."""
    if not weights:
        raise ValueError("weights must be non-empty")
    implemented_total = sum((w.sequence_weight for w in weights),
                            Fraction(0))
    ideal_total = sum((w.ideal_sequence_weight for w in weights),
                      Fraction(0))
    if implemented_total <= 0 or ideal_total <= 0:
        raise ValueError("weights must sum to a positive total")
    return sum(
        (abs(w.sequence_weight / implemented_total
             - w.ideal_sequence_weight / ideal_total)
         for w in weights), Fraction(0)) / 2


def audit_loss_reduction(
        name: str,
        batches: Sequence[LossBatch],
        objective: str = "token",
        policy: str = "token_mean",
        reported_loss: Optional[LossValue] = None,
        thresholds: Optional[LossReductionThresholds] = None,
) -> LossReductionSummary:
    """Judge whether ``policy`` implements the declared objective.

    Verdicts: ``unbiased`` when the exact weights sit inside the
    thresholds and, if a reported loss is supplied, it matches the
    claimed policy; ``biased`` when the weights skew past a bound,
    the gradient scale is off, or the reported loss matches a
    different policy; ``unknown`` on thin evidence, identical
    lengths, missing padded counts, or a reported loss matching no
    known policy.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    _check_objective(objective)
    _check_policy(policy)
    limits = thresholds or LossReductionThresholds()
    rows = _flatten(batches)
    total_tokens = sum(s.supervised_tokens for _, s in rows)
    distinct_lengths = len({s.supervised_tokens for _, s in rows})
    reported = None
    if reported_loss is not None:
        reported_fraction = _to_fraction("reported_loss", reported_loss)
        if reported_fraction < 0:
            raise ValueError("reported_loss cannot be negative")
        reported = reported_fraction

    reasons: list[str] = []
    unknown = False
    biased = False

    token_weights = _token_weights(batches, policy)
    if token_weights is None:
        weights: tuple[SequenceWeight, ...] = ()
        tv = Fraction(0)
        ratio = Fraction(1)
        scale = Fraction(0)
        unknown = True
        reasons.append(
            "padded_token_mean claimed without padded_tokens on every "
            "sequence, so the denominator cannot be checked")
    else:
        weights = policy_weights(batches, policy, objective)
        tv = weight_skew(weights)
        relative = [w.token_weight_ratio for w in weights]
        ratio = max(relative) / min(relative)
        scale = sum((w.sequence_weight for w in weights), Fraction(0))

    expected = expected_reduced_loss(batches, policy)

    matching: tuple[str, ...] = ()
    if reported is not None:
        matches = []
        for candidate in POLICIES:
            candidate_loss = expected_reduced_loss(batches, candidate)
            if candidate_loss is None:
                continue
            tolerance = Fraction(str(limits.loss_rel_tolerance)) * max(
                candidate_loss, Fraction(1, 10 ** 12))
            if abs(reported - candidate_loss) <= tolerance:
                matches.append(candidate)
        matching = tuple(matches)
        if policy not in matching and matching:
            biased = True
            reasons.append(
                f"reported loss {float(reported):.6f} matches "
                f"{', '.join(matching)} and not the claimed {policy}, "
                "so the run optimised a different reduction than "
                "the one declared")
        elif not matching:
            unknown = True
            reasons.append(
                f"reported loss {float(reported):.6f} matches no known "
                "policy on these batches, so the reduction that ran "
                "cannot be identified")

    if weights:
        if tv > Fraction(str(limits.max_weight_tv)):
            biased = True
            reasons.append(
                f"sequence weight skew {float(tv):.4f} exceeds the "
                f"{limits.max_weight_tv:.4f} bound for a {objective} "
                f"objective under {policy}")
        if ratio > Fraction(str(limits.max_token_weight_ratio)):
            biased = True
            reasons.append(
                f"the most weighted token carries {float(ratio):.2f} "
                "times the gradient of the least weighted one, past "
                f"the {limits.max_token_weight_ratio:.2f} bound "
                f"relative to a {objective} objective")
        if abs(scale - 1) > Fraction(str(limits.scale_tolerance)):
            biased = True
            reasons.append(
                f"gradient scale {float(scale):.4f} sits outside "
                f"{limits.scale_tolerance:.4f} of 1, so every step "
                "is scaled by the denominator rather than the "
                "objective")

    if len(rows) < limits.min_sequences:
        unknown = True
        reasons.append(
            f"{len(rows)} sequences is below the "
            f"{limits.min_sequences} sequence floor, too thin to "
            "speak for a length distribution")
    if distinct_lengths < 2:
        unknown = True
        reasons.append(
            "every sequence has the same supervised length, where "
            "the reduction policies coincide and no reported number "
            "can tell them apart")

    slices: list[SliceWeightSummary] = []
    if weights:
        implemented_total = sum((w.sequence_weight for w in weights),
                                Fraction(0))
        ideal_total = sum((w.ideal_sequence_weight for w in weights),
                          Fraction(0))
        by_slice: dict[str, list[SequenceWeight]] = {}
        for weight in weights:
            by_slice.setdefault(weight.slice, []).append(weight)
        for slice_name in sorted(by_slice):
            group = by_slice[slice_name]
            slices.append(SliceWeightSummary(
                slice=slice_name,
                sequences=len(group),
                supervised_tokens=sum(
                    w.supervised_tokens for w in group),
                weight_share=float(
                    sum((w.sequence_weight for w in group), Fraction(0))
                    / implemented_total),
                ideal_share=float(
                    sum((w.ideal_sequence_weight for w in group),
                        Fraction(0)) / ideal_total)))

    if biased:
        verdict = "biased"
    elif unknown:
        verdict = "unknown"
    else:
        verdict = "unbiased"
        reasons.append(
            f"{policy} weights match a {objective} objective on "
            f"{len(rows)} sequences and {total_tokens} supervised "
            "tokens within the declared bounds")

    return LossReductionSummary(
        name=name,
        verdict=verdict,
        objective=objective,
        policy=policy,
        batches=len(batches),
        sequences=len(rows),
        supervised_tokens=total_tokens,
        distinct_lengths=distinct_lengths,
        weight_tv=float(tv),
        token_weight_ratio=float(ratio),
        gradient_scale=float(scale),
        expected_loss=(None if expected is None else float(expected)),
        reported_loss=(None if reported is None else float(reported)),
        matching_policies=matching,
        weights=weights,
        slices=tuple(slices),
        reasons=tuple(reasons))


def loss_reduction_markdown(summary: LossReductionSummary) -> str:
    lines = [
        f"## Loss reduction audit: {summary.name}",
        "",
        f"Verdict: **{summary.verdict}** "
        f"(objective {summary.objective}, policy {summary.policy}, "
        f"{summary.sequences} sequences in {summary.batches} "
        f"microbatches, {summary.supervised_tokens} supervised "
        "tokens).",
        "",
        f"- Sequence weight skew (total variation): "
        f"{summary.weight_tv:.4f}",
        f"- Per token weight ratio, most over least: "
        f"{summary.token_weight_ratio:.2f}",
        f"- Gradient scale: {summary.gradient_scale:.4f}",
    ]
    if summary.expected_loss is not None:
        lines.append(
            f"- Expected reduced loss: {summary.expected_loss:.6f}")
    if summary.reported_loss is not None:
        lines.append(
            f"- Reported loss: {summary.reported_loss:.6f} "
            f"(matches: {', '.join(summary.matching_policies) or 'none'})")
    if summary.slices:
        lines.extend(["", "| Slice | Sequences | Tokens | Weight "
                      "share | Ideal share | Ratio |",
                      "| --- | --- | --- | --- | --- | --- |"])
        for slice_row in summary.slices:
            lines.append(
                f"| {slice_row.slice} | {slice_row.sequences} | "
                f"{slice_row.supervised_tokens} | "
                f"{slice_row.weight_share:.4f} | "
                f"{slice_row.ideal_share:.4f} | "
                f"{slice_row.share_ratio:.2f} |")
    lines.extend(["", "Reasons:"])
    lines.extend(f"- {reason}" for reason in summary.reasons)
    return "\n".join(lines) + "\n"
