"""GRPO group-relative advantage audit for post-training runs.

Group Relative Policy Optimization samples several completions per
prompt, scores each with a reward, and turns the rewards inside one
group into advantages by centring on the group mean, usually also
dividing by the group standard deviation. The group is the baseline,
so the arithmetic inside the group is the training signal. A bug
there does not raise. The loss still falls, rewards still climb, and
the policy quietly learns from advantages nobody intended.

Each piece fails quietly. A degenerate group, where every completion
earns the same reward, has zero spread and no signal; code that
divides by a near zero standard deviation, or that keeps stale
advantages from an earlier step, invents a gradient from nothing. A
dropped completion changes the mean every survivor is judged
against. A duplicated completion votes twice in its own baseline.
Advantages computed with a sample standard deviation while the run
claims a population one rescale every update. A clip flag that
disagrees with the recorded importance ratio means the trust region
that was logged is not the one that was applied, and a KL penalty
that is not the declared coefficient times the recorded KL is a
different regulariser than the config states. Length bias is the
slow version: advantages that track completion length inside the
group teach verbosity whether or not the reward meant to.

This module audits the claim from caller supplied recorded groups.
Nothing here runs a model, a sampler, or a trainer.

- Each ``GRPOCompletion`` carries a completion id and a reward, and
  optionally the recorded advantage, completion length in tokens, the
  importance ratio against the behaviour policy, whether the ratio
  was clipped, the recorded KL estimate, the recorded KL penalty,
  and a content hash naming the completion text. Each ``GRPOGroup``
  carries a prompt id, its completions, and optionally the declared
  group size the sampler was asked for.
- Recorded advantages must match the declared normalisation
  recomputed from the recorded rewards: ``std`` divides the centred
  reward by the group standard deviation plus ``epsilon``, and
  ``mean_only`` keeps the centred reward as is, the variant several
  later recipes prefer because dividing by the spread upweights
  near degenerate groups. ``ddof`` states whether the standard
  deviation is the population (0) or sample (1) form. A degenerate
  group must record zero advantages under either normalisation.
- Group size must match the declared size when one is stated, since
  a short group is a different baseline. One content hash recorded
  with two different rewards inside a group is a scoring fault;
  exact duplicates are counted and reported, because they vote
  twice in the baseline, but they are not by themselves a fault.
- With a declared ``clip_range``, the recorded clip flag must agree
  with the recorded ratio: outside the range means clipped, inside
  means not. A ratio at or below zero is not a ratio. With a
  declared ``kl_coefficient``, a recorded KL penalty must equal the
  coefficient times the recorded KL.
- The degenerate group fraction and the within group correlation
  between completion length and recorded advantage are always
  reported and gated only when the caller sets a bound, because both
  are recipe claims, not arithmetic ones. Reward outliers, rewards
  at least two and a half group standard deviations from the group
  mean in a group of eight or more, are reported the same way.
- Thin evidence reads ``unknown``: too few informative groups
  (groups with nonzero reward spread, the unit of evidence, since a
  degenerate group tests no advantage arithmetic), no declared
  normalisation to recompute against, or recorded advantages missing
  while required. A proven fault reads ``unsound`` at any sample
  size; the floors only gate a clean verdict.

Verdicts: ``sound`` when every invariant holds on enough informative
groups with the needed artifacts recorded; ``unsound`` when any
invariant breaks; ``unknown`` on thin evidence or a missing
artifact.

Limits, stated plainly: the audit checks recorded groups, not the
trainer. Rewards that are wrong in the same way for every completion
in a group, a sampler that never explores the completions that
matter, advantages applied to the wrong tokens inside a completion,
and token level loss aggregation across completions of different
lengths all pass here. The recomputation assumes the recorded
rewards are the rewards the advantages were computed from, before
any reward shaping the caller did not record, and that ``epsilon``
sits in the denominator as declared. One step also says nothing
about whether the recipe converges or whether the reward measures
what the run claims.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional, Sequence

__all__ = [
    "GRPOCompletion",
    "GRPOGroup",
    "GRPOGroupSummary",
    "GRPOSummary",
    "GRPOThresholds",
    "audit_grpo",
    "group_advantages",
    "groups_needed_for_fault_tolerance",
    "grpo_markdown",
]

VERDICTS = ("sound", "unsound", "unknown")
NORMALISATIONS = ("std", "mean_only")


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
class GRPOCompletion:
    """One sampled completion in a recorded GRPO group.

    ``reward`` is the scalar the group baseline was computed from.
    ``advantage`` is the recorded advantage the trainer applied, or
    ``None`` where none was recorded. ``ratio`` is the importance
    ratio against the behaviour policy and ``clipped`` whether the
    trust region clip bound it. ``kl`` is the recorded KL estimate
    and ``kl_penalty`` the penalty actually subtracted. A
    ``content_hash`` names the completion text, so duplicates inside
    a group can be told from distinct samples.
    """

    completion_id: str
    reward: float
    advantage: Optional[float] = None
    length_tokens: Optional[int] = None
    ratio: Optional[float] = None
    clipped: Optional[bool] = None
    kl: Optional[float] = None
    kl_penalty: Optional[float] = None
    content_hash: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.completion_id, str) \
                or not self.completion_id:
            raise ValueError("completion_id must be a non-empty string")
        object.__setattr__(
            self, "reward", _check_number("reward", self.reward))
        for name in ("advantage", "ratio", "kl", "kl_penalty"):
            object.__setattr__(
                self, name,
                _check_optional_number(name, getattr(self, name)))
        if self.length_tokens is not None:
            if isinstance(self.length_tokens, bool) or not isinstance(
                    self.length_tokens, int):
                raise ValueError("length_tokens must be an int")
            if self.length_tokens < 0:
                raise ValueError("length_tokens must be at least 0")
        if self.clipped is not None and not isinstance(
                self.clipped, bool):
            raise ValueError("clipped must be a bool or None")
        if self.content_hash is not None and (
                not isinstance(self.content_hash, str)
                or not self.content_hash):
            raise ValueError(
                "content_hash must be a non-empty string or None")


@dataclass(frozen=True)
class GRPOGroup:
    """The completions sampled for one prompt in a recorded step.

    ``declared_group_size`` is the number of completions the sampler
    was asked for, when the caller can state it. A group that came
    back short was judged against a different baseline than the
    recipe declares.
    """

    prompt_id: str
    completions: tuple[GRPOCompletion, ...]
    declared_group_size: Optional[int] = None
    slice: str = "all"

    def __post_init__(self) -> None:
        if not isinstance(self.prompt_id, str) or not self.prompt_id:
            raise ValueError("prompt_id must be a non-empty string")
        if not isinstance(self.slice, str) or not self.slice:
            raise ValueError("slice must be a non-empty string")
        if isinstance(self.completions, (str, bytes)) or not isinstance(
                self.completions, Sequence):
            raise ValueError("completions must be a sequence")
        rows = tuple(self.completions)
        if not rows:
            raise ValueError("completions must be non-empty")
        for row in rows:
            if not isinstance(row, GRPOCompletion):
                raise ValueError(
                    "completions must hold GRPOCompletion rows")
        ids = [row.completion_id for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(
                "completion_id values must be unique within a group")
        object.__setattr__(self, "completions", rows)
        if self.declared_group_size is not None:
            _check_positive_int(
                "declared_group_size", self.declared_group_size)


@dataclass(frozen=True)
class GRPOThresholds:
    """Bounds for calling recorded GRPO groups sound.

    ``max_degenerate_fraction`` and ``max_abs_length_correlation``
    are unset by default, so both are reported but not gated unless
    the caller claims them. ``min_informative_groups`` is the
    evidence floor for a clean verdict; informative groups, those
    with nonzero reward spread, are the unit of evidence, since a
    degenerate group exercises no advantage arithmetic.
    ``advantage_tolerance`` absorbs float32 recording of advantages
    and KL penalties.
    """

    max_degenerate_fraction: Optional[float] = None
    max_abs_length_correlation: Optional[float] = None
    min_informative_groups: int = 16
    advantage_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        for name in ("max_degenerate_fraction",
                     "max_abs_length_correlation"):
            value = getattr(self, name)
            if value is not None:
                number = _check_number(name, value)
                if not 0 <= number <= 1:
                    raise ValueError(
                        f"{name} must be in [0, 1], got {value!r}")
                object.__setattr__(self, name, number)
        _check_positive_int(
            "min_informative_groups", self.min_informative_groups)
        tolerance = _check_number(
            "advantage_tolerance", self.advantage_tolerance)
        if tolerance < 0:
            raise ValueError("advantage_tolerance must be at least 0")
        object.__setattr__(self, "advantage_tolerance", tolerance)


@dataclass(frozen=True)
class GRPOGroupSummary:
    """Accounting for one recorded GRPO group."""

    prompt_id: str
    slice: str
    completions: int
    declared_group_size: Optional[int]
    mean_reward: float
    reward_std: float
    degenerate: bool
    advantage_mismatches: int
    max_advantage_error: float
    duplicate_completions: int
    duplicate_reward_conflicts: int
    size_mismatch: bool

    @property
    def faults(self) -> int:
        return (self.advantage_mismatches
                + self.duplicate_reward_conflicts
                + (1 if self.size_mismatch else 0))


@dataclass(frozen=True)
class GRPOSummary:
    name: str
    verdict: str
    normalisation: Optional[str]
    groups: int
    completions: int
    informative_groups: int
    degenerate_groups: int
    degenerate_fraction: float
    singleton_groups: int
    min_group_size: int
    max_group_size: int
    mean_group_size: float
    missing_advantages: int
    advantage_mismatches: int
    max_advantage_error: float
    degenerate_nonzero_advantages: int
    group_size_mismatches: int
    duplicate_completions: int
    duplicate_reward_conflicts: int
    invalid_ratios: int
    clip_flag_mismatches: int
    kl_penalty_mismatches: int
    max_kl_penalty_error: float
    reward_outliers: int
    length_advantage_correlation: Optional[float]
    groups_with_faults: int
    worst_groups: tuple[GRPOGroupSummary, ...]
    reasons: tuple[str, ...]


def group_advantages(
        rewards: Sequence[float],
        normalisation: str = "std",
        ddof: int = 0,
        epsilon: float = 1e-4,
) -> tuple[float, ...]:
    """Advantages one group of rewards produces under a recipe.

    ``std`` centres each reward on the group mean and divides by the
    group standard deviation plus ``epsilon``. ``mean_only`` centres
    and stops. A group with no reward spread has no signal under
    either recipe and returns zeros, never a division by a near zero
    spread.
    """
    if normalisation not in NORMALISATIONS:
        raise ValueError(
            f"normalisation must be one of {NORMALISATIONS}, "
            f"got {normalisation!r}")
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof!r}")
    eps = _check_number("epsilon", epsilon)
    if eps < 0:
        raise ValueError("epsilon must be at least 0")
    values = [_check_number("reward", value) for value in rewards]
    if not values:
        raise ValueError("rewards must be non-empty")
    mean = sum(values) / len(values)
    centred = [value - mean for value in values]
    if normalisation == "mean_only":
        return tuple(centred)
    if len(values) - ddof <= 0:
        return tuple(0.0 for _ in values)
    variance = sum(value * value for value in centred) / (
        len(values) - ddof)
    std = math.sqrt(variance)
    if std == 0.0:
        return tuple(0.0 for _ in values)
    return tuple(value / (std + eps) for value in centred)


def groups_needed_for_fault_tolerance(
        tolerance: float, confidence: float = 0.95) -> int:
    """Informative groups to inspect with zero faults to bound the
    fault rate.

    With no faults in ``n`` independent informative groups, the fault
    rate is below ``tolerance`` at the stated confidence when
    ``(1 - tolerance) ** n <= 1 - confidence``. Groups inside one
    step share a sampler and a reward model, so treat the result as
    a floor across steps, not a guarantee within one.
    """
    for name, value in (("tolerance", tolerance),
                        ("confidence", confidence)):
        number = _check_number(name, value)
        if not 0 < number < 1:
            raise ValueError(
                f"{name} must be in (0, 1), got {value!r}")
    return math.ceil(
        math.log(1.0 - confidence) / math.log(1.0 - tolerance))


def audit_grpo(
        name: str,
        groups: Sequence[GRPOGroup],
        normalisation: Optional[str] = "std",
        ddof: int = 0,
        epsilon: float = 1e-4,
        clip_range: Optional[tuple[float, float]] = None,
        kl_coefficient: Optional[float] = None,
        require_advantages: bool = True,
        thresholds: Optional[GRPOThresholds] = None,
) -> GRPOSummary:
    """Audit whether recorded GRPO groups carry the declared signal.

    ``normalisation`` states the recipe the recorded advantages are
    recomputed against; leaving it unset reads ``unknown`` on
    otherwise clean groups, because advantages cannot be checked
    against a recipe nobody stated. ``clip_range`` and
    ``kl_coefficient`` scope their checks the same way: unset means
    the clip flags and KL penalties are reported through the fault
    counts only where they can be judged, and the clean reason says
    what was not claimed. ``require_advantages=False`` scopes the
    verdict to group structure alone for callers who record rewards
    but not advantages.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    if normalisation is not None and normalisation not in NORMALISATIONS:
        raise ValueError(
            f"normalisation must be one of {NORMALISATIONS} or None, "
            f"got {normalisation!r}")
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof!r}")
    eps = _check_number("epsilon", epsilon)
    if eps < 0:
        raise ValueError("epsilon must be at least 0")
    clip_low = clip_high = None
    if clip_range is not None:
        if not isinstance(clip_range, Sequence) or isinstance(
                clip_range, (str, bytes)) or len(clip_range) != 2:
            raise ValueError("clip_range must be a (low, high) pair")
        clip_low = _check_number("clip_range low", clip_range[0])
        clip_high = _check_number("clip_range high", clip_range[1])
        if not 0 < clip_low <= 1 <= clip_high:
            raise ValueError(
                "clip_range must satisfy 0 < low <= 1 <= high, got "
                f"{clip_range!r}")
    kl_coef = _check_optional_number("kl_coefficient", kl_coefficient)
    if kl_coef is not None and kl_coef < 0:
        raise ValueError("kl_coefficient must be at least 0")
    if isinstance(groups, (str, bytes)) or not groups:
        raise ValueError("groups must be a non-empty sequence")
    rows = list(groups)
    for row in rows:
        if not isinstance(row, GRPOGroup):
            raise ValueError("groups must hold GRPOGroup rows")
    ids = [row.prompt_id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("prompt_id values must be unique")
    bounds = thresholds if thresholds is not None else GRPOThresholds()
    if not isinstance(bounds, GRPOThresholds):
        raise ValueError("thresholds must be a GRPOThresholds")
    tolerance = bounds.advantage_tolerance

    per_group: list[GRPOGroupSummary] = []
    completions = 0
    informative = 0
    degenerate = 0
    singletons = 0
    missing_advantages = 0
    advantage_mismatches = 0
    max_advantage_error = 0.0
    degenerate_nonzero = 0
    size_mismatches = 0
    duplicates = 0
    duplicate_conflicts = 0
    invalid_ratios = 0
    clip_mismatches = 0
    kl_mismatches = 0
    max_kl_error = 0.0
    outliers = 0
    length_pairs: list[tuple[float, float]] = []

    for group in rows:
        members = group.completions
        size = len(members)
        completions += size
        if size == 1:
            singletons += 1
        rewards = [member.reward for member in members]
        mean = sum(rewards) / size
        variance = sum((value - mean) ** 2 for value in rewards) / size
        std = math.sqrt(variance)
        is_degenerate = std == 0.0
        if is_degenerate:
            degenerate += 1
        else:
            informative += 1
        if size >= 8 and std > 0:
            outliers += sum(
                1 for value in rewards
                if abs(value - mean) >= 2.5 * std)
        expected = None
        if normalisation is not None:
            expected = group_advantages(
                rewards, normalisation, ddof=ddof, epsilon=eps)
        group_mismatches = 0
        group_max_error = 0.0
        lengths = [member.length_tokens for member in members]
        advantages = [member.advantage for member in members]
        if all(value is not None for value in lengths) and all(
                value is not None for value in advantages) and size > 1:
            mean_length = sum(lengths) / size
            mean_advantage = sum(advantages) / size
            length_pairs.extend(
                (length - mean_length, advantage - mean_advantage)
                for length, advantage in zip(lengths, advantages))
        for index, member in enumerate(members):
            if member.advantage is None:
                missing_advantages += 1
            else:
                if is_degenerate and abs(member.advantage) > tolerance:
                    degenerate_nonzero += 1
                if expected is not None:
                    error = abs(member.advantage - expected[index])
                    group_max_error = max(group_max_error, error)
                    if error > tolerance:
                        group_mismatches += 1
            if member.ratio is not None:
                if member.ratio <= 0:
                    invalid_ratios += 1
                elif clip_low is not None and member.clipped is not None:
                    outside = member.ratio < clip_low or \
                        member.ratio > clip_high
                    if outside != member.clipped:
                        clip_mismatches += 1
            if kl_coef is not None and member.kl is not None and \
                    member.kl_penalty is not None:
                error = abs(member.kl_penalty - kl_coef * member.kl)
                max_kl_error = max(max_kl_error, error)
                if error > tolerance:
                    kl_mismatches += 1
        advantage_mismatches += group_mismatches
        max_advantage_error = max(max_advantage_error, group_max_error)
        hashes = [member.content_hash for member in members
                  if member.content_hash is not None]
        group_duplicates = len(hashes) - len(set(hashes))
        duplicates += group_duplicates
        rewards_by_hash: dict[str, set[float]] = {}
        for member in members:
            if member.content_hash is not None:
                rewards_by_hash.setdefault(
                    member.content_hash, set()).add(member.reward)
        group_conflicts = sum(
            1 for values in rewards_by_hash.values() if len(values) > 1)
        duplicate_conflicts += group_conflicts
        size_mismatch = group.declared_group_size is not None and \
            group.declared_group_size != size
        if size_mismatch:
            size_mismatches += 1
        per_group.append(GRPOGroupSummary(
            prompt_id=group.prompt_id,
            slice=group.slice,
            completions=size,
            declared_group_size=group.declared_group_size,
            mean_reward=mean,
            reward_std=std,
            degenerate=is_degenerate,
            advantage_mismatches=group_mismatches,
            max_advantage_error=group_max_error,
            duplicate_completions=group_duplicates,
            duplicate_reward_conflicts=group_conflicts,
            size_mismatch=size_mismatch))

    correlation = None
    if len(length_pairs) >= 8:
        numerator = sum(x * y for x, y in length_pairs)
        denom = math.sqrt(
            sum(x * x for x, _ in length_pairs)
            * sum(y * y for _, y in length_pairs))
        if denom > 0:
            correlation = numerator / denom

    degenerate_fraction = degenerate / len(rows)
    faults = (
        advantage_mismatches + size_mismatches + duplicate_conflicts
        + invalid_ratios + clip_mismatches + kl_mismatches)
    gated_failures: list[str] = []
    if bounds.max_degenerate_fraction is not None and \
            degenerate_fraction > bounds.max_degenerate_fraction:
        gated_failures.append(
            f"degenerate group fraction {degenerate_fraction:.4f} "
            f"exceeds the claimed bound "
            f"{bounds.max_degenerate_fraction:.4f}")
    if bounds.max_abs_length_correlation is not None and \
            correlation is not None and \
            abs(correlation) > bounds.max_abs_length_correlation:
        gated_failures.append(
            f"within group length advantage correlation "
            f"{correlation:.4f} exceeds the claimed bound "
            f"{bounds.max_abs_length_correlation:.4f}")

    reasons: list[str] = []
    if advantage_mismatches:
        reasons.append(
            f"{advantage_mismatches} recorded "
            f"{_plural(advantage_mismatches, 'advantage', 'advantages')} "
            f"disagreeing with the declared {normalisation} "
            f"normalisation recomputed from the recorded rewards, "
            f"largest error {max_advantage_error:.4f}")
    if degenerate_nonzero:
        reasons.append(
            f"{degenerate_nonzero} nonzero "
            f"{_plural(degenerate_nonzero, 'advantage', 'advantages')} "
            f"recorded inside degenerate groups with no reward "
            f"spread, where the signal is zero by construction")
    if size_mismatches:
        reasons.append(
            f"{size_mismatches} "
            f"{_plural(size_mismatches, 'group', 'groups')} came back "
            f"at a size other than the declared group size, so the "
            f"baseline was not the declared one")
    if duplicate_conflicts:
        reasons.append(
            f"{duplicate_conflicts} content "
            f"{_plural(duplicate_conflicts, 'hash', 'hashes')} "
            f"recorded with two different rewards inside one group")
    if invalid_ratios:
        reasons.append(
            f"{invalid_ratios} importance "
            f"{_plural(invalid_ratios, 'ratio', 'ratios')} at or "
            f"below zero")
    if clip_mismatches:
        reasons.append(
            f"{clip_mismatches} clip "
            f"{_plural(clip_mismatches, 'flag', 'flags')} disagreeing "
            f"with the recorded ratio at the declared clip range")
    if kl_mismatches:
        reasons.append(
            f"{kl_mismatches} recorded KL "
            f"{_plural(kl_mismatches, 'penalty', 'penalties')} "
            f"disagreeing with the declared coefficient times the "
            f"recorded KL, largest error {max_kl_error:.4f}")
    reasons.extend(gated_failures)

    unknown_reasons: list[str] = []
    if normalisation is None:
        unknown_reasons.append(
            "no normalisation declared, so recorded advantages "
            "cannot be recomputed against a stated recipe")
    if require_advantages and missing_advantages:
        unknown_reasons.append(
            f"{missing_advantages} completions carry no recorded "
            f"advantage, so the applied signal cannot be checked")
    if informative < bounds.min_informative_groups:
        unknown_reasons.append(
            f"only {informative} informative "
            f"{_plural(informative, 'group', 'groups')} with nonzero "
            f"reward spread, below the floor of "
            f"{bounds.min_informative_groups} for a clean verdict")

    if faults or gated_failures:
        verdict = "unsound"
    elif unknown_reasons:
        verdict = "unknown"
        reasons.extend(unknown_reasons)
    else:
        verdict = "sound"
        scoped = []
        if clip_low is None:
            scoped.append("no clip range claimed")
        if kl_coef is None:
            scoped.append("no KL coefficient claimed")
        if not require_advantages:
            scoped.append("advantages not required")
        suffix = f" ({'; '.join(scoped)})" if scoped else ""
        reasons.append(
            f"recorded advantages match the declared {normalisation} "
            f"normalisation across {informative} informative groups, "
            f"degenerate fraction {degenerate_fraction:.4f}{suffix}")

    worst = tuple(sorted(
        (row for row in per_group if row.faults),
        key=lambda row: (-row.faults, row.prompt_id))[:5])
    sizes = [len(group.completions) for group in rows]
    return GRPOSummary(
        name=name,
        verdict=verdict,
        normalisation=normalisation,
        groups=len(rows),
        completions=completions,
        informative_groups=informative,
        degenerate_groups=degenerate,
        degenerate_fraction=degenerate_fraction,
        singleton_groups=singletons,
        min_group_size=min(sizes),
        max_group_size=max(sizes),
        mean_group_size=completions / len(rows),
        missing_advantages=missing_advantages,
        advantage_mismatches=advantage_mismatches,
        max_advantage_error=max_advantage_error,
        degenerate_nonzero_advantages=degenerate_nonzero,
        group_size_mismatches=size_mismatches,
        duplicate_completions=duplicates,
        duplicate_reward_conflicts=duplicate_conflicts,
        invalid_ratios=invalid_ratios,
        clip_flag_mismatches=clip_mismatches,
        kl_penalty_mismatches=kl_mismatches,
        max_kl_penalty_error=max_kl_error,
        reward_outliers=outliers,
        length_advantage_correlation=correlation,
        groups_with_faults=sum(1 for row in per_group if row.faults),
        worst_groups=worst,
        reasons=tuple(reasons))


def grpo_markdown(summary: GRPOSummary) -> str:
    """Render a GRPO audit summary as a markdown table."""
    correlation = (
        f"{summary.length_advantage_correlation:.4f}"
        if summary.length_advantage_correlation is not None
        else "not recorded")
    lines = [
        f"## GRPO audit: {summary.name}",
        "",
        f"Verdict: **{summary.verdict}**",
        "",
        "| measure | value |",
        "| --- | --- |",
        f"| groups | {summary.groups} |",
        f"| completions | {summary.completions} |",
        f"| informative groups | {summary.informative_groups} |",
        f"| degenerate groups | {summary.degenerate_groups} "
        f"({summary.degenerate_fraction:.4f}) |",
        f"| advantage mismatches | {summary.advantage_mismatches} |",
        f"| largest advantage error | "
        f"{summary.max_advantage_error:.4f} |",
        f"| group size mismatches | {summary.group_size_mismatches} |",
        f"| duplicate completions | {summary.duplicate_completions} |",
        f"| clip flag mismatches | {summary.clip_flag_mismatches} |",
        f"| KL penalty mismatches | {summary.kl_penalty_mismatches} |",
        f"| reward outliers | {summary.reward_outliers} |",
        f"| length advantage correlation | {correlation} |",
        "",
    ]
    for reason in summary.reasons:
        lines.append(f"- {reason}")
    return "\n".join(lines) + "\n"
