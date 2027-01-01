"""DPO preference pair audit for post-training runs.

Direct Preference Optimization trains on pairs: for one prompt, a
chosen completion and a rejected completion. The loss is a logistic
function of one number, the margin, which is beta times the gap
between how much the policy moved toward the chosen completion
relative to a frozen reference model and how much it moved toward
the rejected one. SimPO drops the reference model and instead
compares length normalised average log probabilities, with a target
margin gamma subtracted. Either way the margin is the whole training
signal, and a bug in it does not raise. The loss still falls, the
reported accuracy still climbs, and the policy quietly learns from a
signal nobody declared.

Each piece fails quietly. A beta recorded in the config but not the
beta the margins were computed with rescales every update. Chosen and
rejected columns swapped in a data join flip the sign of the lesson
while the recorded margin, computed before the swap, still reads
positive. Sum log probabilities fed to a length normalised recipe
reward longer completions for their length alone, which is the bias
the normalisation exists to remove. A pair whose chosen and rejected
texts are identical carries no preference, yet differing recorded log
probabilities for the same text invent one. The same prompt and pair
of completions recorded twice with the labels reversed is two
contradictory lessons, and a positive log probability is not a log
probability at all. The slow pathologies are just as quiet: margins
that track the length gap teach verbosity, and a chosen implicit
reward that is usually negative means the policy is moving away from
the completions it was told to prefer, a known failure mode where
both likelihoods fall and the rejected one merely falls faster.

This module audits the claim from caller supplied recorded pairs.
Nothing here runs a model or a trainer.

- Each ``PreferencePair`` carries a pair id, a prompt id, and the
  policy log probabilities of the chosen and rejected completions,
  and optionally the reference log probabilities, the completion
  lengths in tokens, the recorded margin, loss, and implicit
  rewards, and content hashes naming the two texts. Log
  probabilities are sequence sums as recorded by the trainer; the
  length normalised recipe divides by the recorded lengths itself.
- Recorded margins must match the declared recipe recomputed from
  the recorded log probabilities. ``sigmoid`` is the reference based
  form, beta times the difference of policy minus reference log
  probability gaps. ``simpo`` is the reference free form, beta times
  the gap in average per token log probability, minus ``gamma``.
  A recorded loss must equal the logistic loss of the recomputed
  margin, with ``label_smoothing`` mixing in the flipped term as in
  conservative DPO. Under ``sigmoid``, a recorded implicit reward
  must equal beta times the policy minus reference gap for that
  completion. Under ``simpo`` there is no agreed split of the margin
  into per completion rewards, so recorded rewards are not checked
  and the clean verdict says so.
- A log probability above zero is impossible and counts as a fault
  at any sample size. Identical chosen and rejected hashes with
  differing recorded log probabilities are a scoring fault, since
  the same text under the same prompt has one log probability.
  Exact duplicate pairs are counted and reported, because they vote
  twice, but they are not by themselves a fault. The same prompt
  with the same two hashes and the labels reversed is a label
  conflict and is a fault.
- Margin accuracy, the fraction of pairs whose recomputed margin is
  positive, the correlation between the length gap and the margin,
  the identical pair fraction, and under ``sigmoid`` the fraction of
  pairs whose chosen implicit reward is negative are always
  reported and gated only when the caller claims a bound, because
  they are recipe claims, not arithmetic ones.
- Thin evidence reads ``unknown``: too few informative pairs (pairs
  that are not identical and carry the artifacts the declared recipe
  needs), no beta declared to recompute against, reference log
  probabilities or lengths missing for the declared recipe, or
  recorded margins and losses missing while required. A proven
  fault reads ``unsound`` at any sample size; the floors only gate
  a clean verdict.

Verdicts: ``sound`` when every invariant holds on enough informative
pairs with the needed artifacts recorded; ``unsound`` when any
invariant breaks; ``unknown`` on thin evidence or a missing
artifact.

Limits, stated plainly: the audit checks recorded pairs, not the
trainer and not the labels. A preference label that is simply wrong,
a chosen completion that is longer, more formal, or otherwise easier
to tell apart for reasons the run did not intend, prompt side
leakage into both completions, and log probabilities computed over
the prompt tokens as well as the completion all pass here as long as
the arithmetic is consistent. The recomputation assumes the recorded
log probabilities are the ones the margin was computed from, over
the same token span, and that lengths count completion tokens only.
One step also says nothing about whether the recipe converges or
whether the preferences measure what the run claims.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

__all__ = [
    "DPOPairSummary",
    "DPOSummary",
    "DPOThresholds",
    "PreferencePair",
    "audit_dpo",
    "dpo_markdown",
    "implicit_rewards",
    "pair_margin",
    "preference_loss",
    "preference_pairs_needed_for_fault_tolerance",
]

VERDICTS = ("sound", "unsound", "unknown")
LOSS_TYPES = ("sigmoid", "simpo")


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
class PreferencePair:
    """One recorded chosen and rejected pair for one prompt.

    ``chosen_policy_logp`` and ``rejected_policy_logp`` are the
    sequence sum log probabilities under the policy being trained.
    The reference fields are the same sums under the frozen
    reference model, or ``None`` where none was recorded, as in a
    reference free recipe. Lengths count completion tokens.
    ``recorded_margin``, ``recorded_loss``, and the recorded implicit
    rewards are what the trainer logged, or ``None`` where it logged
    none of them. Content hashes name the two completion texts, so
    identical and reversed pairs can be told from distinct ones.
    """

    pair_id: str
    prompt_id: str
    chosen_policy_logp: float
    rejected_policy_logp: float
    chosen_reference_logp: Optional[float] = None
    rejected_reference_logp: Optional[float] = None
    chosen_length_tokens: Optional[int] = None
    rejected_length_tokens: Optional[int] = None
    recorded_margin: Optional[float] = None
    recorded_loss: Optional[float] = None
    recorded_chosen_reward: Optional[float] = None
    recorded_rejected_reward: Optional[float] = None
    chosen_hash: Optional[str] = None
    rejected_hash: Optional[str] = None
    slice: str = "all"

    def __post_init__(self) -> None:
        for name in ("pair_id", "prompt_id", "slice"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        for name in (
                "chosen_policy_logp", "rejected_policy_logp",
                "chosen_reference_logp", "rejected_reference_logp",
                "recorded_margin", "recorded_loss",
                "recorded_chosen_reward", "recorded_rejected_reward"):
            object.__setattr__(
                self, name,
                _check_optional_number(name, getattr(self, name))
                if name not in ("chosen_policy_logp",
                                "rejected_policy_logp")
                else _check_number(name, getattr(self, name)))
        for name in ("chosen_length_tokens", "rejected_length_tokens"):
            value = getattr(self, name)
            if value is not None:
                _check_positive_int(name, value)
        for name in ("chosen_hash", "rejected_hash"):
            value = getattr(self, name)
            if value is not None and (
                    not isinstance(value, str) or not value):
                raise ValueError(
                    f"{name} must be a non-empty string or None")

    @property
    def identical(self) -> bool:
        return self.chosen_hash is not None and \
            self.chosen_hash == self.rejected_hash


@dataclass(frozen=True)
class DPOThresholds:
    """Bounds for calling recorded preference pairs sound.

    The gated bounds are unset by default, so accuracy, length
    correlation, identical fraction, and the chosen reward sign are
    reported but not gated unless the caller claims them.
    ``min_informative_pairs`` is the evidence floor for a clean
    verdict; informative pairs, those that are not identical and
    carry the artifacts the declared recipe needs, are the unit of
    evidence. ``margin_tolerance`` absorbs float32 recording of log
    probabilities, margins, losses, and rewards.
    """

    min_margin_accuracy: Optional[float] = None
    max_abs_length_correlation: Optional[float] = None
    max_identical_fraction: Optional[float] = None
    max_chosen_reward_negative_fraction: Optional[float] = None
    min_informative_pairs: int = 32
    margin_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        for name in (
                "min_margin_accuracy", "max_abs_length_correlation",
                "max_identical_fraction",
                "max_chosen_reward_negative_fraction"):
            value = getattr(self, name)
            if value is not None:
                number = _check_number(name, value)
                if not 0 <= number <= 1:
                    raise ValueError(
                        f"{name} must be in [0, 1], got {value!r}")
                object.__setattr__(self, name, number)
        _check_positive_int(
            "min_informative_pairs", self.min_informative_pairs)
        tolerance = _check_number(
            "margin_tolerance", self.margin_tolerance)
        if tolerance < 0:
            raise ValueError("margin_tolerance must be at least 0")
        object.__setattr__(self, "margin_tolerance", tolerance)


@dataclass(frozen=True)
class DPOPairSummary:
    """Accounting for one recorded preference pair."""

    pair_id: str
    prompt_id: str
    slice: str
    margin: Optional[float]
    loss: Optional[float]
    identical: bool
    margin_mismatch: bool
    loss_mismatch: bool
    reward_mismatches: int
    invalid_logps: int
    identical_logp_conflict: bool

    @property
    def faults(self) -> int:
        return (
            (1 if self.margin_mismatch else 0)
            + (1 if self.loss_mismatch else 0)
            + self.reward_mismatches
            + self.invalid_logps
            + (1 if self.identical_logp_conflict else 0))


@dataclass(frozen=True)
class DPOSummary:
    name: str
    verdict: str
    loss_type: str
    beta: Optional[float]
    pairs: int
    informative_pairs: int
    identical_pairs: int
    identical_fraction: float
    duplicate_pairs: int
    label_conflicts: int
    missing_reference_logps: int
    missing_lengths: int
    missing_recorded: int
    invalid_logps: int
    identical_logp_conflicts: int
    margin_mismatches: int
    max_margin_error: float
    loss_mismatches: int
    max_loss_error: float
    reward_mismatches: int
    max_reward_error: float
    margin_accuracy: Optional[float]
    mean_margin: Optional[float]
    mean_loss: Optional[float]
    chosen_reward_negative_fraction: Optional[float]
    chosen_longer_fraction: Optional[float]
    length_margin_correlation: Optional[float]
    pairs_with_faults: int
    worst_pairs: tuple[DPOPairSummary, ...]
    reasons: tuple[str, ...]


def _check_recipe(
        beta: Optional[float], loss_type: str,
        label_smoothing: float, gamma: float) -> tuple[
            Optional[float], float, float]:
    if loss_type not in LOSS_TYPES:
        raise ValueError(
            f"loss_type must be one of {LOSS_TYPES}, got {loss_type!r}")
    checked_beta = _check_optional_number("beta", beta)
    if checked_beta is not None and checked_beta <= 0:
        raise ValueError("beta must be above 0")
    smoothing = _check_number("label_smoothing", label_smoothing)
    if not 0 <= smoothing < 0.5:
        raise ValueError(
            f"label_smoothing must be in [0, 0.5), got "
            f"{label_smoothing!r}")
    checked_gamma = _check_number("gamma", gamma)
    if checked_gamma < 0:
        raise ValueError("gamma must be at least 0")
    if checked_gamma and loss_type != "simpo":
        raise ValueError(
            "gamma is the simpo target margin; a sigmoid recipe "
            "with a nonzero gamma is a different recipe than the "
            "one declared")
    return checked_beta, smoothing, checked_gamma


def implicit_rewards(
        pair: PreferencePair, beta: float) -> tuple[float, float]:
    """Chosen and rejected implicit rewards under the sigmoid recipe.

    Each is beta times the policy minus reference log probability
    gap for that completion. Their difference is the margin.
    """
    if not isinstance(pair, PreferencePair):
        raise ValueError("pair must be a PreferencePair")
    checked_beta, _, _ = _check_recipe(beta, "sigmoid", 0.0, 0.0)
    if pair.chosen_reference_logp is None or \
            pair.rejected_reference_logp is None:
        raise ValueError(
            "implicit rewards need reference log probabilities")
    return (
        checked_beta * (pair.chosen_policy_logp
                        - pair.chosen_reference_logp),
        checked_beta * (pair.rejected_policy_logp
                        - pair.rejected_reference_logp))


def pair_margin(
        pair: PreferencePair,
        beta: float,
        loss_type: str = "sigmoid",
        gamma: float = 0.0,
) -> float:
    """Margin one recorded pair produces under a declared recipe.

    ``sigmoid`` is beta times the difference of policy minus
    reference gaps. ``simpo`` is beta times the gap in average per
    token policy log probability, minus the target margin ``gamma``.
    """
    if not isinstance(pair, PreferencePair):
        raise ValueError("pair must be a PreferencePair")
    checked_beta, _, checked_gamma = _check_recipe(
        beta, loss_type, 0.0, gamma)
    if loss_type == "sigmoid":
        chosen, rejected = implicit_rewards(pair, checked_beta)
        return chosen - rejected
    if pair.chosen_length_tokens is None or \
            pair.rejected_length_tokens is None:
        raise ValueError(
            "a simpo margin needs completion lengths in tokens")
    return checked_beta * (
        pair.chosen_policy_logp / pair.chosen_length_tokens
        - pair.rejected_policy_logp / pair.rejected_length_tokens
    ) - checked_gamma


def preference_loss(
        margin: float, label_smoothing: float = 0.0) -> float:
    """Logistic preference loss of one margin.

    With ``label_smoothing`` above zero the flipped term is mixed
    in, as in conservative DPO, so a margin of zero still costs
    log 2 and a very large margin floors at the smoothing term
    rather than at zero.
    """
    value = _check_number("margin", margin)
    _, smoothing, _ = _check_recipe(1.0, "sigmoid", label_smoothing, 0.0)

    def softplus(x: float) -> float:
        if x > 30:
            return x
        if x < -30:
            return math.exp(x)
        return math.log1p(math.exp(x))

    return (1.0 - smoothing) * softplus(-value) \
        + smoothing * softplus(value)


def preference_pairs_needed_for_fault_tolerance(
        tolerance: float, confidence: float = 0.95) -> int:
    """Informative pairs to inspect with zero faults to bound the
    fault rate.

    With no faults in ``n`` independent informative pairs, the fault
    rate is below ``tolerance`` at the stated confidence when
    ``(1 - tolerance) ** n <= 1 - confidence``. Pairs inside one
    step share a data pipeline and a reference model, so treat the
    result as a floor across steps, not a guarantee within one.
    """
    for name, value in (("tolerance", tolerance),
                        ("confidence", confidence)):
        number = _check_number(name, value)
        if not 0 < number < 1:
            raise ValueError(
                f"{name} must be in (0, 1), got {value!r}")
    return math.ceil(
        math.log(1.0 - confidence) / math.log(1.0 - tolerance))


def audit_dpo(
        name: str,
        pairs: Sequence[PreferencePair],
        beta: Optional[float] = None,
        loss_type: str = "sigmoid",
        label_smoothing: float = 0.0,
        gamma: float = 0.0,
        require_recorded: bool = True,
        thresholds: Optional[DPOThresholds] = None,
) -> DPOSummary:
    """Audit whether recorded preference pairs carry the declared
    signal.

    ``beta`` states the recipe the recorded margins are recomputed
    against; leaving it unset reads ``unknown`` on otherwise clean
    pairs, because margins cannot be checked against a recipe nobody
    stated. ``require_recorded=False`` scopes the verdict to pair
    structure and the recomputed statistics alone for callers who
    record log probabilities but not margins or losses.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    checked_beta, smoothing, checked_gamma = _check_recipe(
        beta, loss_type, label_smoothing, gamma)
    if isinstance(pairs, (str, bytes)) or not pairs:
        raise ValueError("pairs must be a non-empty sequence")
    rows = list(pairs)
    for row in rows:
        if not isinstance(row, PreferencePair):
            raise ValueError("pairs must hold PreferencePair rows")
    ids = [row.pair_id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("pair_id values must be unique")
    bounds = thresholds if thresholds is not None else DPOThresholds()
    if not isinstance(bounds, DPOThresholds):
        raise ValueError("thresholds must be a DPOThresholds")
    tolerance = bounds.margin_tolerance

    per_pair: list[DPOPairSummary] = []
    informative = 0
    identical = 0
    missing_reference = 0
    missing_lengths = 0
    missing_recorded = 0
    invalid_logps = 0
    identical_conflicts = 0
    margin_mismatches = 0
    max_margin_error = 0.0
    loss_mismatches = 0
    max_loss_error = 0.0
    reward_mismatches = 0
    max_reward_error = 0.0
    margins: list[float] = []
    losses: list[float] = []
    chosen_rewards: list[float] = []
    length_pairs: list[tuple[float, float]] = []
    chosen_longer = 0
    length_known = 0
    recorded_rewards_under_simpo = 0

    for pair in rows:
        logps = [
            pair.chosen_policy_logp, pair.rejected_policy_logp,
            pair.chosen_reference_logp, pair.rejected_reference_logp]
        pair_invalid = sum(
            1 for value in logps
            if value is not None and value > tolerance)
        invalid_logps += pair_invalid
        if pair.identical:
            identical += 1
        identical_conflict = False
        if pair.identical:
            if abs(pair.chosen_policy_logp
                   - pair.rejected_policy_logp) > tolerance:
                identical_conflict = True
            if pair.chosen_reference_logp is not None and \
                    pair.rejected_reference_logp is not None and \
                    abs(pair.chosen_reference_logp
                        - pair.rejected_reference_logp) > tolerance:
                identical_conflict = True
            if identical_conflict:
                identical_conflicts += 1
        has_reference = pair.chosen_reference_logp is not None and \
            pair.rejected_reference_logp is not None
        has_lengths = pair.chosen_length_tokens is not None and \
            pair.rejected_length_tokens is not None
        if loss_type == "sigmoid" and not has_reference:
            missing_reference += 1
        if loss_type == "simpo" and not has_lengths:
            missing_lengths += 1
        artifacts_ready = has_reference if loss_type == "sigmoid" \
            else has_lengths
        if artifacts_ready and not pair.identical:
            informative += 1
        if pair.recorded_margin is None and pair.recorded_loss is None:
            missing_recorded += 1
        if has_lengths:
            length_known += 1
            if pair.chosen_length_tokens > pair.rejected_length_tokens:
                chosen_longer += 1

        margin = None
        loss = None
        margin_mismatch = False
        loss_mismatch = False
        pair_reward_mismatches = 0
        if checked_beta is not None and artifacts_ready:
            margin = pair_margin(
                pair, checked_beta, loss_type, checked_gamma)
            loss = preference_loss(margin, smoothing)
            margins.append(margin)
            losses.append(loss)
            if has_lengths:
                length_pairs.append((
                    float(pair.chosen_length_tokens
                          - pair.rejected_length_tokens), margin))
            if pair.recorded_margin is not None:
                error = abs(pair.recorded_margin - margin)
                max_margin_error = max(max_margin_error, error)
                if error > tolerance:
                    margin_mismatch = True
                    margin_mismatches += 1
            if pair.recorded_loss is not None:
                error = abs(pair.recorded_loss - loss)
                max_loss_error = max(max_loss_error, error)
                if error > tolerance:
                    loss_mismatch = True
                    loss_mismatches += 1
            if loss_type == "sigmoid":
                chosen_reward, rejected_reward = implicit_rewards(
                    pair, checked_beta)
                chosen_rewards.append(chosen_reward)
                for recorded, expected in (
                        (pair.recorded_chosen_reward, chosen_reward),
                        (pair.recorded_rejected_reward,
                         rejected_reward)):
                    if recorded is not None:
                        error = abs(recorded - expected)
                        max_reward_error = max(max_reward_error, error)
                        if error > tolerance:
                            pair_reward_mismatches += 1
                reward_mismatches += pair_reward_mismatches
            elif pair.recorded_chosen_reward is not None or \
                    pair.recorded_rejected_reward is not None:
                recorded_rewards_under_simpo += 1
        per_pair.append(DPOPairSummary(
            pair_id=pair.pair_id,
            prompt_id=pair.prompt_id,
            slice=pair.slice,
            margin=margin,
            loss=loss,
            identical=pair.identical,
            margin_mismatch=margin_mismatch,
            loss_mismatch=loss_mismatch,
            reward_mismatches=pair_reward_mismatches,
            invalid_logps=pair_invalid,
            identical_logp_conflict=identical_conflict))

    seen: dict[tuple[str, str, str], int] = {}
    for pair in rows:
        if pair.chosen_hash is not None and \
                pair.rejected_hash is not None:
            key = (pair.prompt_id, pair.chosen_hash, pair.rejected_hash)
            seen[key] = seen.get(key, 0) + 1
    duplicate_pairs = sum(count - 1 for count in seen.values())
    label_conflicts = 0
    counted: set[tuple[str, str, str]] = set()
    for (prompt_id, chosen_hash, rejected_hash) in seen:
        if chosen_hash == rejected_hash:
            continue
        reverse = (prompt_id, rejected_hash, chosen_hash)
        if reverse in seen and reverse not in counted:
            label_conflicts += 1
            counted.add((prompt_id, chosen_hash, rejected_hash))

    correlation = None
    if len(length_pairs) >= 8:
        mean_x = sum(x for x, _ in length_pairs) / len(length_pairs)
        mean_y = sum(y for _, y in length_pairs) / len(length_pairs)
        numerator = sum(
            (x - mean_x) * (y - mean_y) for x, y in length_pairs)
        denom = math.sqrt(
            sum((x - mean_x) ** 2 for x, _ in length_pairs)
            * sum((y - mean_y) ** 2 for _, y in length_pairs))
        if denom > 0:
            correlation = numerator / denom

    identical_fraction = identical / len(rows)
    margin_accuracy = (
        sum(1 for value in margins if value > 0) / len(margins)
        if margins else None)
    mean_margin = sum(margins) / len(margins) if margins else None
    mean_loss = sum(losses) / len(losses) if losses else None
    chosen_negative = (
        sum(1 for value in chosen_rewards if value < 0)
        / len(chosen_rewards) if chosen_rewards else None)
    chosen_longer_fraction = (
        chosen_longer / length_known if length_known else None)

    faults = (
        margin_mismatches + loss_mismatches + reward_mismatches
        + invalid_logps + identical_conflicts + label_conflicts)
    gated_failures: list[str] = []
    if bounds.min_margin_accuracy is not None and \
            margin_accuracy is not None and \
            margin_accuracy < bounds.min_margin_accuracy:
        gated_failures.append(
            f"margin accuracy {margin_accuracy:.4f} is below the "
            f"claimed bound {bounds.min_margin_accuracy:.4f}, so "
            f"the recomputed margin favours the rejected completion "
            f"more often than claimed")
    if bounds.max_abs_length_correlation is not None and \
            correlation is not None and \
            abs(correlation) > bounds.max_abs_length_correlation:
        gated_failures.append(
            f"length gap margin correlation {correlation:.4f} "
            f"exceeds the claimed bound "
            f"{bounds.max_abs_length_correlation:.4f}")
    if bounds.max_identical_fraction is not None and \
            identical_fraction > bounds.max_identical_fraction:
        gated_failures.append(
            f"identical pair fraction {identical_fraction:.4f} "
            f"exceeds the claimed bound "
            f"{bounds.max_identical_fraction:.4f}")
    if bounds.max_chosen_reward_negative_fraction is not None and \
            chosen_negative is not None and \
            chosen_negative > \
            bounds.max_chosen_reward_negative_fraction:
        gated_failures.append(
            f"chosen implicit reward is negative on "
            f"{chosen_negative:.4f} of pairs, above the claimed "
            f"bound "
            f"{bounds.max_chosen_reward_negative_fraction:.4f}, so "
            f"the policy is moving away from the chosen completions")

    reasons: list[str] = []
    if margin_mismatches:
        reasons.append(
            f"{margin_mismatches} recorded "
            f"{_plural(margin_mismatches, 'margin', 'margins')} "
            f"disagreeing with the declared {loss_type} recipe at "
            f"beta {checked_beta} recomputed from the recorded log "
            f"probabilities, largest error {max_margin_error:.4f}")
    if loss_mismatches:
        reasons.append(
            f"{loss_mismatches} recorded "
            f"{_plural(loss_mismatches, 'loss', 'losses')} "
            f"disagreeing with the logistic loss of the recomputed "
            f"margin, largest error {max_loss_error:.4f}")
    if reward_mismatches:
        reasons.append(
            f"{reward_mismatches} recorded implicit "
            f"{_plural(reward_mismatches, 'reward', 'rewards')} "
            f"disagreeing with beta times the policy minus "
            f"reference gap, largest error {max_reward_error:.4f}")
    if invalid_logps:
        reasons.append(
            f"{invalid_logps} recorded log "
            f"{_plural(invalid_logps, 'probability', 'probabilities')} "
            f"above zero, which no log probability can be")
    if identical_conflicts:
        reasons.append(
            f"{identical_conflicts} identical chosen and rejected "
            f"{_plural(identical_conflicts, 'pair', 'pairs')} "
            f"recorded with differing log probabilities for the "
            f"same text under the same prompt")
    if label_conflicts:
        reasons.append(
            f"{label_conflicts} prompt and completion "
            f"{_plural(label_conflicts, 'pairing', 'pairings')} "
            f"recorded with the chosen and rejected labels both "
            f"ways, which is two contradictory lessons")
    reasons.extend(gated_failures)

    unknown_reasons: list[str] = []
    if checked_beta is None:
        unknown_reasons.append(
            "no beta declared, so recorded margins cannot be "
            "recomputed against a stated recipe")
    if missing_reference:
        unknown_reasons.append(
            f"{missing_reference} pairs carry no reference log "
            f"probabilities, so the sigmoid margin cannot be "
            f"recomputed for them")
    if missing_lengths:
        unknown_reasons.append(
            f"{missing_lengths} pairs carry no completion lengths, "
            f"so the simpo length normalised margin cannot be "
            f"recomputed for them")
    if require_recorded and missing_recorded:
        unknown_reasons.append(
            f"{missing_recorded} pairs carry neither a recorded "
            f"margin nor a recorded loss, so the applied signal "
            f"cannot be checked")
    if informative < bounds.min_informative_pairs:
        unknown_reasons.append(
            f"only {informative} informative "
            f"{_plural(informative, 'pair', 'pairs')} that are not "
            f"identical and carry the artifacts the declared recipe "
            f"needs, below the floor of "
            f"{bounds.min_informative_pairs} for a clean verdict")

    if faults or gated_failures:
        verdict = "unsound"
    elif unknown_reasons:
        verdict = "unknown"
        reasons.extend(unknown_reasons)
    else:
        verdict = "sound"
        scoped = []
        if not require_recorded:
            scoped.append("recorded margins not required")
        if recorded_rewards_under_simpo:
            scoped.append(
                "recorded implicit rewards not checked under simpo")
        suffix = f" ({'; '.join(scoped)})" if scoped else ""
        accuracy_text = (
            f"{margin_accuracy:.4f}"
            if margin_accuracy is not None else "not recorded")
        reasons.append(
            f"recorded margins match the declared {loss_type} "
            f"recipe at beta {checked_beta} across {informative} "
            f"informative pairs, margin accuracy "
            f"{accuracy_text}{suffix}")

    worst = tuple(sorted(
        (row for row in per_pair if row.faults),
        key=lambda row: (-row.faults, row.pair_id))[:5])
    return DPOSummary(
        name=name,
        verdict=verdict,
        loss_type=loss_type,
        beta=checked_beta,
        pairs=len(rows),
        informative_pairs=informative,
        identical_pairs=identical,
        identical_fraction=identical_fraction,
        duplicate_pairs=duplicate_pairs,
        label_conflicts=label_conflicts,
        missing_reference_logps=missing_reference,
        missing_lengths=missing_lengths,
        missing_recorded=missing_recorded,
        invalid_logps=invalid_logps,
        identical_logp_conflicts=identical_conflicts,
        margin_mismatches=margin_mismatches,
        max_margin_error=max_margin_error,
        loss_mismatches=loss_mismatches,
        max_loss_error=max_loss_error,
        reward_mismatches=reward_mismatches,
        max_reward_error=max_reward_error,
        margin_accuracy=margin_accuracy,
        mean_margin=mean_margin,
        mean_loss=mean_loss,
        chosen_reward_negative_fraction=chosen_negative,
        chosen_longer_fraction=chosen_longer_fraction,
        length_margin_correlation=correlation,
        pairs_with_faults=sum(1 for row in per_pair if row.faults),
        worst_pairs=worst,
        reasons=tuple(reasons))


def dpo_markdown(summary: DPOSummary) -> str:
    """Render a DPO audit summary as a markdown table."""
    def number(value: Optional[float]) -> str:
        return f"{value:.4f}" if value is not None else "not recorded"

    lines = [
        f"## DPO audit: {summary.name}",
        "",
        f"Verdict: **{summary.verdict}**",
        "",
        "| measure | value |",
        "| --- | --- |",
        f"| loss type | {summary.loss_type} |",
        f"| beta | {number(summary.beta)} |",
        f"| pairs | {summary.pairs} |",
        f"| informative pairs | {summary.informative_pairs} |",
        f"| identical pairs | {summary.identical_pairs} "
        f"({summary.identical_fraction:.4f}) |",
        f"| duplicate pairs | {summary.duplicate_pairs} |",
        f"| label conflicts | {summary.label_conflicts} |",
        f"| margin mismatches | {summary.margin_mismatches} |",
        f"| largest margin error | {summary.max_margin_error:.4f} |",
        f"| loss mismatches | {summary.loss_mismatches} |",
        f"| reward mismatches | {summary.reward_mismatches} |",
        f"| margin accuracy | {number(summary.margin_accuracy)} |",
        f"| mean margin | {number(summary.mean_margin)} |",
        f"| mean loss | {number(summary.mean_loss)} |",
        f"| chosen reward negative fraction | "
        f"{number(summary.chosen_reward_negative_fraction)} |",
        f"| length margin correlation | "
        f"{number(summary.length_margin_correlation)} |",
        "",
    ]
    for reason in summary.reasons:
        lines.append(f"- {reason}")
    return "\n".join(lines) + "\n"
