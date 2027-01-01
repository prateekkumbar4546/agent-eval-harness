"""Reward model audit for preference scored pairs.

A reward model turns a prompt and a completion into one scalar,
and everything downstream trusts that scalar: best of n selection
picks its argmax, PPO and GRPO climb it, and a reported pairwise
accuracy is quoted as evidence the model knows good from bad. The
claim behind a recorded pair is arithmetic, and it fails quietly.
The Bradley-Terry loss is the negative log sigmoid of the winner
margin over a declared temperature; record the loss at a different
temperature, or record the probability that the winner wins under
a claim about the probability that the first shown completion
wins, and training still runs on a signal nobody declared. Swap
the two score columns after logging and every margin flips sign
while the loss column keeps describing the old order. Reuse one
completion in several pairs and its score must be the same number
every time, or the pairs were scored by different model versions
and joined as if they were one. And a model whose score difference
tracks the length difference has learned to prefer longer text,
which pairwise accuracy alone will happily report as quality.

This module audits the claim from caller supplied recorded pairs.
Nothing here runs a model or a trainer.

- Each ``RewardPair`` carries a pair id, a prompt id, the ids and
  scores of the first and second shown completions, which side
  the label says won (``first`` or ``second``), optionally the two
  completion lengths in tokens, and optionally the recorded
  margin, win probability, loss, and correctness flag. The margin
  is first score minus second score. The win probability is the
  probability that the first shown completion wins, the sigmoid
  of the margin over the declared ``temperature``. Keeping the
  shown order in the record is what makes calibration checkable:
  pairs recorded only as chosen against rejected have outcome one
  by construction, so no calibration statement about them can
  fail.
- The recorded margin must equal first minus second score. The
  recorded probability must equal the sigmoid of the margin over
  the temperature. The recorded loss must equal the declared
  ``loss_type``: ``bradley_terry`` is the negative log sigmoid of
  the winner margin over the temperature, and ``hinge`` is the
  positive part of ``hinge_margin`` minus the winner margin. The
  recorded correctness flag must agree with the winner holding
  the strictly larger score; an exact score tie is not correct,
  because the model expressed no preference the label can agree
  with.
- One completion id must carry one score. A completion reused
  across pairs with a different score, a different recorded
  length, or under a different prompt id is a join fault: the
  records name two scoring passes, two model versions, or two
  completions under one id. The same two completions under one
  prompt recorded with opposite winners is a label conflict. A
  pair whose two sides name the same completion is a fault. A
  recorded probability outside [0, 1] and a negative recorded
  loss are impossible values.
- Pairwise accuracy, mean loss, the Brier score of the win
  probability against the label, expected calibration error over
  ten equal width probability bins, the first shown win rate, the
  tie fraction, the saturated fraction (winner margin over
  temperature past 10 in either direction, where the sigmoid has
  effectively stopped distinguishing pairs), mean and spread of
  the scores, and the Pearson correlation between score
  difference and length difference are always reported and gated
  only when the caller claims a bound. The length correlation
  needs lengths on every pair; claiming the bound without them
  reads ``unknown``.
- Thin evidence reads ``unknown``: too few pairs, no temperature
  declared to recompute probabilities and Bradley-Terry losses
  against, recorded margins probabilities and losses missing
  while required, or labels that only ever name one shown side,
  because then order effects and calibration are one sided by
  construction. A proven fault reads ``unsound`` at any sample
  size; the floors only gate a clean verdict.

Verdicts: ``sound`` when every invariant holds on enough pairs
with the needed artifacts recorded; ``unsound`` when any
invariant breaks; ``unknown`` on thin evidence or a missing
artifact.

Limits, stated plainly: the audit checks recorded pairs, not the
model and not the labels. Labels that are wrong the same way the
scores are wrong, completions scored under a prompt other than
the one recorded, and a length correlation that reflects genuinely
better longer answers all pass as long as the arithmetic is
consistent and no bound is claimed. Calibration here is pairwise:
it says whether a stated 80 percent win probability wins about 80
percent of such pairs, not whether the raw score means anything
across prompts, and score centering across prompts is gated only
through the claimed mean bound. One pair set also says nothing
about distribution shift: a model calibrated on these pairs can
still be climbed into nonsense by an optimiser pushing scores far
outside the range recorded here, which the saturation fraction
only hints at. The DPO audit covers implicit rewards from policy
log probabilities; this audit covers an explicit scalar reward
model, and the two share only the sigmoid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

__all__ = [
    "LOSS_TYPES",
    "RewardModelSummary",
    "RewardModelThresholds",
    "RewardPair",
    "RewardPairSummary",
    "audit_reward_model",
    "calibration_error",
    "shown_margin",
    "reward_markdown",
    "reward_pair_loss",
    "reward_pairs_needed_for_fault_tolerance",
    "win_probability",
    "winner_margin",
]

VERDICTS = ("sound", "unsound", "unknown")
LOSS_TYPES = ("bradley_terry", "hinge")
WINNERS = ("first", "second")
_SATURATION = 10.0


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


def _check_optional_length(name: str, value: Any) -> Optional[int]:
    if value is None:
        return None
    return _check_positive_int(name, value)


def _plural(count: int, singular: str, plural: str) -> str:
    return singular if count == 1 else plural


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def _log_sigmoid(value: float) -> float:
    if value >= 0:
        return -math.log1p(math.exp(-value))
    return value - math.log1p(math.exp(value))


@dataclass(frozen=True)
class RewardPair:
    """One recorded preference pair with shown order kept.

    ``first_score`` and ``second_score`` are the reward model
    scores of the two completions as shown, ``winner`` is the side
    the label prefers, and the ``recorded_*`` fields are what the
    training or evaluation log stored, or ``None`` where it stored
    nothing. ``recorded_probability`` is the probability that the
    first shown completion wins, not that the winner wins.
    """

    pair_id: str
    prompt_id: str
    first_id: str
    second_id: str
    first_score: float
    second_score: float
    winner: str
    first_length_tokens: Optional[int] = None
    second_length_tokens: Optional[int] = None
    recorded_margin: Optional[float] = None
    recorded_probability: Optional[float] = None
    recorded_loss: Optional[float] = None
    recorded_correct: Optional[bool] = None
    slice: str = "all"

    def __post_init__(self) -> None:
        for name in ("pair_id", "prompt_id", "first_id", "second_id",
                     "slice"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        if self.winner not in WINNERS:
            raise ValueError(
                f"winner must be one of {WINNERS}, got {self.winner!r}")
        for name in ("first_score", "second_score"):
            object.__setattr__(
                self, name, _check_number(name, getattr(self, name)))
        for name in ("first_length_tokens", "second_length_tokens"):
            object.__setattr__(
                self, name,
                _check_optional_length(name, getattr(self, name)))
        for name in ("recorded_margin", "recorded_probability",
                     "recorded_loss"):
            object.__setattr__(
                self, name,
                _check_optional_number(name, getattr(self, name)))
        if self.recorded_correct is not None and not isinstance(
                self.recorded_correct, bool):
            raise ValueError("recorded_correct must be a bool or None")


@dataclass(frozen=True)
class RewardModelThresholds:
    """Bounds for calling recorded reward pairs sound.

    The gated bounds are unset by default, so accuracy,
    calibration, length correlation, and saturation are reported
    but not gated unless the caller claims them. ``min_pairs`` is
    the evidence floor for a clean verdict.
    ``require_both_winner_sides`` keeps a clean verdict from
    claiming calibration on labels that only ever name one shown
    side. ``loss_tolerance`` absorbs float32 recording of scores,
    margins, probabilities, and losses.
    """

    min_accuracy: Optional[float] = None
    max_calibration_error: Optional[float] = None
    max_brier_score: Optional[float] = None
    max_mean_loss: Optional[float] = None
    max_abs_length_correlation: Optional[float] = None
    max_saturated_fraction: Optional[float] = None
    max_tie_fraction: Optional[float] = None
    max_order_imbalance: Optional[float] = None
    max_abs_mean_score: Optional[float] = None
    min_pairs: int = 32
    require_both_winner_sides: bool = True
    loss_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        for name in ("min_accuracy", "max_calibration_error",
                     "max_brier_score", "max_abs_length_correlation",
                     "max_saturated_fraction", "max_tie_fraction",
                     "max_order_imbalance"):
            value = getattr(self, name)
            if value is None:
                continue
            number = _check_number(name, value)
            if not 0 <= number <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")
            object.__setattr__(self, name, number)
        for name in ("max_mean_loss", "max_abs_mean_score"):
            value = getattr(self, name)
            if value is None:
                continue
            number = _check_number(name, value)
            if number < 0:
                raise ValueError(f"{name} must be at least 0")
            object.__setattr__(self, name, number)
        _check_positive_int("min_pairs", self.min_pairs)
        if not isinstance(self.require_both_winner_sides, bool):
            raise ValueError(
                "require_both_winner_sides must be a bool")
        tolerance = _check_number("loss_tolerance", self.loss_tolerance)
        if tolerance < 0:
            raise ValueError("loss_tolerance must be at least 0")
        object.__setattr__(self, "loss_tolerance", tolerance)


@dataclass(frozen=True)
class RewardPairSummary:
    """Accounting for one recorded pair."""

    pair_id: str
    prompt_id: str
    slice: str
    margin: float
    winner_margin: float
    probability: Optional[float]
    loss: Optional[float]
    correct: bool
    margin_mismatch: bool
    probability_mismatch: bool
    loss_mismatch: bool
    correct_mismatch: bool
    invalid_values: int

    @property
    def faults(self) -> int:
        return (
            (1 if self.margin_mismatch else 0)
            + (1 if self.probability_mismatch else 0)
            + (1 if self.loss_mismatch else 0)
            + (1 if self.correct_mismatch else 0)
            + self.invalid_values)


@dataclass(frozen=True)
class RewardModelSummary:
    name: str
    verdict: str
    temperature: Optional[float]
    loss_type: str
    hinge_margin: float
    pairs: int
    prompts: int
    completions: int
    first_wins: int
    second_wins: int
    missing_recorded: int
    missing_lengths: int
    invalid_values: int
    margin_mismatches: int
    max_margin_error: float
    probability_mismatches: int
    max_probability_error: float
    loss_mismatches: int
    max_loss_error: float
    correct_mismatches: int
    label_conflicts: int
    duplicate_pairs: int
    score_inconsistencies: int
    identical_pairs: int
    accuracy: Optional[float]
    mean_loss: Optional[float]
    brier_score: Optional[float]
    calibration_error: Optional[float]
    first_win_rate: Optional[float]
    tie_fraction: float
    saturated_fraction: Optional[float]
    mean_score: Optional[float]
    score_std: Optional[float]
    length_correlation: Optional[float]
    pairs_with_faults: int
    worst_pairs: tuple[RewardPairSummary, ...]
    reasons: tuple[str, ...]


def _check_recipe(
        temperature: Optional[float], loss_type: str,
        hinge_margin: float,
) -> tuple[Optional[float], float]:
    if loss_type not in LOSS_TYPES:
        raise ValueError(
            f"loss_type must be one of {LOSS_TYPES}, got {loss_type!r}")
    checked_temperature = _check_optional_number(
        "temperature", temperature)
    if checked_temperature is not None and checked_temperature <= 0:
        raise ValueError("temperature must be above 0")
    checked_hinge = _check_number("hinge_margin", hinge_margin)
    if checked_hinge < 0:
        raise ValueError("hinge_margin must be at least 0")
    return checked_temperature, checked_hinge


def _check_pair(pair: RewardPair) -> RewardPair:
    if not isinstance(pair, RewardPair):
        raise ValueError("pair must be a RewardPair")
    return pair


def shown_margin(pair: RewardPair) -> float:
    """Score margin of one pair, first shown minus second shown."""
    _check_pair(pair)
    return pair.first_score - pair.second_score


def winner_margin(pair: RewardPair) -> float:
    """Score margin in the label direction, winner minus loser."""
    _check_pair(pair)
    margin = pair.first_score - pair.second_score
    return margin if pair.winner == "first" else -margin


def win_probability(pair: RewardPair, temperature: float = 1.0) -> float:
    """Probability the first shown completion wins under the model."""
    checked_temperature, _ = _check_recipe(
        temperature, "bradley_terry", 1.0)
    return _sigmoid(shown_margin(pair) / checked_temperature)


def reward_pair_loss(
        pair: RewardPair, temperature: float = 1.0,
        loss_type: str = "bradley_terry",
        hinge_margin: float = 1.0) -> float:
    """Loss one recorded pair produces under the declared recipe."""
    _check_pair(pair)
    checked_temperature, checked_hinge = _check_recipe(
        temperature, loss_type, hinge_margin)
    margin = winner_margin(pair)
    if loss_type == "hinge":
        return max(0.0, checked_hinge - margin)
    return -_log_sigmoid(margin / checked_temperature)


def calibration_error(
        pairs: Sequence[RewardPair], temperature: float = 1.0,
        bins: int = 10) -> float:
    """Expected calibration error of the win probability.

    Pairs are binned by the probability that the first shown
    completion wins, and each bin compares its mean stated
    probability with the fraction of pairs the first shown side
    actually won, weighted by bin size.
    """
    checked_temperature, _ = _check_recipe(
        temperature, "bradley_terry", 1.0)
    _check_positive_int("bins", bins)
    if isinstance(pairs, (str, bytes)) or not pairs:
        raise ValueError("pairs must be a non-empty sequence")
    rows = [_check_pair(pair) for pair in pairs]
    totals = [[0, 0.0, 0.0] for _ in range(bins)]
    for pair in rows:
        probability = _sigmoid(
            shown_margin(pair) / checked_temperature)
        index = min(int(probability * bins), bins - 1)
        totals[index][0] += 1
        totals[index][1] += probability
        totals[index][2] += 1.0 if pair.winner == "first" else 0.0
    error = 0.0
    for count, probability_sum, wins in totals:
        if count:
            error += (count / len(rows)) * abs(
                wins / count - probability_sum / count)
    return error


def reward_pairs_needed_for_fault_tolerance(
        tolerance: float, confidence: float = 0.95) -> int:
    """Pairs to inspect with zero faults to bound the fault rate.

    With no faults in ``n`` independent pairs, the fault rate is
    below ``tolerance`` at the stated confidence when
    ``(1 - tolerance) ** n <= 1 - confidence``. Pairs sharing a
    prompt or a completion are not independent, so treat the
    result as a floor across prompts, not a guarantee within one.
    """
    for name, value in (("tolerance", tolerance),
                        ("confidence", confidence)):
        number = _check_number(name, value)
        if not 0 < number < 1:
            raise ValueError(
                f"{name} must be in (0, 1), got {value!r}")
    return math.ceil(
        math.log(1.0 - confidence) / math.log(1.0 - tolerance))


def _pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    covariance = sum(
        (x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    spread_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    spread_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if spread_x == 0 or spread_y == 0:
        return None
    return covariance / (spread_x * spread_y)


def audit_reward_model(
        name: str,
        pairs: Sequence[RewardPair],
        temperature: Optional[float] = None,
        loss_type: str = "bradley_terry",
        hinge_margin: float = 1.0,
        require_recorded: bool = True,
        thresholds: Optional[RewardModelThresholds] = None,
) -> RewardModelSummary:
    """Audit whether recorded pairs carry the declared reward signal.

    ``temperature`` states the recipe recorded probabilities and
    Bradley-Terry losses are recomputed against; leaving it unset
    reads ``unknown`` on otherwise clean pairs, because a sigmoid
    of an undeclared scale cannot be checked. A hinge loss does
    not use the temperature, but recorded probabilities still do.
    ``require_recorded`` scopes the verdict to pair structure and
    the recomputed statistics alone for callers who record scores
    and labels but not margins, probabilities, or losses.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    checked_temperature, checked_hinge = _check_recipe(
        temperature, loss_type, hinge_margin)
    if not isinstance(require_recorded, bool):
        raise ValueError("require_recorded must be a bool")
    if isinstance(pairs, (str, bytes)) or not pairs:
        raise ValueError("pairs must be a non-empty sequence")
    rows = list(pairs)
    for row in rows:
        _check_pair(row)
    ids = [row.pair_id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("pair_id values must be unique")
    bounds = thresholds if thresholds is not None \
        else RewardModelThresholds()
    if not isinstance(bounds, RewardModelThresholds):
        raise ValueError("thresholds must be a RewardModelThresholds")
    tolerance = bounds.loss_tolerance

    # One completion id, one score, one length, one prompt.
    completion_records: dict[str, tuple[str, float, Optional[int]]] = {}
    inconsistent_ids: set[str] = set()
    for pair in rows:
        for completion_id, score, length in (
                (pair.first_id, pair.first_score,
                 pair.first_length_tokens),
                (pair.second_id, pair.second_score,
                 pair.second_length_tokens)):
            seen = completion_records.get(completion_id)
            if seen is None:
                completion_records[completion_id] = (
                    pair.prompt_id, score, length)
                continue
            seen_prompt, seen_score, seen_length = seen
            if seen_prompt != pair.prompt_id:
                inconsistent_ids.add(completion_id)
            if abs(seen_score - score) > tolerance:
                inconsistent_ids.add(completion_id)
            if seen_length is not None and length is not None \
                    and seen_length != length:
                inconsistent_ids.add(completion_id)

    # The same two completions under one prompt, labelled both
    # ways, is a conflict; labelled the same way twice is a
    # duplicate that inflates the pair count without new evidence.
    pair_labels: dict[tuple[str, str, str], str] = {}
    label_conflicts = 0
    duplicate_pairs = 0
    for pair in rows:
        winner_id = pair.first_id if pair.winner == "first" \
            else pair.second_id
        key = (pair.prompt_id,
               min(pair.first_id, pair.second_id),
               max(pair.first_id, pair.second_id))
        seen_winner = pair_labels.get(key)
        if seen_winner is None:
            pair_labels[key] = winner_id
        elif seen_winner != winner_id:
            label_conflicts += 1
        else:
            duplicate_pairs += 1

    per_pair: list[RewardPairSummary] = []
    counts = {"invalid": 0, "margin": 0, "probability": 0,
              "loss": 0, "correct": 0}
    max_errors = {key: 0.0 for key in counts}
    missing_recorded = 0
    missing_lengths = 0
    identical_pairs = 0
    first_wins = 0
    correct_pairs = 0
    tie_pairs = 0
    saturated_pairs = 0
    losses: list[float] = []
    brier_terms: list[float] = []
    score_differences: list[float] = []
    length_differences: list[float] = []

    for pair in rows:
        invalid = 0
        if pair.recorded_probability is not None and not (
                -tolerance <= pair.recorded_probability
                <= 1.0 + tolerance):
            invalid += 1
        if pair.recorded_loss is not None \
                and pair.recorded_loss < -tolerance:
            invalid += 1
        counts["invalid"] += invalid
        if pair.first_id == pair.second_id:
            identical_pairs += 1
        if pair.winner == "first":
            first_wins += 1
        if pair.recorded_margin is None \
                and pair.recorded_probability is None \
                and pair.recorded_loss is None:
            missing_recorded += 1
        if pair.first_length_tokens is None \
                or pair.second_length_tokens is None:
            missing_lengths += 1
        else:
            score_differences.append(shown_margin(pair))
            length_differences.append(float(
                pair.first_length_tokens - pair.second_length_tokens))

        margin = shown_margin(pair)
        signed = winner_margin(pair)
        correct = signed > 0
        if correct:
            correct_pairs += 1
        if abs(margin) <= tolerance:
            tie_pairs += 1
        probability = None
        loss = None
        if checked_temperature is not None:
            probability = _sigmoid(margin / checked_temperature)
            outcome = 1.0 if pair.winner == "first" else 0.0
            brier_terms.append((probability - outcome) ** 2)
            if abs(signed / checked_temperature) > _SATURATION:
                saturated_pairs += 1
        if loss_type == "hinge":
            loss = max(0.0, checked_hinge - signed)
            losses.append(loss)
        elif checked_temperature is not None:
            loss = -_log_sigmoid(signed / checked_temperature)
            losses.append(loss)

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

        margin_mismatch = mismatch(
            pair.recorded_margin, margin, "margin")
        probability_mismatch = mismatch(
            pair.recorded_probability, probability, "probability")
        loss_mismatch = mismatch(pair.recorded_loss, loss, "loss")
        correct_mismatch = (
            pair.recorded_correct is not None
            and pair.recorded_correct != correct)
        if correct_mismatch:
            counts["correct"] += 1

        per_pair.append(RewardPairSummary(
            pair_id=pair.pair_id,
            prompt_id=pair.prompt_id,
            slice=pair.slice,
            margin=margin,
            winner_margin=signed,
            probability=probability,
            loss=loss,
            correct=correct,
            margin_mismatch=margin_mismatch,
            probability_mismatch=probability_mismatch,
            loss_mismatch=loss_mismatch,
            correct_mismatch=correct_mismatch,
            invalid_values=invalid))

    def mean(values: list[float]) -> Optional[float]:
        return sum(values) / len(values) if values else None

    unique_scores = [score for _, score, _ in
                     completion_records.values()]
    mean_score = mean(unique_scores)
    score_std = None
    if unique_scores and mean_score is not None:
        score_std = math.sqrt(sum(
            (score - mean_score) ** 2 for score in unique_scores)
            / len(unique_scores))
    accuracy = correct_pairs / len(rows)
    mean_loss = mean(losses)
    brier = mean(brier_terms)
    ece = calibration_error(rows, checked_temperature) \
        if checked_temperature is not None else None
    first_win_rate = first_wins / len(rows)
    tie_fraction = tie_pairs / len(rows)
    saturated_fraction = saturated_pairs / len(rows) \
        if checked_temperature is not None else None
    length_correlation = _pearson(
        score_differences, length_differences) \
        if missing_lengths == 0 else None

    faults = (
        counts["margin"] + counts["probability"] + counts["loss"]
        + counts["correct"] + counts["invalid"]
        + label_conflicts + len(inconsistent_ids) + identical_pairs)
    gated_failures: list[str] = []
    if bounds.min_accuracy is not None \
            and accuracy < bounds.min_accuracy:
        gated_failures.append(
            f"pairwise accuracy {accuracy:.4f} is below the "
            f"claimed bound {bounds.min_accuracy:.4f}")
    if bounds.max_calibration_error is not None and ece is not None \
            and ece > bounds.max_calibration_error:
        gated_failures.append(
            f"calibration error {ece:.4f} exceeds the claimed "
            f"bound {bounds.max_calibration_error:.4f}, so stated "
            f"win probabilities do not win at their stated rate")
    if bounds.max_brier_score is not None and brier is not None \
            and brier > bounds.max_brier_score:
        gated_failures.append(
            f"Brier score {brier:.4f} exceeds the claimed bound "
            f"{bounds.max_brier_score:.4f}")
    if bounds.max_mean_loss is not None and mean_loss is not None \
            and mean_loss > bounds.max_mean_loss:
        gated_failures.append(
            f"mean loss {mean_loss:.4f} exceeds the claimed bound "
            f"{bounds.max_mean_loss:.4f}")
    if bounds.max_abs_length_correlation is not None \
            and length_correlation is not None \
            and abs(length_correlation) \
            > bounds.max_abs_length_correlation:
        gated_failures.append(
            f"score difference correlates with length difference "
            f"at {length_correlation:.4f}, past the claimed bound "
            f"{bounds.max_abs_length_correlation:.4f}, so part of "
            f"the preference is a preference for longer text")
    if bounds.max_saturated_fraction is not None \
            and saturated_fraction is not None \
            and saturated_fraction > bounds.max_saturated_fraction:
        gated_failures.append(
            f"saturated fraction {saturated_fraction:.4f} exceeds "
            f"the claimed bound {bounds.max_saturated_fraction:.4f}, "
            f"so the sigmoid has stopped distinguishing those pairs")
    if bounds.max_tie_fraction is not None \
            and tie_fraction > bounds.max_tie_fraction:
        gated_failures.append(
            f"tie fraction {tie_fraction:.4f} exceeds the claimed "
            f"bound {bounds.max_tie_fraction:.4f}")
    if bounds.max_order_imbalance is not None \
            and abs(first_win_rate - 0.5) > bounds.max_order_imbalance:
        gated_failures.append(
            f"first shown win rate {first_win_rate:.4f} is "
            f"{abs(first_win_rate - 0.5):.4f} from one half, past "
            f"the claimed bound {bounds.max_order_imbalance:.4f}")
    if bounds.max_abs_mean_score is not None \
            and mean_score is not None \
            and abs(mean_score) > bounds.max_abs_mean_score:
        gated_failures.append(
            f"mean score {mean_score:.4f} is past the claimed "
            f"centering bound {bounds.max_abs_mean_score:.4f}")

    reasons: list[str] = []
    if counts["loss"]:
        reasons.append(
            f"{counts['loss']} recorded "
            f"{_plural(counts['loss'], 'loss', 'losses')} "
            f"disagreeing with the {loss_type} loss recomputed "
            f"from the recorded scores and labels, largest error "
            f"{max_errors['loss']:.4f}")
    if counts["probability"]:
        reasons.append(
            f"{counts['probability']} recorded win "
            f"{_plural(counts['probability'], 'probability', 'probabilities')} "
            f"disagreeing with the sigmoid of the margin over "
            f"temperature {checked_temperature}, largest error "
            f"{max_errors['probability']:.4f}")
    if counts["margin"]:
        reasons.append(
            f"{counts['margin']} recorded "
            f"{_plural(counts['margin'], 'margin', 'margins')} "
            f"disagreeing with first minus second score, largest "
            f"error {max_errors['margin']:.4f}")
    if counts["correct"]:
        reasons.append(
            f"{counts['correct']} recorded correctness "
            f"{_plural(counts['correct'], 'flag', 'flags')} "
            f"disagreeing with the winner holding the larger score")
    if inconsistent_ids:
        count = len(inconsistent_ids)
        reasons.append(
            f"{count} completion "
            f"{_plural(count, 'id', 'ids')} carrying more than one "
            f"score, length, or prompt across pairs, so the records "
            f"join scoring passes that were not one model")
    if label_conflicts:
        reasons.append(
            f"{label_conflicts} repeated "
            f"{_plural(label_conflicts, 'pair', 'pairs')} recorded "
            f"with the opposite winner, so the same comparison "
            f"teaches both directions")
    if identical_pairs:
        reasons.append(
            f"{identical_pairs} "
            f"{_plural(identical_pairs, 'pair', 'pairs')} naming "
            f"the same completion on both sides")
    if counts["invalid"]:
        reasons.append(
            f"{counts['invalid']} recorded "
            f"{_plural(counts['invalid'], 'value', 'values')} that "
            f"no win probability or loss can take")
    reasons.extend(gated_failures)

    unknown_reasons: list[str] = []
    if checked_temperature is None:
        unknown_reasons.append(
            "no temperature declared, so recorded win probabilities "
            "and Bradley-Terry losses cannot be recomputed against "
            "a stated scale")
    if require_recorded and missing_recorded:
        unknown_reasons.append(
            f"{missing_recorded} pairs carry no recorded margin, "
            f"probability, or loss, so the applied signal cannot "
            f"be checked")
    if bounds.require_both_winner_sides and (
            first_wins == 0 or first_wins == len(rows)):
        unknown_reasons.append(
            "labels name only one shown side, so order effects and "
            "calibration are one sided by construction")
    if bounds.max_abs_length_correlation is not None \
            and length_correlation is None:
        unknown_reasons.append(
            "a length correlation bound is claimed but lengths are "
            "missing or constant, so the correlation cannot be "
            "recomputed")
    if len(rows) < bounds.min_pairs:
        unknown_reasons.append(
            f"only {len(rows)} recorded "
            f"{_plural(len(rows), 'pair', 'pairs')}, below the "
            f"floor of {bounds.min_pairs} for a clean verdict")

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
            f"recorded margins, probabilities, and losses match "
            f"the {loss_type} recipe at temperature "
            f"{checked_temperature} across {len(rows)} pairs, "
            f"accuracy {accuracy:.4f}, calibration error "
            f"{ece:.4f}{suffix}")

    worst = tuple(sorted(
        (row for row in per_pair if row.faults),
        key=lambda row: (-row.faults, row.pair_id))[:5])
    return RewardModelSummary(
        name=name,
        verdict=verdict,
        temperature=checked_temperature,
        loss_type=loss_type,
        hinge_margin=checked_hinge,
        pairs=len(rows),
        prompts=len({row.prompt_id for row in rows}),
        completions=len(completion_records),
        first_wins=first_wins,
        second_wins=len(rows) - first_wins,
        missing_recorded=missing_recorded,
        missing_lengths=missing_lengths,
        invalid_values=counts["invalid"],
        margin_mismatches=counts["margin"],
        max_margin_error=max_errors["margin"],
        probability_mismatches=counts["probability"],
        max_probability_error=max_errors["probability"],
        loss_mismatches=counts["loss"],
        max_loss_error=max_errors["loss"],
        correct_mismatches=counts["correct"],
        label_conflicts=label_conflicts,
        duplicate_pairs=duplicate_pairs,
        score_inconsistencies=len(inconsistent_ids),
        identical_pairs=identical_pairs,
        accuracy=accuracy,
        mean_loss=mean_loss,
        brier_score=brier,
        calibration_error=ece,
        first_win_rate=first_win_rate,
        tie_fraction=tie_fraction,
        saturated_fraction=saturated_fraction,
        mean_score=mean_score,
        score_std=score_std,
        length_correlation=length_correlation,
        pairs_with_faults=sum(1 for row in per_pair if row.faults),
        worst_pairs=worst,
        reasons=tuple(reasons))


def reward_markdown(summary: RewardModelSummary) -> str:
    """Render a reward model audit summary as a markdown table."""
    def number(value: Optional[float]) -> str:
        return f"{value:.4f}" if value is not None else "not recorded"

    lines = [
        f"## Reward model audit: {summary.name}",
        "",
        f"Verdict: **{summary.verdict}**",
        "",
        "| measure | value |",
        "| --- | --- |",
        f"| temperature | {number(summary.temperature)} |",
        f"| loss type | {summary.loss_type} |",
        f"| pairs | {summary.pairs} |",
        f"| prompts | {summary.prompts} |",
        f"| completions | {summary.completions} |",
        f"| accuracy | {number(summary.accuracy)} |",
        f"| mean loss | {number(summary.mean_loss)} |",
        f"| Brier score | {number(summary.brier_score)} |",
        f"| calibration error | {number(summary.calibration_error)} |",
        f"| first shown win rate | {number(summary.first_win_rate)} |",
        f"| tie fraction | {summary.tie_fraction:.4f} |",
        f"| saturated fraction | {number(summary.saturated_fraction)} |",
        f"| mean score | {number(summary.mean_score)} |",
        f"| length correlation | {number(summary.length_correlation)} |",
        f"| loss mismatches | {summary.loss_mismatches} |",
        f"| largest loss error | {summary.max_loss_error:.4f} |",
        f"| probability mismatches | "
        f"{summary.probability_mismatches} |",
        f"| margin mismatches | {summary.margin_mismatches} |",
        f"| score inconsistencies | "
        f"{summary.score_inconsistencies} |",
        f"| label conflicts | {summary.label_conflicts} |",
        "",
    ]
    for reason in summary.reasons:
        lines.append(f"- {reason}")
    return "\n".join(lines) + "\n"
