"""Best of n selection audit for verifier scored candidate sets.

Best of n sampling generates n candidates per prompt, scores each
with a verifier or reward model, and keeps the argmax. The headline
number is usually the selected accuracy, and it can be wrong in
quiet ways. The kept candidate may not be the argmax of the scores
that were recorded, because selection ran on a different score
column than the one logged, or because ties were broken by a rule
nobody declared. The selected accuracy may be quoted next to a
pass@k coverage it cannot exceed, since a kept candidate that
passes is itself one of the candidates coverage counts. Oracle
regret, the gap between the best true outcome in the set and the
kept one, may be recorded with the sign flipped, which turns the
verifier misses into verifier wins. And the budget is n times the
generation plus verifier cost, so a run that reports single sample
cost next to best of n accuracy is pricing a different procedure
than the one that produced the number.

This module audits the claim from caller supplied candidate sets.
Nothing here runs a model or a verifier; verifier scores and true
outcomes are taken as given.

- Each ``BestOfNPrompt`` carries a prompt id, its candidates, and
  the id of the candidate selection kept. Each
  ``BestOfNCandidate`` carries a candidate id, the verifier score,
  optionally the held out true outcome in [0, 1] (1 for a pass),
  optionally exact and near duplicate content keys from the caller
  dedup pass, and optionally the generation and verifier costs of
  that candidate. The prompt may also carry the recorded regret,
  selected outcome, oracle outcome, selected score, and total cost
  from the run log.
- Selection is recomputed: the kept candidate must be the argmax
  verifier score under the declared ``tie_rule`` (``first``,
  ``last``, ``lowest_id``, or ``highest_id`` among candidates tied
  at the top score). Leaving the tie rule undeclared reads
  ``unknown`` on otherwise clean sets, because a tie broken by an
  unstated rule cannot be checked; a kept candidate that is not at
  the top score at all is a fault either way. A selected id naming
  no candidate in the set, a candidate id repeated inside one
  prompt, one candidate id carrying different scores or outcomes
  across prompts, and a prompt whose candidate count differs from
  a declared ``declared_n`` are faults.
- True outcomes drive the quality accounting. Oracle regret is the
  best true outcome in the set minus the kept candidate outcome,
  so it is never negative; a negative recorded regret, or a
  recorded regret, selected outcome, oracle outcome, or selected
  score that disagrees with the recomputed value, is a fault.
  Selected accuracy is the fraction of prompts whose kept outcome
  reaches ``pass_threshold``; pass@k coverage is the fraction with
  at least one candidate reaching it, over the candidates actually
  recorded. Selected accuracy above coverage is impossible, and a
  claim of it is refused as ``unsound`` rather than averaged away.
  The coverage gap, coverage minus selected accuracy, prices what
  the verifier left on the table. The mean candidate outcome is
  the single sample baseline selection has to beat, and selection
  gain and oracle gain are reported against it.
- Verifier quality is reported, and gated only when claimed. The
  rank correlation is the mean per prompt Spearman correlation
  between verifier score and true outcome, with tie averaged
  ranks; the pooled Pearson correlation over all candidates is
  reported beside it. A claimed rank correlation outside [-1, 1]
  is impossible, and one that disagrees with the recomputed value
  is a fault. The winner's curse estimate compares where the kept
  candidate sits in its own verifier ranking with what it actually
  delivered: mean selected percentile (the midrank of the kept
  score inside its set, scaled to [0, 1]) minus mean selected
  outcome. Picking the max of noisy scores inflates the first
  number by construction, so a large gap says the verifier ranking
  promises more than the outcomes keep. When every verifier score
  lies in [0, 1], the mean selected score minus mean selected
  outcome is reported as well.
- Duplicate waste is counted from the declared keys: candidates
  beyond the first sharing an exact ``content_key`` inside one
  prompt bought no new chance to pass, and the same count over
  ``near_duplicate_key`` clusters prices near duplicates the caller
  dedup pass grouped. Effective candidates per prompt is the mean
  distinct exact key count where keys are recorded. Claiming a
  duplicate bound without keys reads ``unknown``.
- Budget accounting recomputes from declared inputs only. A
  candidate cost is its recorded generation plus verifier cost,
  falling back to the declared per candidate unit costs for parts
  not recorded. The recorded prompt cost and any claimed total
  cost must equal the recomputed sums, so n candidates at the
  declared unit costs cannot be billed as one. Total cost, cost
  per prompt, and cost per correct selection are reported; a cost
  claim or bound with costs missing reads ``unknown``.
- Thin evidence reads ``unknown``: too few prompts, prompts with
  fewer candidates than the floor (best of one is not selection),
  true outcomes missing, recorded artifacts missing while
  required, or a claimed statistic that cannot be recomputed from
  what was recorded. A proven fault reads ``unsound`` at any
  sample size; the floors only gate a clean verdict.

Verdicts: ``sound`` when every invariant holds on enough prompts
with the needed artifacts recorded; ``unsound`` when any invariant
breaks or a claim is impossible; ``unknown`` on thin evidence or a
missing artifact.

Limits, stated plainly: the audit checks recorded candidate sets,
not the sampler and not the verifier. Candidates generated but not
recorded, a verifier that scored different text than the candidate
kept, and true outcomes graded by the same flawed checker that
produced the verifier scores all pass as long as the arithmetic is
consistent. Coverage is over the recorded n only, so it says
nothing about pass@k for a larger k, and regret is bounded by the
best candidate that happened to be sampled, not by what the model
could produce. The winner's curse number is a descriptive gap on
these prompts, not a causal estimate: it does not separate a noisy
verifier from a genuinely hard prompt mix, and shrinking it by
selecting worse candidates would be gaming the audit, not improving
selection. Duplicate keys are only as honest as the caller dedup
pass that produced them.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

__all__ = [
    "TIE_RULES",
    "BestOfNCandidate",
    "BestOfNPrompt",
    "BestOfNPromptSummary",
    "BestOfNSummary",
    "BestOfNThresholds",
    "argmax_candidate",
    "audit_best_of_n",
    "best_of_n_markdown",
    "oracle_regret",
    "pass_at_k_coverage",
    "prompts_needed_for_fault_tolerance",
    "rank_correlation",
    "selection_percentile",
]

VERDICTS = ("sound", "unsound", "unknown")
TIE_RULES = ("first", "last", "lowest_id", "highest_id")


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


def _check_optional_key(name: str, value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string or None")
    return value


def _check_optional_cost(name: str, value: Any) -> Optional[float]:
    number = _check_optional_number(name, value)
    if number is not None and number < 0:
        raise ValueError(f"{name} must be at least 0, got {value!r}")
    return number


def _plural(count: int, singular: str, plural: str) -> str:
    return singular if count == 1 else plural


@dataclass(frozen=True)
class BestOfNCandidate:
    """One sampled candidate with its verifier score.

    ``true_outcome`` is the held out outcome in [0, 1], 1 for a
    pass, or ``None`` where it was not graded. ``content_key``
    names exact duplicate content and ``near_duplicate_key`` a near
    duplicate cluster, both from the caller dedup pass. Costs are
    what generating and verifying this candidate cost, in whatever
    unit the caller accounts in.
    """

    candidate_id: str
    verifier_score: float
    true_outcome: Optional[float] = None
    content_key: Optional[str] = None
    near_duplicate_key: Optional[str] = None
    generation_cost: Optional[float] = None
    verifier_cost: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) \
                or not self.candidate_id:
            raise ValueError("candidate_id must be a non-empty string")
        object.__setattr__(
            self, "verifier_score",
            _check_number("verifier_score", self.verifier_score))
        object.__setattr__(
            self, "true_outcome",
            _check_optional_number("true_outcome", self.true_outcome))
        for name in ("content_key", "near_duplicate_key"):
            object.__setattr__(
                self, name,
                _check_optional_key(name, getattr(self, name)))
        for name in ("generation_cost", "verifier_cost"):
            object.__setattr__(
                self, name,
                _check_optional_cost(name, getattr(self, name)))


@dataclass(frozen=True)
class BestOfNPrompt:
    """One prompt, its candidate set, and the candidate kept.

    ``selected_id`` is the candidate selection returned. The
    ``recorded_*`` fields are what the run log stored, or ``None``
    where it stored nothing: regret against the oracle in the set,
    the kept and best true outcomes, the kept verifier score, and
    the total generation plus verifier cost of the set.
    """

    prompt_id: str
    candidates: tuple[BestOfNCandidate, ...]
    selected_id: str
    recorded_regret: Optional[float] = None
    recorded_selected_outcome: Optional[float] = None
    recorded_oracle_outcome: Optional[float] = None
    recorded_selected_score: Optional[float] = None
    recorded_cost: Optional[float] = None
    slice: str = "all"

    def __post_init__(self) -> None:
        for name in ("prompt_id", "selected_id", "slice"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.candidates, (str, bytes)) \
                or not self.candidates:
            raise ValueError("candidates must be a non-empty sequence")
        candidates = tuple(self.candidates)
        for candidate in candidates:
            if not isinstance(candidate, BestOfNCandidate):
                raise ValueError(
                    "candidates must hold BestOfNCandidate values")
        object.__setattr__(self, "candidates", candidates)
        for name in ("recorded_regret", "recorded_selected_outcome",
                     "recorded_oracle_outcome",
                     "recorded_selected_score"):
            object.__setattr__(
                self, name,
                _check_optional_number(name, getattr(self, name)))
        object.__setattr__(
            self, "recorded_cost",
            _check_optional_cost("recorded_cost", self.recorded_cost))


@dataclass(frozen=True)
class BestOfNThresholds:
    """Bounds for calling recorded best of n selection sound.

    The gated bounds are unset by default, so accuracy, regret,
    coverage, correlation, inflation, duplicates, and cost are
    reported but not gated unless the caller claims them.
    ``min_prompts`` and ``min_candidates`` are the evidence floors
    for a clean verdict. ``tolerance`` absorbs float32 recording of
    scores, outcomes, regret, and costs; cost comparisons also
    allow a relative slack of the same size, since totals grow
    with n.
    """

    min_selected_accuracy: Optional[float] = None
    min_coverage: Optional[float] = None
    max_mean_regret: Optional[float] = None
    max_coverage_gap: Optional[float] = None
    min_rank_correlation: Optional[float] = None
    max_selection_inflation: Optional[float] = None
    max_duplicate_fraction: Optional[float] = None
    max_near_duplicate_fraction: Optional[float] = None
    max_total_cost: Optional[float] = None
    max_cost_per_prompt: Optional[float] = None
    min_prompts: int = 32
    min_candidates: int = 2
    tolerance: float = 1e-3

    def __post_init__(self) -> None:
        for name in ("min_selected_accuracy", "min_coverage",
                     "max_mean_regret", "max_coverage_gap",
                     "max_selection_inflation",
                     "max_duplicate_fraction",
                     "max_near_duplicate_fraction"):
            value = getattr(self, name)
            if value is None:
                continue
            number = _check_number(name, value)
            if not 0 <= number <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")
            object.__setattr__(self, name, number)
        if self.min_rank_correlation is not None:
            number = _check_number(
                "min_rank_correlation", self.min_rank_correlation)
            if not -1 <= number <= 1:
                raise ValueError(
                    "min_rank_correlation must be in [-1, 1]")
            object.__setattr__(self, "min_rank_correlation", number)
        for name in ("max_total_cost", "max_cost_per_prompt"):
            value = getattr(self, name)
            if value is None:
                continue
            number = _check_number(name, value)
            if number < 0:
                raise ValueError(f"{name} must be at least 0")
            object.__setattr__(self, name, number)
        _check_positive_int("min_prompts", self.min_prompts)
        _check_positive_int("min_candidates", self.min_candidates)
        tolerance = _check_number("tolerance", self.tolerance)
        if tolerance < 0:
            raise ValueError("tolerance must be at least 0")
        object.__setattr__(self, "tolerance", tolerance)


@dataclass(frozen=True)
class BestOfNPromptSummary:
    """Accounting for one prompt candidate set."""

    prompt_id: str
    slice: str
    candidates: int
    selected_id: str
    argmax_id: Optional[str]
    selected_is_argmax: bool
    top_tie_size: int
    selected_score: Optional[float]
    selected_outcome: Optional[float]
    oracle_outcome: Optional[float]
    regret: Optional[float]
    covered: Optional[bool]
    selected_passed: Optional[bool]
    duplicate_candidates: int
    near_duplicate_candidates: int
    cost: Optional[float]
    selection_faults: int
    recorded_mismatches: int
    invalid_values: int

    @property
    def faults(self) -> int:
        return (self.selection_faults + self.recorded_mismatches
                + self.invalid_values)


@dataclass(frozen=True)
class BestOfNSummary:
    name: str
    verdict: str
    tie_rule: Optional[str]
    declared_n: Optional[int]
    pass_threshold: float
    prompts: int
    candidates: int
    mean_candidates: float
    min_candidates_seen: int
    max_candidates_seen: int
    missing_outcomes: int
    missing_recorded: int
    invalid_values: int
    selection_mismatches: int
    selected_not_in_set: int
    duplicate_candidate_ids: int
    candidate_inconsistencies: int
    wrong_candidate_counts: int
    recorded_mismatches: int
    max_recorded_error: float
    impossible_claims: int
    claim_mismatches: int
    tied_prompts: int
    selected_accuracy: Optional[float]
    coverage: Optional[float]
    coverage_gap: Optional[float]
    mean_selected_outcome: Optional[float]
    mean_oracle_outcome: Optional[float]
    mean_candidate_outcome: Optional[float]
    mean_regret: Optional[float]
    max_regret: Optional[float]
    selection_gain: Optional[float]
    oracle_gain: Optional[float]
    rank_correlation: Optional[float]
    pooled_correlation: Optional[float]
    mean_selected_percentile: Optional[float]
    selection_inflation: Optional[float]
    mean_selected_score: Optional[float]
    score_outcome_gap: Optional[float]
    duplicate_candidates: int
    duplicate_fraction: Optional[float]
    near_duplicate_candidates: int
    near_duplicate_fraction: Optional[float]
    effective_candidates: Optional[float]
    total_cost: Optional[float]
    cost_per_prompt: Optional[float]
    cost_per_correct_selection: Optional[float]
    prompts_with_faults: int
    worst_prompts: tuple[BestOfNPromptSummary, ...]
    reasons: tuple[str, ...]


def _check_prompt(prompt: BestOfNPrompt) -> BestOfNPrompt:
    if not isinstance(prompt, BestOfNPrompt):
        raise ValueError("prompt must be a BestOfNPrompt")
    return prompt


def _check_tie_rule(tie_rule: Optional[str]) -> Optional[str]:
    if tie_rule is not None and tie_rule not in TIE_RULES:
        raise ValueError(
            f"tie_rule must be one of {TIE_RULES} or None, "
            f"got {tie_rule!r}")
    return tie_rule


def _top_candidates(
        prompt: BestOfNPrompt, tolerance: float,
) -> list[BestOfNCandidate]:
    top = max(c.verifier_score for c in prompt.candidates)
    return [c for c in prompt.candidates
            if top - c.verifier_score <= tolerance]


def argmax_candidate(
        prompt: BestOfNPrompt, tie_rule: str = "first",
        tolerance: float = 0.0) -> BestOfNCandidate:
    """Candidate selection should keep under the declared tie rule."""
    _check_prompt(prompt)
    _check_tie_rule(tie_rule)
    if tie_rule is None:
        raise ValueError("tie_rule must name a rule")
    checked = _check_number("tolerance", tolerance)
    if checked < 0:
        raise ValueError("tolerance must be at least 0")
    tied = _top_candidates(prompt, checked)
    if tie_rule == "first":
        return tied[0]
    if tie_rule == "last":
        return tied[-1]
    if tie_rule == "lowest_id":
        return min(tied, key=lambda c: c.candidate_id)
    return max(tied, key=lambda c: c.candidate_id)


def _selected(prompt: BestOfNPrompt) -> Optional[BestOfNCandidate]:
    for candidate in prompt.candidates:
        if candidate.candidate_id == prompt.selected_id:
            return candidate
    return None


def oracle_regret(prompt: BestOfNPrompt) -> float:
    """Best true outcome in the set minus the kept outcome.

    Never negative when outcomes are recorded; raises where the
    kept candidate is absent or any outcome is missing, because a
    regret over a partially graded set is a different number.
    """
    _check_prompt(prompt)
    selected = _selected(prompt)
    if selected is None:
        raise ValueError("selected_id names no candidate in the set")
    if any(c.true_outcome is None for c in prompt.candidates):
        raise ValueError("true outcomes are missing")
    return (max(c.true_outcome for c in prompt.candidates)
            - selected.true_outcome)


def pass_at_k_coverage(
        prompts: Sequence[BestOfNPrompt],
        pass_threshold: float = 1.0) -> float:
    """Fraction of prompts with a candidate reaching the threshold.

    Coverage over the recorded candidate sets only; it is the
    ceiling selected accuracy cannot pass.
    """
    threshold = _check_number("pass_threshold", pass_threshold)
    if isinstance(prompts, (str, bytes)) or not prompts:
        raise ValueError("prompts must be a non-empty sequence")
    rows = [_check_prompt(prompt) for prompt in prompts]
    covered = 0
    for prompt in rows:
        if any(c.true_outcome is None for c in prompt.candidates):
            raise ValueError("true outcomes are missing")
        if any(c.true_outcome >= threshold
               for c in prompt.candidates):
            covered += 1
    return covered / len(rows)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) \
                and values[order[end + 1]] == values[order[start]]:
            end += 1
        mean_rank = (start + end) / 2.0 + 1.0
        for position in range(start, end + 1):
            ranks[order[position]] = mean_rank
        start = end + 1
    return ranks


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


def rank_correlation(prompt: BestOfNPrompt) -> Optional[float]:
    """Spearman correlation of verifier score with true outcome.

    ``None`` where outcomes are missing or either side is constant,
    because a ranking of identical values correlates with nothing.
    """
    _check_prompt(prompt)
    if any(c.true_outcome is None for c in prompt.candidates):
        return None
    scores = [c.verifier_score for c in prompt.candidates]
    outcomes = [c.true_outcome for c in prompt.candidates]
    return _pearson(_ranks(scores), _ranks(outcomes))


def selection_percentile(prompt: BestOfNPrompt) -> float:
    """Midrank of the kept score inside its set, scaled to [0, 1].

    A kept argmax over n distinct scores reads 1.0; a kept median
    reads about 0.5. Compared with the kept true outcome across
    prompts, the gap is the winner's curse estimate.
    """
    _check_prompt(prompt)
    selected = _selected(prompt)
    if selected is None:
        raise ValueError("selected_id names no candidate in the set")
    count = len(prompt.candidates)
    if count == 1:
        return 1.0
    below = sum(1 for c in prompt.candidates
                if c.verifier_score < selected.verifier_score)
    tied = sum(1 for c in prompt.candidates
               if c.verifier_score == selected.verifier_score)
    midrank = below + (tied - 1) / 2.0
    return midrank / (count - 1)


def prompts_needed_for_fault_tolerance(
        tolerance: float, confidence: float = 0.95) -> int:
    """Prompts to inspect with zero faults to bound the fault rate.

    With no faults in ``n`` independent prompts, the fault rate is
    below ``tolerance`` at the stated confidence when
    ``(1 - tolerance) ** n <= 1 - confidence``. Prompts sharing a
    template or a verifier version are not independent, so treat
    the result as a floor across prompt families.
    """
    for name, value in (("tolerance", tolerance),
                        ("confidence", confidence)):
        number = _check_number(name, value)
        if not 0 < number < 1:
            raise ValueError(
                f"{name} must be in (0, 1), got {value!r}")
    return math.ceil(
        math.log(1.0 - confidence) / math.log(1.0 - tolerance))


def audit_best_of_n(
        name: str,
        prompts: Sequence[BestOfNPrompt],
        tie_rule: Optional[str] = None,
        declared_n: Optional[int] = None,
        pass_threshold: float = 1.0,
        generation_cost_per_candidate: Optional[float] = None,
        verifier_cost_per_candidate: Optional[float] = None,
        claimed_selected_accuracy: Optional[float] = None,
        claimed_coverage: Optional[float] = None,
        claimed_mean_regret: Optional[float] = None,
        claimed_rank_correlation: Optional[float] = None,
        claimed_total_cost: Optional[float] = None,
        require_recorded: bool = True,
        thresholds: Optional[BestOfNThresholds] = None,
) -> BestOfNSummary:
    """Audit whether recorded selection did what the claim says.

    ``tie_rule`` states how argmax ties were broken; leaving it
    unset reads ``unknown`` on otherwise clean sets. Claimed
    statistics are recomputed and refused where impossible: a
    selected accuracy above pass@k coverage, a negative mean
    regret, or a rank correlation outside [-1, 1] cannot describe
    any candidate sets, so those claims read ``unsound`` even
    before they are compared with the recorded sets.
    ``require_recorded`` scopes the verdict to selection and the
    recomputed statistics alone for callers who record candidates
    but not regret, outcomes, or cost in the log.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    checked_tie_rule = _check_tie_rule(tie_rule)
    if declared_n is not None:
        _check_positive_int("declared_n", declared_n)
    checked_threshold = _check_number("pass_threshold", pass_threshold)
    if not 0 < checked_threshold <= 1:
        raise ValueError("pass_threshold must be in (0, 1]")
    unit_generation = _check_optional_cost(
        "generation_cost_per_candidate",
        generation_cost_per_candidate)
    unit_verifier = _check_optional_cost(
        "verifier_cost_per_candidate", verifier_cost_per_candidate)
    claims = {
        "selected_accuracy": _check_optional_number(
            "claimed_selected_accuracy", claimed_selected_accuracy),
        "coverage": _check_optional_number(
            "claimed_coverage", claimed_coverage),
        "mean_regret": _check_optional_number(
            "claimed_mean_regret", claimed_mean_regret),
        "rank_correlation": _check_optional_number(
            "claimed_rank_correlation", claimed_rank_correlation),
        "total_cost": _check_optional_number(
            "claimed_total_cost", claimed_total_cost),
    }
    if not isinstance(require_recorded, bool):
        raise ValueError("require_recorded must be a bool")
    if isinstance(prompts, (str, bytes)) or not prompts:
        raise ValueError("prompts must be a non-empty sequence")
    rows = list(prompts)
    for row in rows:
        _check_prompt(row)
    ids = [row.prompt_id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("prompt_id values must be unique")
    bounds = thresholds if thresholds is not None \
        else BestOfNThresholds()
    if not isinstance(bounds, BestOfNThresholds):
        raise ValueError("thresholds must be a BestOfNThresholds")
    tolerance = bounds.tolerance

    # One candidate id, one score, one outcome, across prompts.
    candidate_records: dict[str, tuple[float, Optional[float]]] = {}
    inconsistent_ids: set[str] = set()
    for prompt in rows:
        for candidate in prompt.candidates:
            seen = candidate_records.get(candidate.candidate_id)
            if seen is None:
                candidate_records[candidate.candidate_id] = (
                    candidate.verifier_score, candidate.true_outcome)
                continue
            seen_score, seen_outcome = seen
            if abs(seen_score - candidate.verifier_score) > tolerance:
                inconsistent_ids.add(candidate.candidate_id)
            if seen_outcome is not None \
                    and candidate.true_outcome is not None \
                    and abs(seen_outcome - candidate.true_outcome) \
                    > tolerance:
                inconsistent_ids.add(candidate.candidate_id)

    def candidate_cost(
            candidate: BestOfNCandidate) -> Optional[float]:
        generation = candidate.generation_cost \
            if candidate.generation_cost is not None \
            else unit_generation
        verifier = candidate.verifier_cost \
            if candidate.verifier_cost is not None else unit_verifier
        if generation is None or verifier is None:
            return None
        return generation + verifier

    per_prompt: list[BestOfNPromptSummary] = []
    counts = {"invalid": 0, "selection": 0, "not_in_set": 0,
              "duplicate_ids": 0, "wrong_count": 0, "recorded": 0}
    max_recorded_error = 0.0
    missing_outcomes = 0
    missing_recorded = 0
    tied_prompts = 0
    thin_prompts = 0
    total_candidates = 0
    selected_passes = 0
    covered_prompts = 0
    graded_prompts = 0
    selected_outcomes: list[float] = []
    oracle_outcomes: list[float] = []
    candidate_outcomes: list[float] = []
    regrets: list[float] = []
    correlations: list[float] = []
    pooled_scores: list[float] = []
    pooled_outcomes: list[float] = []
    selected_score_values: list[float] = []
    all_scores: list[float] = []
    selected_scores: list[float] = []
    duplicate_candidates = 0
    near_duplicate_candidates = 0
    keyed_candidates = 0
    near_keyed_candidates = 0
    effective_counts: list[float] = []
    prompt_costs: list[Optional[float]] = []

    for prompt in rows:
        candidates = prompt.candidates
        total_candidates += len(candidates)
        if len(candidates) < bounds.min_candidates:
            thin_prompts += 1
        if declared_n is not None and len(candidates) != declared_n:
            counts["wrong_count"] += 1
        candidate_ids = [c.candidate_id for c in candidates]
        duplicate_ids = len(candidate_ids) - len(set(candidate_ids))
        counts["duplicate_ids"] += duplicate_ids

        invalid = 0
        for candidate in candidates:
            if candidate.true_outcome is not None and not (
                    -tolerance <= candidate.true_outcome
                    <= 1.0 + tolerance):
                invalid += 1
        if prompt.recorded_regret is not None \
                and prompt.recorded_regret < -tolerance:
            invalid += 1
        for recorded in (prompt.recorded_selected_outcome,
                         prompt.recorded_oracle_outcome):
            if recorded is not None and not (
                    -tolerance <= recorded <= 1.0 + tolerance):
                invalid += 1
        counts["invalid"] += invalid

        selected = _selected(prompt)
        tied = _top_candidates(prompt, tolerance)
        if len(tied) > 1:
            tied_prompts += 1
        expected = None
        if checked_tie_rule is not None:
            expected = argmax_candidate(
                prompt, checked_tie_rule, tolerance)
        selection_faults = duplicate_ids
        if selected is None:
            counts["not_in_set"] += 1
            selection_faults += 1
            selected_is_argmax = False
        elif expected is not None:
            selected_is_argmax = \
                selected.candidate_id == expected.candidate_id
            if not selected_is_argmax:
                counts["selection"] += 1
                selection_faults += 1
        else:
            selected_is_argmax = any(
                c.candidate_id == selected.candidate_id for c in tied)
            if not selected_is_argmax:
                counts["selection"] += 1
                selection_faults += 1

        outcomes_missing = any(
            c.true_outcome is None for c in candidates)
        if outcomes_missing:
            missing_outcomes += sum(
                1 for c in candidates if c.true_outcome is None)
        selected_outcome = selected.true_outcome \
            if selected is not None else None
        oracle_outcome = None
        regret = None
        covered = None
        selected_passed = None
        if not outcomes_missing and selected is not None:
            graded_prompts += 1
            oracle_outcome = max(
                c.true_outcome for c in candidates)
            regret = oracle_outcome - selected.true_outcome
            covered = oracle_outcome >= checked_threshold
            selected_passed = \
                selected.true_outcome >= checked_threshold
            if covered:
                covered_prompts += 1
            if selected_passed:
                selected_passes += 1
            selected_outcomes.append(selected.true_outcome)
            oracle_outcomes.append(oracle_outcome)
            regrets.append(regret)
            candidate_outcomes.extend(
                c.true_outcome for c in candidates)
            pooled_scores.extend(
                c.verifier_score for c in candidates)
            pooled_outcomes.extend(
                c.true_outcome for c in candidates)
            correlation = rank_correlation(prompt)
            if correlation is not None:
                correlations.append(correlation)
        all_scores.extend(c.verifier_score for c in candidates)
        if selected is not None:
            selected_score_values.append(selected.verifier_score)
            selected_scores.append(selected.verifier_score)

        exact_keys = [c.content_key for c in candidates
                      if c.content_key is not None]
        near_keys = [c.near_duplicate_key for c in candidates
                     if c.near_duplicate_key is not None]
        keyed_candidates += len(exact_keys)
        near_keyed_candidates += len(near_keys)
        prompt_duplicates = len(exact_keys) - len(set(exact_keys))
        prompt_near_duplicates = \
            len(near_keys) - len(set(near_keys))
        duplicate_candidates += prompt_duplicates
        near_duplicate_candidates += prompt_near_duplicates
        if len(exact_keys) == len(candidates):
            effective_counts.append(float(len(set(exact_keys))))

        costs = [candidate_cost(c) for c in candidates]
        prompt_cost = sum(costs) \
            if all(cost is not None for cost in costs) else None
        prompt_costs.append(prompt_cost)

        if prompt.recorded_regret is None \
                and prompt.recorded_selected_outcome is None \
                and prompt.recorded_oracle_outcome is None \
                and prompt.recorded_selected_score is None \
                and prompt.recorded_cost is None:
            missing_recorded += 1

        recorded_mismatches = 0

        def mismatch(recorded: Optional[float],
                     recomputed: Optional[float],
                     relative: bool = False) -> None:
            nonlocal recorded_mismatches, max_recorded_error
            if recorded is None or recomputed is None:
                return
            error = abs(recorded - recomputed)
            max_recorded_error = max(max_recorded_error, error)
            allowed = tolerance
            if relative:
                allowed += tolerance * abs(recomputed)
            if error > allowed:
                counts["recorded"] += 1
                recorded_mismatches += 1

        mismatch(prompt.recorded_regret, regret)
        mismatch(prompt.recorded_selected_outcome, selected_outcome)
        mismatch(prompt.recorded_oracle_outcome, oracle_outcome)
        mismatch(prompt.recorded_selected_score,
                 selected.verifier_score if selected else None)
        mismatch(prompt.recorded_cost, prompt_cost, relative=True)

        per_prompt.append(BestOfNPromptSummary(
            prompt_id=prompt.prompt_id,
            slice=prompt.slice,
            candidates=len(candidates),
            selected_id=prompt.selected_id,
            argmax_id=expected.candidate_id if expected else None,
            selected_is_argmax=selected_is_argmax,
            top_tie_size=len(tied),
            selected_score=selected.verifier_score
            if selected else None,
            selected_outcome=selected_outcome,
            oracle_outcome=oracle_outcome,
            regret=regret,
            covered=covered,
            selected_passed=selected_passed,
            duplicate_candidates=prompt_duplicates,
            near_duplicate_candidates=prompt_near_duplicates,
            cost=prompt_cost,
            selection_faults=selection_faults,
            recorded_mismatches=recorded_mismatches,
            invalid_values=invalid))

    def mean(values: list[float]) -> Optional[float]:
        return sum(values) / len(values) if values else None

    complete_outcomes = graded_prompts == len(rows)
    selected_accuracy = selected_passes / len(rows) \
        if complete_outcomes else None
    coverage = covered_prompts / len(rows) \
        if complete_outcomes else None
    coverage_gap = coverage - selected_accuracy \
        if coverage is not None and selected_accuracy is not None \
        else None
    mean_selected_outcome = mean(selected_outcomes) \
        if complete_outcomes else None
    mean_oracle_outcome = mean(oracle_outcomes) \
        if complete_outcomes else None
    mean_candidate_outcome = mean(candidate_outcomes) \
        if complete_outcomes else None
    mean_regret = mean(regrets) if complete_outcomes else None
    max_regret = max(regrets) if complete_outcomes and regrets \
        else None
    selection_gain = None
    oracle_gain = None
    if mean_selected_outcome is not None \
            and mean_candidate_outcome is not None:
        selection_gain = \
            mean_selected_outcome - mean_candidate_outcome
        oracle_gain = mean_oracle_outcome - mean_candidate_outcome
    mean_rank_correlation = mean(correlations) \
        if complete_outcomes else None
    pooled_correlation = _pearson(pooled_scores, pooled_outcomes) \
        if complete_outcomes else None
    mean_percentile = None
    if selected_score_values and len(all_scores) > 1:
        ordered_scores = sorted(all_scores)
        total_scores = len(ordered_scores)
        pooled_percentiles = []
        for score in selected_score_values:
            below = bisect.bisect_left(ordered_scores, score)
            tied = bisect.bisect_right(ordered_scores, score) - below
            pooled_percentiles.append(
                (below + (tied - 1) / 2.0) / (total_scores - 1))
        mean_percentile = mean(pooled_percentiles)
    selection_inflation = None
    if mean_percentile is not None \
            and mean_selected_outcome is not None:
        selection_inflation = mean_percentile - mean_selected_outcome
    mean_selected_score = mean(selected_scores)
    score_outcome_gap = None
    if mean_selected_score is not None \
            and mean_selected_outcome is not None and all(
                -tolerance <= c.verifier_score <= 1.0 + tolerance
                for prompt in rows for c in prompt.candidates):
        score_outcome_gap = \
            mean_selected_score - mean_selected_outcome
    duplicate_fraction = duplicate_candidates / keyed_candidates \
        if keyed_candidates else None
    near_duplicate_fraction = \
        near_duplicate_candidates / near_keyed_candidates \
        if near_keyed_candidates else None
    effective_candidates = mean(effective_counts) \
        if len(effective_counts) == len(rows) else None
    total_cost = sum(prompt_costs) \
        if all(cost is not None for cost in prompt_costs) else None
    cost_per_prompt = total_cost / len(rows) \
        if total_cost is not None else None
    cost_per_correct = None
    if total_cost is not None and selected_passes:
        cost_per_correct = total_cost / selected_passes

    # Impossible claims are refused on their own terms, before any
    # comparison with the recorded sets.
    impossible: list[str] = []
    for label, value in (("selected accuracy",
                          claims["selected_accuracy"]),
                         ("pass@k coverage", claims["coverage"])):
        if value is not None and not (
                -tolerance <= value <= 1.0 + tolerance):
            impossible.append(
                f"claimed {label} {value:.4f} is outside [0, 1], "
                f"so no candidate sets produce it")
    if claims["selected_accuracy"] is not None \
            and claims["coverage"] is not None \
            and claims["selected_accuracy"] \
            > claims["coverage"] + tolerance:
        impossible.append(
            f"claimed selected accuracy "
            f"{claims['selected_accuracy']:.4f} exceeds claimed "
            f"pass@k coverage {claims['coverage']:.4f}, but a kept "
            f"candidate that passes is one of the candidates "
            f"coverage counts")
    if claims["selected_accuracy"] is not None \
            and coverage is not None \
            and claims["selected_accuracy"] > coverage + tolerance:
        impossible.append(
            f"claimed selected accuracy "
            f"{claims['selected_accuracy']:.4f} exceeds the "
            f"pass@k coverage {coverage:.4f} of the recorded "
            f"candidate sets, which bounds what selection can keep")
    if claims["mean_regret"] is not None \
            and claims["mean_regret"] < -tolerance:
        impossible.append(
            f"claimed mean regret {claims['mean_regret']:.4f} is "
            f"negative, but the oracle outcome is the best in the "
            f"set, so regret cannot fall below zero")
    if claims["rank_correlation"] is not None and not (
            -1.0 - tolerance <= claims["rank_correlation"]
            <= 1.0 + tolerance):
        impossible.append(
            f"claimed rank correlation "
            f"{claims['rank_correlation']:.4f} is outside [-1, 1], "
            f"so no ranking produces it")
    if claims["total_cost"] is not None \
            and claims["total_cost"] < -tolerance:
        impossible.append(
            f"claimed total cost {claims['total_cost']:.4f} is "
            f"negative")

    claim_mismatches: list[str] = []

    def claim_mismatch(label: str, claimed: Optional[float],
                       recomputed: Optional[float],
                       relative: bool = False) -> None:
        if claimed is None or recomputed is None:
            return
        allowed = tolerance
        if relative:
            allowed += tolerance * abs(recomputed)
        if abs(claimed - recomputed) > allowed:
            claim_mismatches.append(
                f"claimed {label} {claimed:.4f} disagrees with "
                f"the recomputed {recomputed:.4f} from the "
                f"recorded candidate sets")

    claim_mismatch("selected accuracy", claims["selected_accuracy"],
                   selected_accuracy)
    claim_mismatch("pass@k coverage", claims["coverage"], coverage)
    claim_mismatch("mean regret", claims["mean_regret"], mean_regret)
    claim_mismatch("rank correlation", claims["rank_correlation"],
                   mean_rank_correlation)
    claim_mismatch("total cost", claims["total_cost"], total_cost,
                   relative=True)

    gated_failures: list[str] = []
    if bounds.min_selected_accuracy is not None \
            and selected_accuracy is not None \
            and selected_accuracy < bounds.min_selected_accuracy:
        gated_failures.append(
            f"selected accuracy {selected_accuracy:.4f} is below "
            f"the claimed bound {bounds.min_selected_accuracy:.4f}")
    if bounds.min_coverage is not None and coverage is not None \
            and coverage < bounds.min_coverage:
        gated_failures.append(
            f"pass@k coverage {coverage:.4f} is below the claimed "
            f"bound {bounds.min_coverage:.4f}")
    if bounds.max_mean_regret is not None and mean_regret is not None \
            and mean_regret > bounds.max_mean_regret:
        gated_failures.append(
            f"mean oracle regret {mean_regret:.4f} exceeds the "
            f"claimed bound {bounds.max_mean_regret:.4f}, so the "
            f"verifier keeps worse candidates than the sets offer")
    if bounds.max_coverage_gap is not None \
            and coverage_gap is not None \
            and coverage_gap > bounds.max_coverage_gap:
        gated_failures.append(
            f"coverage gap {coverage_gap:.4f} exceeds the claimed "
            f"bound {bounds.max_coverage_gap:.4f}, so a passing "
            f"candidate was sampled and not kept on that share of "
            f"prompts")
    if bounds.min_rank_correlation is not None \
            and mean_rank_correlation is not None \
            and mean_rank_correlation < bounds.min_rank_correlation:
        gated_failures.append(
            f"verifier rank correlation "
            f"{mean_rank_correlation:.4f} is below the claimed "
            f"bound {bounds.min_rank_correlation:.4f}")
    if bounds.max_selection_inflation is not None \
            and selection_inflation is not None \
            and selection_inflation > bounds.max_selection_inflation:
        gated_failures.append(
            f"selection inflation {selection_inflation:.4f} "
            f"exceeds the claimed bound "
            f"{bounds.max_selection_inflation:.4f}, so the kept "
            f"candidates rank far higher with the verifier than "
            f"their outcomes deliver")
    if bounds.max_duplicate_fraction is not None \
            and duplicate_fraction is not None \
            and duplicate_fraction > bounds.max_duplicate_fraction:
        gated_failures.append(
            f"duplicate fraction {duplicate_fraction:.4f} exceeds "
            f"the claimed bound {bounds.max_duplicate_fraction:.4f}, "
            f"so that share of the budget bought no new candidate")
    if bounds.max_near_duplicate_fraction is not None \
            and near_duplicate_fraction is not None \
            and near_duplicate_fraction \
            > bounds.max_near_duplicate_fraction:
        gated_failures.append(
            f"near duplicate fraction "
            f"{near_duplicate_fraction:.4f} exceeds the claimed "
            f"bound {bounds.max_near_duplicate_fraction:.4f}")
    if bounds.max_total_cost is not None and total_cost is not None \
            and total_cost > bounds.max_total_cost + tolerance \
            + tolerance * abs(bounds.max_total_cost):
        gated_failures.append(
            f"total cost {total_cost:.4f} exceeds the claimed "
            f"bound {bounds.max_total_cost:.4f} at "
            f"{total_candidates} candidates over {len(rows)} prompts")
    if bounds.max_cost_per_prompt is not None \
            and cost_per_prompt is not None \
            and cost_per_prompt > bounds.max_cost_per_prompt \
            + tolerance + tolerance * abs(bounds.max_cost_per_prompt):
        gated_failures.append(
            f"cost per prompt {cost_per_prompt:.4f} exceeds the "
            f"claimed bound {bounds.max_cost_per_prompt:.4f}")

    faults = (
        counts["selection"] + counts["not_in_set"]
        + counts["duplicate_ids"] + counts["wrong_count"]
        + counts["recorded"] + counts["invalid"]
        + len(inconsistent_ids) + len(impossible)
        + len(claim_mismatches))

    reasons: list[str] = []
    if counts["selection"]:
        reasons.append(
            f"{counts['selection']} "
            f"{_plural(counts['selection'], 'prompt', 'prompts')} "
            f"kept a candidate that is not the argmax verifier "
            f"score under the declared tie rule, so selection ran "
            f"on scores other than the ones recorded")
    if counts["not_in_set"]:
        reasons.append(
            f"{counts['not_in_set']} selected "
            f"{_plural(counts['not_in_set'], 'id names', 'ids name')} "
            f"no candidate in the recorded set")
    if counts["duplicate_ids"]:
        reasons.append(
            f"{counts['duplicate_ids']} candidate "
            f"{_plural(counts['duplicate_ids'], 'id', 'ids')} "
            f"repeated inside one prompt, so the kept candidate is "
            f"ambiguous")
    if inconsistent_ids:
        count = len(inconsistent_ids)
        reasons.append(
            f"{count} candidate "
            f"{_plural(count, 'id', 'ids')} carrying more than one "
            f"score or outcome across prompts, so the records join "
            f"scoring passes that were not one verifier")
    if counts["wrong_count"]:
        reasons.append(
            f"{counts['wrong_count']} "
            f"{_plural(counts['wrong_count'], 'prompt', 'prompts')} "
            f"with a candidate count other than the declared "
            f"n of {declared_n}")
    if counts["recorded"]:
        reasons.append(
            f"{counts['recorded']} recorded "
            f"{_plural(counts['recorded'], 'value', 'values')} "
            f"disagreeing with the regret, outcomes, selected "
            f"score, or cost recomputed from the candidate sets, "
            f"largest error {max_recorded_error:.4f}")
    if counts["invalid"]:
        reasons.append(
            f"{counts['invalid']} recorded "
            f"{_plural(counts['invalid'], 'value', 'values')} that "
            f"no outcome in [0, 1] or non-negative regret can take")
    reasons.extend(impossible)
    reasons.extend(claim_mismatches)
    reasons.extend(gated_failures)

    unknown_reasons: list[str] = []
    if checked_tie_rule is None:
        unknown_reasons.append(
            "no tie rule declared, so which tied candidate "
            "selection should keep cannot be checked")
    if missing_outcomes:
        unknown_reasons.append(
            f"{missing_outcomes} candidates carry no true outcome, "
            f"so regret, coverage, and selected accuracy cannot be "
            f"recomputed")
    if require_recorded and missing_recorded:
        unknown_reasons.append(
            f"{missing_recorded} prompts carry no recorded regret, "
            f"outcome, selected score, or cost, so the applied "
            f"selection cannot be checked against the log")
    if thin_prompts:
        unknown_reasons.append(
            f"{thin_prompts} "
            f"{_plural(thin_prompts, 'prompt has', 'prompts have')} "
            f"fewer than {bounds.min_candidates} candidates, and "
            f"best of one is not selection")
    cost_claimed = claims["total_cost"] is not None \
        or bounds.max_total_cost is not None \
        or bounds.max_cost_per_prompt is not None
    if cost_claimed and total_cost is None:
        unknown_reasons.append(
            "a cost claim or bound is made but generation or "
            "verifier costs are missing, so the budget cannot be "
            "recomputed")
    if bounds.max_duplicate_fraction is not None \
            and duplicate_fraction is None:
        unknown_reasons.append(
            "a duplicate bound is claimed but no content keys are "
            "recorded, so duplicate waste cannot be recomputed")
    if bounds.max_near_duplicate_fraction is not None \
            and near_duplicate_fraction is None:
        unknown_reasons.append(
            "a near duplicate bound is claimed but no near "
            "duplicate keys are recorded")
    if (claims["rank_correlation"] is not None
            or bounds.min_rank_correlation is not None) \
            and mean_rank_correlation is None \
            and not missing_outcomes:
        unknown_reasons.append(
            "a rank correlation claim is made but scores or "
            "outcomes are constant within prompts, so no ranking "
            "correlation can be recomputed")
    if len(rows) < bounds.min_prompts:
        unknown_reasons.append(
            f"only {len(rows)} recorded "
            f"{_plural(len(rows), 'prompt', 'prompts')}, below the "
            f"floor of {bounds.min_prompts} for a clean verdict")

    if faults or gated_failures:
        verdict = "unsound"
    elif unknown_reasons:
        verdict = "unknown"
        reasons.extend(unknown_reasons)
    else:
        verdict = "sound"
        suffix = " (recorded values not required)" \
            if not require_recorded else ""
        reasons.append(
            f"selection kept the argmax verifier score under the "
            f"{checked_tie_rule} tie rule across {len(rows)} "
            f"prompts at mean {total_candidates / len(rows):.2f} "
            f"candidates, selected accuracy "
            f"{selected_accuracy:.4f} against pass@k coverage "
            f"{coverage:.4f}, mean regret {mean_regret:.4f}{suffix}")

    worst = tuple(sorted(
        (row for row in per_prompt if row.faults),
        key=lambda row: (-row.faults, row.prompt_id))[:5])
    candidate_counts = [len(prompt.candidates) for prompt in rows]
    return BestOfNSummary(
        name=name,
        verdict=verdict,
        tie_rule=checked_tie_rule,
        declared_n=declared_n,
        pass_threshold=checked_threshold,
        prompts=len(rows),
        candidates=total_candidates,
        mean_candidates=total_candidates / len(rows),
        min_candidates_seen=min(candidate_counts),
        max_candidates_seen=max(candidate_counts),
        missing_outcomes=missing_outcomes,
        missing_recorded=missing_recorded,
        invalid_values=counts["invalid"],
        selection_mismatches=counts["selection"],
        selected_not_in_set=counts["not_in_set"],
        duplicate_candidate_ids=counts["duplicate_ids"],
        candidate_inconsistencies=len(inconsistent_ids),
        wrong_candidate_counts=counts["wrong_count"],
        recorded_mismatches=counts["recorded"],
        max_recorded_error=max_recorded_error,
        impossible_claims=len(impossible),
        claim_mismatches=len(claim_mismatches),
        tied_prompts=tied_prompts,
        selected_accuracy=selected_accuracy,
        coverage=coverage,
        coverage_gap=coverage_gap,
        mean_selected_outcome=mean_selected_outcome,
        mean_oracle_outcome=mean_oracle_outcome,
        mean_candidate_outcome=mean_candidate_outcome,
        mean_regret=mean_regret,
        max_regret=max_regret,
        selection_gain=selection_gain,
        oracle_gain=oracle_gain,
        rank_correlation=mean_rank_correlation,
        pooled_correlation=pooled_correlation,
        mean_selected_percentile=mean_percentile,
        selection_inflation=selection_inflation,
        mean_selected_score=mean_selected_score,
        score_outcome_gap=score_outcome_gap,
        duplicate_candidates=duplicate_candidates,
        duplicate_fraction=duplicate_fraction,
        near_duplicate_candidates=near_duplicate_candidates,
        near_duplicate_fraction=near_duplicate_fraction,
        effective_candidates=effective_candidates,
        total_cost=total_cost,
        cost_per_prompt=cost_per_prompt,
        cost_per_correct_selection=cost_per_correct,
        prompts_with_faults=sum(1 for row in per_prompt if row.faults),
        worst_prompts=worst,
        reasons=tuple(reasons))


def best_of_n_markdown(summary: BestOfNSummary) -> str:
    """Render a best of n audit summary as a markdown table."""
    def number(value: Optional[float]) -> str:
        return f"{value:.4f}" if value is not None else "not recorded"

    lines = [
        f"## Best of n audit: {summary.name}",
        "",
        f"Verdict: **{summary.verdict}**",
        "",
        "| measure | value |",
        "| --- | --- |",
        f"| tie rule | {summary.tie_rule or 'not declared'} |",
        f"| prompts | {summary.prompts} |",
        f"| candidates | {summary.candidates} |",
        f"| mean candidates per prompt | "
        f"{summary.mean_candidates:.2f} |",
        f"| selected accuracy | {number(summary.selected_accuracy)} |",
        f"| pass@k coverage | {number(summary.coverage)} |",
        f"| coverage gap | {number(summary.coverage_gap)} |",
        f"| mean regret | {number(summary.mean_regret)} |",
        f"| mean candidate outcome | "
        f"{number(summary.mean_candidate_outcome)} |",
        f"| selection gain | {number(summary.selection_gain)} |",
        f"| rank correlation | {number(summary.rank_correlation)} |",
        f"| mean selected percentile | "
        f"{number(summary.mean_selected_percentile)} |",
        f"| selection inflation | "
        f"{number(summary.selection_inflation)} |",
        f"| duplicate fraction | "
        f"{number(summary.duplicate_fraction)} |",
        f"| near duplicate fraction | "
        f"{number(summary.near_duplicate_fraction)} |",
        f"| effective candidates | "
        f"{number(summary.effective_candidates)} |",
        f"| total cost | {number(summary.total_cost)} |",
        f"| cost per prompt | {number(summary.cost_per_prompt)} |",
        f"| cost per correct selection | "
        f"{number(summary.cost_per_correct_selection)} |",
        f"| selection mismatches | {summary.selection_mismatches} |",
        f"| recorded mismatches | {summary.recorded_mismatches} |",
        f"| impossible claims | {summary.impossible_claims} |",
        "",
    ]
    for reason in summary.reasons:
        lines.append(f"- {reason}")
    return "\n".join(lines) + "\n"
