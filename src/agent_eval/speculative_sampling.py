"""Speculative sampling audit: the distribution is the claim.

The greedy audit in ``speculative_audit`` can demand identical
text, because greedy speculative decoding should reproduce the
target model token for token. Sampling removes that crutch. Under
sampling, speculative decoding promises something subtler and
stronger than similar text: the emitted token distribution equals
the target distribution exactly, at whatever temperature and
top-p the caller declared. The mechanism is rejection sampling.
A draft token ``x`` drawn from the draft distribution ``q`` is
accepted with probability ``min(1, p(x) / q(x))`` where ``p`` is
the target distribution, and on rejection the token is redrawn
from the residual ``norm(max(0, p - q))``. Done right, the
emitted distribution is ``p`` itself, and the acceptance rate is
not a free parameter either: it equals ``sum(min(p, q))``, which
is one minus the total variation distance between draft and
target. Done wrong, nothing crashes. Outputs still read well,
pass rates barely move, and the sampler quietly serves a
different distribution than the one that was configured, which
is a quality and reproducibility bug that no text comparison can
see because two correct sampled runs also differ.

Each standard failure has a signature this audit checks for.
Accepting every draft token serves ``q`` instead of ``p``.
Redrawing a rejection from the draft, or from the target itself
instead of the residual, overweights the overlap region.
Accepting with a biased ratio moves both the emitted
distribution and the acceptance rate away from the value the
draft and target distributions predict. Verifying against a
target distribution computed at a different temperature than the
declared one, or truncated by a top-p rule the caller did not
declare (or missing one they did), serves a sharpened or
truncated target. A missing bonus token leaves the distribution
intact and quietly gives back the speedup, while a duplicated
bonus token emits a token no distribution produced. So the
audit is a conjunction over constructed scenarios where ``p``
and ``q`` are known exactly: empirical total variation distance
from the emitted counts to ``p`` within a declared tolerance,
a chi-square goodness of fit test so sampling noise is not
mistaken for distortion (or the reverse), observed acceptance
against the theoretical ``sum(min(p, q))``, no emitted token
where ``p`` assigns zero probability, and exactly one bonus
token per fully accepted step. When the emitted distribution
is distorted, counterfactual candidate distributions (the
draft itself, a wrong residual redraw, a tempered target, a
top-p truncated target) are compared against the counts and
the closest one is named, because "distorted" alone does not
tell the serving team which line to fix.

``simulate_speculative_sampling`` is the seeded-fault engine: a
reference implementation of the rejection rule plus named fault
variants, run over caller distributions with a fixed seed, so
the audit can be shown to pass the correct rule and catch each
fault on numbers anyone can reproduce. The simulation models
one draft token per verification step and counts the first
emitted token of each step, which is the position whose target
distribution is ``p``; the bonus token belongs to the next
position and is counted as telemetry, not folded into the
emitted counts, because its distribution is the target at that
next position and mixing positions would audit a mixture nobody
claimed.

Limits, stated plainly: the audit judges caller counts over
scenarios where the true ``p`` and ``q`` are supplied, so it
fits synthetic probes, logged logits replayed offline, and
small-vocabulary heads, not raw production traffic where ``p``
is unknown. Acceptance telemetry must count a single draft
position (the first is the natural choice), because later
positions face different distributions and pooling them breaks
the theoretical rate. Tokens inside one generated sequence are
correlated through context, so counts pooled across positions
of real generations read as more independent evidence than they
are; treat the chi-square value as a gate on constructed probes
and a diagnostic elsewhere. Nothing here runs a model or
drafts a token against a live server.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

__all__ = [
    "SAMPLING_FAULTS",
    "SamplingEquivalenceSummary",
    "SamplingObservation",
    "SamplingScenario",
    "SamplingScenarioSummary",
    "SamplingThresholds",
    "audit_sampling_equivalence",
    "residual_distribution",
    "sampling_equivalence_markdown",
    "simulate_speculative_sampling",
    "tempered_distribution",
    "theoretical_acceptance_rate",
    "top_p_distribution",
    "total_variation_distance",
    "trials_needed_for_tv_tolerance",
]

VERDICTS = ("equivalent", "distorted", "unknown")

SAMPLING_FAULTS = (
    "correct",
    "accept_always",
    "biased_acceptance",
    "wrong_residual_draft",
    "wrong_residual_target",
    "temperature_mismatch",
    "top_p_mismatch",
    "missing_bonus",
    "duplicate_bonus",
)


def _check_distribution(name: str, values: Any) -> tuple:
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise ValueError(f"{name} must be a sequence of probabilities")
    probs = tuple(values)
    if len(probs) < 2:
        raise ValueError(f"{name} must cover at least two tokens")
    for value in probs:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} entries must be numbers")
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"{name} entries must be finite and non-negative")
    total = sum(probs)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"{name} must sum to 1, got {total:.6f}; normalise "
            f"before auditing so the claim being judged is exact")
    return tuple(float(value) for value in probs)


def total_variation_distance(first: Sequence[float],
                             second: Sequence[float]) -> float:
    """Total variation distance: half the L1 gap, in [0, 1].

    Read it as the largest probability any event can gain or
    lose between the two distributions, and as the share of
    emitted tokens that would have to change identity for the
    distributions to match.
    """
    a = _check_distribution("first", first)
    b = _check_distribution("second", second)
    if len(a) != len(b):
        raise ValueError("distributions must cover the same tokens")
    return 0.5 * sum(abs(x - y) for x, y in zip(a, b))


def theoretical_acceptance_rate(target: Sequence[float],
                                draft: Sequence[float]) -> float:
    """Acceptance probability of the correct rejection rule.

    Equals ``sum(min(p, q))``, one minus the total variation
    distance between target and draft. A serving stack reporting
    acceptance far from this value on a known scenario is not
    running the rule it claims, whatever its outputs look like.
    """
    p = _check_distribution("target", target)
    q = _check_distribution("draft", draft)
    if len(p) != len(q):
        raise ValueError("distributions must cover the same tokens")
    return sum(min(x, y) for x, y in zip(p, q))


def residual_distribution(target: Sequence[float],
                          draft: Sequence[float]) -> tuple:
    """The redraw distribution after a rejection.

    ``norm(max(0, p - q))``: exactly the mass the draft
    under-proposes, renormalised. When draft and target agree
    everywhere there is no residual and no rejection either, so
    the target itself is returned as the harmless placeholder.
    """
    p = _check_distribution("target", target)
    q = _check_distribution("draft", draft)
    if len(p) != len(q):
        raise ValueError("distributions must cover the same tokens")
    residual = [max(0.0, x - y) for x, y in zip(p, q)]
    total = sum(residual)
    if total <= 0:
        return p
    return tuple(value / total for value in residual)


def tempered_distribution(probabilities: Sequence[float],
                          temperature: float) -> tuple:
    """The distribution a temperature change actually serves.

    Raising ``p`` to ``1 / temperature`` and renormalising is
    what applying temperature to logits does to probabilities,
    so this is the counterfactual for a stack that verifies
    against a target computed at the wrong temperature.
    """
    p = _check_distribution("probabilities", probabilities)
    if isinstance(temperature, bool) or not isinstance(
            temperature, (int, float)):
        raise ValueError("temperature must be a number")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    scaled = [value ** (1.0 / temperature) for value in p]
    total = sum(scaled)
    return tuple(value / total for value in scaled)


def top_p_distribution(probabilities: Sequence[float],
                       top_p: float) -> tuple:
    """The distribution after nucleus truncation and renormalising.

    Keeps the smallest set of highest-probability tokens whose
    cumulative mass reaches ``top_p``, zeroes the rest, and
    renormalises. The counterfactual for a stack applying a
    top-p rule the caller did not declare, or dropping one
    they did.
    """
    p = _check_distribution("probabilities", probabilities)
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
        raise ValueError("top_p must be a number")
    if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    order = sorted(range(len(p)), key=lambda i: -p[i])
    kept = [0.0] * len(p)
    cumulative = 0.0
    for index in order:
        kept[index] = p[index]
        cumulative += p[index]
        if cumulative >= top_p:
            break
    total = sum(kept)
    return tuple(value / total for value in kept)


def trials_needed_for_tv_tolerance(
        target: Sequence[float], max_tv: float = 0.02) -> int:
    """Emitted tokens for sampling noise alone to stay under half
    the tolerance, in expectation.

    The expected total variation distance between an empirical
    distribution over ``n`` draws and the true ``p`` is about
    ``0.5 * sum(sqrt(2 p (1 - p) / (pi n)))``. Solving for the
    ``n`` where that expectation reaches ``max_tv / 2`` gives a
    planning floor: below it, a correct implementation can fail
    the tolerance on noise alone and the audit rightly reads
    unknown rather than equivalent.
    """
    p = _check_distribution("target", target)
    if isinstance(max_tv, bool) or not isinstance(max_tv, (int, float)):
        raise ValueError("max_tv must be a number")
    if not math.isfinite(max_tv) or not 0.0 < max_tv < 1.0:
        raise ValueError("max_tv must be in (0, 1)")
    scale = 0.5 * sum(math.sqrt(2.0 * value * (1.0 - value) / math.pi)
                      for value in p)
    return max(1, math.ceil((scale / (max_tv / 2.0)) ** 2))


@dataclass(frozen=True)
class SamplingScenario:
    """One constructed position with known target and draft laws.

    ``target`` is the distribution the caller declared, after
    temperature and top-p have been applied exactly once, and
    ``draft`` is what the draft model proposes at the same
    position. Both cover the same token list in the same order.
    """

    name: str
    target: tuple
    draft: tuple

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        target = _check_distribution("target", self.target)
        draft = _check_distribution("draft", self.draft)
        if len(target) != len(draft):
            raise ValueError(
                "target and draft must cover the same tokens")
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "draft", draft)


@dataclass(frozen=True)
class SamplingObservation:
    """Counts from running one scenario through a sampler.

    ``emitted_counts`` tallies the first emitted token of each
    verification step over the scenario token list.
    ``draft_proposed`` and ``draft_accepted`` count the single
    audited draft position across steps. ``all_accepted_steps``
    counts steps where every draft token was accepted and
    ``bonus_tokens`` the bonus tokens emitted on those steps;
    ``bonus_tokens`` may be None when the stack does not report
    it, which reads unknown, never equivalent.
    """

    scenario: SamplingScenario
    emitted_counts: tuple
    draft_proposed: int
    draft_accepted: int
    all_accepted_steps: int = 0
    bonus_tokens: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.scenario, SamplingScenario):
            raise ValueError("scenario must be a SamplingScenario")
        counts = tuple(self.emitted_counts)
        if len(counts) != len(self.scenario.target):
            raise ValueError(
                "emitted_counts must cover the scenario tokens")
        for value in counts:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("emitted_counts entries must be ints")
            if value < 0:
                raise ValueError(
                    "emitted_counts entries must not be negative")
        if sum(counts) < 1:
            raise ValueError("emitted_counts must not be all zero")
        object.__setattr__(self, "emitted_counts", counts)
        for name in ("draft_proposed", "draft_accepted",
                     "all_accepted_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must not be negative")
        if self.draft_proposed < 1:
            raise ValueError("draft_proposed must be at least 1")
        if self.draft_accepted > self.draft_proposed:
            raise ValueError(
                "draft_accepted cannot exceed draft_proposed")
        if self.bonus_tokens is not None:
            if isinstance(self.bonus_tokens, bool) or not isinstance(
                    self.bonus_tokens, int):
                raise ValueError("bonus_tokens must be an int or None")
            if self.bonus_tokens < 0:
                raise ValueError("bonus_tokens must not be negative")


@dataclass(frozen=True)
class SamplingThresholds:
    """Decision rules, meant to be set before looking at results.

    ``max_tv`` is the largest total variation distance from the
    target that still counts as serving the declared
    distribution, judged as an effect size: a statistically
    significant wobble inside the tolerance is equivalent, and
    a gap beyond it needs chi-square support at ``alpha`` before
    it convicts, so noise alone cannot. ``acceptance_tolerance``
    applies the same effect-size-plus-significance rule to the
    acceptance rate against its theoretical value.
    ``min_emitted`` per scenario and ``min_scenarios`` gate the
    equivalent verdict only.
    """

    max_tv: float = 0.02
    acceptance_tolerance: float = 0.02
    alpha: float = 0.001
    min_emitted: int = 10000
    min_scenarios: int = 2

    def __post_init__(self) -> None:
        for name in ("max_tv", "acceptance_tolerance", "alpha"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(
                    value, (int, float)):
                raise ValueError(f"{name} must be a number")
            if not math.isfinite(value) or not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        for name in ("min_emitted", "min_scenarios"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int")
            if value < 1:
                raise ValueError(f"{name} must be at least 1")


def _draw(rng: random.Random, probabilities: Sequence[float]) -> int:
    roll = rng.random()
    cumulative = 0.0
    for index, value in enumerate(probabilities):
        cumulative += value
        if roll < cumulative:
            return index
    return len(probabilities) - 1


def simulate_speculative_sampling(
        scenario: SamplingScenario, trials: int, seed: int,
        fault: str = "correct") -> SamplingObservation:
    """Run the rejection rule, or one named fault, over a scenario.

    Deterministic for a given seed. One draft token is proposed
    per step, so a fully accepted step is an accepted draft
    token and should emit exactly one bonus token. Faults:
    ``accept_always`` serves the draft distribution;
    ``biased_acceptance`` accepts half of the draft tokens the
    correct rule would reject, on top of the correct rule; ``wrong_residual_draft`` and
    ``wrong_residual_target`` redraw rejections from the draft
    or the target instead of the residual;
    ``temperature_mismatch`` verifies against the target
    sharpened to temperature 0.7 relative to the declared one;
    ``top_p_mismatch`` verifies against the target truncated at
    top-p 0.9; ``missing_bonus`` and ``duplicate_bonus`` keep
    the distribution exact and break the bonus contract.
    """
    if not isinstance(scenario, SamplingScenario):
        raise ValueError("scenario must be a SamplingScenario")
    if isinstance(trials, bool) or not isinstance(trials, int):
        raise ValueError("trials must be an int")
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if fault not in SAMPLING_FAULTS:
        raise ValueError(
            f"fault must be one of {SAMPLING_FAULTS}, got {fault!r}")
    rng = random.Random(seed)
    target, draft = scenario.target, scenario.draft
    verify = target
    if fault == "temperature_mismatch":
        verify = tempered_distribution(target, 0.7)
    elif fault == "top_p_mismatch":
        verify = top_p_distribution(target, 0.9)
    residual = residual_distribution(verify, draft)
    counts = [0] * len(target)
    accepted = 0
    for _ in range(trials):
        token = _draw(rng, draft)
        if fault == "accept_always":
            counts[token] += 1
            accepted += 1
            continue
        ratio = (verify[token] / draft[token]
                 if draft[token] > 0 else 1.0)
        accept_probability = min(1.0, ratio)
        if fault == "biased_acceptance":
            accept_probability += 0.5 * (1.0 - accept_probability)
        if rng.random() < accept_probability:
            counts[token] += 1
            accepted += 1
        elif fault == "wrong_residual_draft":
            counts[_draw(rng, draft)] += 1
        elif fault == "wrong_residual_target":
            counts[_draw(rng, target)] += 1
        else:
            counts[_draw(rng, residual)] += 1
    bonus = accepted
    if fault == "missing_bonus":
        bonus = 0
    elif fault == "duplicate_bonus":
        bonus = 2 * accepted
    return SamplingObservation(
        scenario=scenario, emitted_counts=tuple(counts),
        draft_proposed=trials, draft_accepted=accepted,
        all_accepted_steps=accepted, bonus_tokens=bonus)


def _regularised_gamma_q(a: float, x: float) -> float:
    """Upper regularised incomplete gamma Q(a, x).

    Series expansion below ``a + 1`` and a continued fraction
    above it, the standard split; enough for chi-square tail
    probabilities at the precisions an audit gate needs.
    """
    if x < 0 or a <= 0:
        raise ValueError("gamma arguments out of range")
    if x == 0:
        return 1.0
    log_factor = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        n = 1
        while n < 1000:
            term *= x / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
            n += 1
        return max(0.0, min(1.0, 1.0 - total * math.exp(log_factor)))
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if b else 1.0 / tiny
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return max(0.0, min(1.0, math.exp(log_factor) * h))


def _chi_square(counts: Sequence[int],
                probabilities: Sequence[float]) -> tuple:
    """Chi-square statistic and p-value against ``probabilities``.

    Cells expecting fewer than five draws are merged into one
    tail cell so the asymptotic p-value stays honest on
    long-tail distributions; degrees of freedom follow the
    merged cell count.
    """
    n = sum(counts)
    cells = []
    tail_observed = 0
    tail_expected = 0.0
    for count, probability in zip(counts, probabilities):
        expected = n * probability
        if expected < 5.0:
            tail_observed += count
            tail_expected += expected
        else:
            cells.append((count, expected))
    if tail_expected > 0:
        cells.append((tail_observed, tail_expected))
    statistic = sum((observed - expected) ** 2 / expected
                    for observed, expected in cells if expected > 0)
    degrees = max(1, len(cells) - 1)
    p_value = _regularised_gamma_q(degrees / 2.0, statistic / 2.0)
    return statistic, p_value


def _candidate_distributions(scenario: SamplingScenario) -> dict:
    """Emitted laws the standard faults would serve, for attribution."""
    target, draft = scenario.target, scenario.draft
    overlap = [min(x, y) for x, y in zip(target, draft)]
    rejection_mass = 1.0 - sum(overlap)
    candidates = {
        "accept_always (draft served as target)": draft,
        "wrong_residual_draft": tuple(
            base + rejection_mass * value
            for base, value in zip(overlap, draft)),
        "wrong_residual_target": tuple(
            base + rejection_mass * value
            for base, value in zip(overlap, target)),
        "temperature_mismatch (target at 0.7x declared temperature)":
            tempered_distribution(target, 0.7),
        "temperature_mismatch (target at 1.4x declared temperature)":
            tempered_distribution(target, 1.4),
        "top_p_mismatch (target truncated at top-p 0.9)":
            top_p_distribution(target, 0.9),
    }
    return candidates


@dataclass
class SamplingScenarioSummary:
    """One scenario judged: distance, acceptance, bonus, verdict."""

    scenario: str
    emitted: int
    tv_distance: float
    expected_noise_tv: float
    chi_square: float
    chi_square_p: float
    acceptance_rate: float
    theoretical_acceptance: float
    bonus_per_all_accepted: Optional[float]
    suspected_fault: Optional[str]
    verdict: str
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "emitted": self.emitted,
            "tv_distance": self.tv_distance,
            "expected_noise_tv": self.expected_noise_tv,
            "chi_square": self.chi_square,
            "chi_square_p": self.chi_square_p,
            "acceptance_rate": self.acceptance_rate,
            "theoretical_acceptance": self.theoretical_acceptance,
            "bonus_per_all_accepted": self.bonus_per_all_accepted,
            "suspected_fault": self.suspected_fault,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
        }


@dataclass
class SamplingEquivalenceSummary:
    """The audit result across scenarios."""

    implementation: str
    verdict: str
    scenarios: int
    worst_tv_distance: float
    by_scenario: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "implementation": self.implementation,
            "verdict": self.verdict,
            "scenarios": self.scenarios,
            "worst_tv_distance": self.worst_tv_distance,
            "by_scenario": [row.to_dict() for row in self.by_scenario],
            "reasons": list(self.reasons),
        }


def _audit_scenario(observation: SamplingObservation,
                    limits: SamplingThresholds
                    ) -> SamplingScenarioSummary:
    scenario = observation.scenario
    target, draft = scenario.target, scenario.draft
    counts = observation.emitted_counts
    n = sum(counts)
    empirical = tuple(count / n for count in counts)
    tv = total_variation_distance(empirical, target)
    expected_noise = 0.5 * sum(
        math.sqrt(2.0 * value * (1.0 - value) / (math.pi * n))
        for value in target)
    chi_square, chi_p = _chi_square(counts, target)
    theoretical = theoretical_acceptance_rate(target, draft)
    acceptance = (observation.draft_accepted
                  / observation.draft_proposed)
    acceptance_gap = abs(acceptance - theoretical)
    acceptance_se = math.sqrt(
        theoretical * (1.0 - theoretical)
        / observation.draft_proposed) if 0 < theoretical < 1 else 0.0
    acceptance_z = (acceptance_gap / acceptance_se
                    if acceptance_se > 0 else 0.0)
    bonus_per = None
    if observation.bonus_tokens is not None:
        if observation.all_accepted_steps > 0:
            bonus_per = (observation.bonus_tokens
                         / observation.all_accepted_steps)
        else:
            bonus_per = float(observation.bonus_tokens)

    reasons: list[str] = []
    distorted = False
    unknown = False

    impossible = [index for index, (count, probability)
                  in enumerate(zip(counts, target))
                  if count > 0 and probability == 0.0]
    if impossible:
        distorted = True
        reasons.append(
            f"emitted tokens at indices {impossible} where the "
            f"target assigns zero probability: no correct "
            f"rejection rule can emit them, check support handling "
            f"in the acceptance ratio and the residual")
    if tv > limits.max_tv and chi_p < limits.alpha:
        distorted = True
        reasons.append(
            f"emitted distribution sits {tv:.4f} total variation "
            f"from the target over {n} tokens, beyond tolerance "
            f"{limits.max_tv:.4f} with chi-square p={chi_p:.3g}; "
            f"sampling noise alone expects about "
            f"{expected_noise:.4f}, so the sampler is serving a "
            f"different distribution than declared")
    elif tv > limits.max_tv:
        unknown = True
        reasons.append(
            f"emitted distribution sits {tv:.4f} total variation "
            f"from the target, beyond tolerance {limits.max_tv:.4f}, "
            f"but chi-square p={chi_p:.3g} does not convict at "
            f"alpha {limits.alpha:g}; more emitted tokens decide it")
    else:
        reasons.append(
            f"emitted distribution {tv:.4f} total variation from "
            f"the target over {n} tokens (noise alone expects "
            f"about {expected_noise:.4f}, chi-square p={chi_p:.3g}), "
            f"inside tolerance {limits.max_tv:.4f}")
    if n < limits.min_emitted:
        unknown = True
        reasons.append(
            f"only {n} emitted tokens, below the minimum "
            f"{limits.min_emitted} for an equivalence verdict; "
            f"about {trials_needed_for_tv_tolerance(target, limits.max_tv)} "
            f"tokens put expected noise under half the tolerance "
            f"for this target")

    if (acceptance_gap > limits.acceptance_tolerance
            and acceptance_z > 3.29):
        distorted = True
        reasons.append(
            f"acceptance {acceptance:.4f} against the theoretical "
            f"{theoretical:.4f} the draft and target distributions "
            f"predict (gap {acceptance_gap:.4f}, z={acceptance_z:.1f}): "
            f"the acceptance ratio being run is not "
            f"min(1, p(x) / q(x)) for the declared distributions")
    else:
        reasons.append(
            f"acceptance {acceptance:.4f} against theoretical "
            f"{theoretical:.4f} (gap {acceptance_gap:.4f}, "
            f"z={acceptance_z:.1f})")

    if observation.bonus_tokens is None:
        unknown = True
        reasons.append(
            "bonus token telemetry was not reported, so the bonus "
            "contract is unjudged; a missing bonus token leaves "
            "the distribution exact and quietly returns the "
            "speedup, and only the count can see it")
    elif observation.all_accepted_steps == 0:
        if observation.bonus_tokens > 0:
            distorted = True
            reasons.append(
                f"{observation.bonus_tokens} bonus tokens with no "
                f"fully accepted step to earn them")
        else:
            unknown = True
            reasons.append(
                "no fully accepted step occurred, so the bonus "
                "contract is unexercised in this scenario")
    elif bonus_per != 1.0:
        distorted = True
        if bonus_per < 1.0:
            reasons.append(
                f"bonus tokens per fully accepted step "
                f"{bonus_per:.3f}, below the contracted 1: the "
                f"distribution stays exact while tokens per step "
                f"and the speedup quietly shrink")
        else:
            reasons.append(
                f"bonus tokens per fully accepted step "
                f"{bonus_per:.3f}, above the contracted 1: extra "
                f"tokens are being emitted that no target "
                f"distribution produced")
    else:
        reasons.append(
            f"exactly one bonus token per fully accepted step "
            f"over {observation.all_accepted_steps} such steps")

    suspected = None
    if tv > limits.max_tv:
        scored = sorted(
            (total_variation_distance(empirical, candidate), name)
            for name, candidate
            in _candidate_distributions(scenario).items())
        closest_tv, closest_name = scored[0]
        if closest_tv < 0.5 * tv:
            suspected = closest_name
            reasons.append(
                f"closest counterfactual is {closest_name}, "
                f"{closest_tv:.4f} total variation from the "
                f"emitted counts against {tv:.4f} for the declared "
                f"target; start the fix there")

    verdict = ("distorted" if distorted
               else "unknown" if unknown else "equivalent")
    return SamplingScenarioSummary(
        scenario=scenario.name, emitted=n, tv_distance=tv,
        expected_noise_tv=expected_noise, chi_square=chi_square,
        chi_square_p=chi_p, acceptance_rate=acceptance,
        theoretical_acceptance=theoretical,
        bonus_per_all_accepted=bonus_per, suspected_fault=suspected,
        verdict=verdict, reasons=reasons)


def audit_sampling_equivalence(
        implementation: str,
        observations: Sequence[SamplingObservation],
        thresholds: Optional[SamplingThresholds] = None
        ) -> SamplingEquivalenceSummary:
    """Audit one sampler against the distribution it declares.

    Distorted if any scenario convicts on distance, acceptance,
    support, or the bonus contract. Equivalent only when every
    scenario clears every check with enough emitted tokens and
    enough scenarios, because one friendly draft-target pair
    cannot clear a rejection rule for the peaked and flat cases
    where its faults actually show.
    """
    if not isinstance(implementation, str) or not implementation:
        raise ValueError("implementation must be a non-empty string")
    limits = thresholds or SamplingThresholds()
    rows = list(observations)
    if not rows:
        raise ValueError("observations must not be empty")
    seen = set()
    for row in rows:
        if not isinstance(row, SamplingObservation):
            raise ValueError(
                "observations must be SamplingObservation values")
        if row.scenario.name in seen:
            raise ValueError(
                f"duplicate scenario: {row.scenario.name!r}")
        seen.add(row.scenario.name)

    by_scenario = [_audit_scenario(row, limits) for row in rows]
    reasons: list[str] = []
    for row in by_scenario:
        reasons.extend(
            f"{row.scenario}: {reason}" for reason in row.reasons)
    worst_tv = max(row.tv_distance for row in by_scenario)

    if any(row.verdict == "distorted" for row in by_scenario):
        verdict = "distorted"
        guilty = [row.scenario for row in by_scenario
                  if row.verdict == "distorted"]
        reasons.append(
            f"distorted in scenario(s) {', '.join(guilty)}: the "
            f"sampler is not serving the declared target "
            f"distribution, whatever the pass rate says")
    elif (all(row.verdict == "equivalent" for row in by_scenario)
          and len(by_scenario) >= limits.min_scenarios):
        verdict = "equivalent"
        reasons.append(
            f"every scenario clears distance, acceptance, support, "
            f"and bonus checks; worst total variation "
            f"{worst_tv:.4f} against tolerance {limits.max_tv:.4f}")
    else:
        verdict = "unknown"
        if len(by_scenario) < limits.min_scenarios:
            reasons.append(
                f"only {len(by_scenario)} scenario(s), below the "
                f"minimum {limits.min_scenarios}: one draft-target "
                f"pair cannot clear a rejection rule")
        unclear = [row.scenario for row in by_scenario
                   if row.verdict == "unknown"]
        if unclear:
            reasons.append(
                f"undecided scenario(s) {', '.join(unclear)}; see "
                f"the per-scenario reasons for what is missing")

    return SamplingEquivalenceSummary(
        implementation=implementation, verdict=verdict,
        scenarios=len(by_scenario), worst_tv_distance=worst_tv,
        by_scenario=by_scenario, reasons=reasons)


def sampling_equivalence_markdown(
        summary: SamplingEquivalenceSummary) -> str:
    """Render the audit for a pull request or report."""
    lines = [
        f"## Speculative sampling audit: {summary.implementation}",
        "",
        f"Verdict: **{summary.verdict}**, {summary.scenarios} "
        f"scenario(s), worst total variation "
        f"{summary.worst_tv_distance:.4f}.",
        "",
        "| scenario | emitted | TV to target | noise TV | "
        "chi-square p | acceptance (theoretical) | bonus per "
        "all-accepted | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in summary.by_scenario:
        bonus = ("not reported" if row.bonus_per_all_accepted is None
                 else f"{row.bonus_per_all_accepted:.3f}")
        lines.append(
            f"| {row.scenario} | {row.emitted} | "
            f"{row.tv_distance:.4f} | {row.expected_noise_tv:.4f} | "
            f"{row.chi_square_p:.3g} | {row.acceptance_rate:.4f} "
            f"({row.theoretical_acceptance:.4f}) | {bonus} | "
            f"{row.verdict} |")
        if row.suspected_fault:
            lines.append(
                f"| suspected fault | {row.suspected_fault} | | | "
                f"| | | |")
    lines += ["", *[f"- {reason}" for reason in summary.reasons], ""]
    return "\n".join(lines)
