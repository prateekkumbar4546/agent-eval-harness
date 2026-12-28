"""Gradient norm spike audit: stable training, proven from the log.

Training runs are usually declared stable from a loss curve that
looks smooth at the logging interval and a final checkpoint that
scores well. Both can hide the event that matters. A gradient norm
spike is a step where the update direction and size are dominated
by one batch, a bad shard, a loss scale failure, or an instability
the optimiser then has to climb out of. The loss may recover, in
which case the run paid steps relearning what the spike damaged,
or it may settle higher, in which case every later checkpoint is
built on the damage. A mean norm over the run sees none of this,
and neither does a fixed threshold on the raw norm: healthy norms
differ by orders of magnitude across models, batch sizes, and
training stages, and they drift as the learning rate decays.

So the audit judges each logged step against its own recent past.
The baseline is the median norm over a trailing window of logged
steps, which a single spike cannot move, and a step is a spike
when its pre-clip norm reaches a multiple of that baseline.
Consecutive spike steps form one episode, because a three step
excursion is one event, not three independent ones. Each episode
is then judged on what happened next: whether the norm returned
near baseline inside a recovery window, and whether the loss
after the episode stayed elevated against the loss before it.
A spike whose loss never heals is divergence with a timestamp.
A spike that heals is still counted, because the spike rate over
judged steps, with a Wilson interval, is the difference between
an unlucky batch and a run that spikes as a habit.

Clipping changes what a spike means, and the audit keeps the two
questions separate. Detection uses the pre-clip norm, because
that is the optimisation event. Severity uses the effective norm
after clipping when the clip threshold is supplied: a 50x spike
clipped to 1.2x baseline never reached the weights, while the
same spike unclipped did. A severe spike whose clipping state or
clip threshold is unknown cannot be cleared, because mitigation
that is not measured is where damage hides. The clipped share of
the whole run is judged too. A run clipped on a quarter of its
steps is not running the learning rate schedule it declares; the
clip bound is setting the step size, and the schedule on paper is
fiction.

Two quiet failures round out the audit. A long run of exactly
zero norms is not stability, it is frozen training: a dead data
pipeline, a loss scale underflow, or gradients that stopped
flowing, all of which produce a beautifully flat loss curve.
And a slow explosion escapes any spike detector, because the
trailing baseline rises with it, so the median norm late in the
run is compared with the median early in the run and a large
growth ratio is flagged even when no single step spiked.

Limits, stated plainly: the audit sees logged steps only, so a
spike between logging intervals is invisible, and every window
here counts logged steps, not optimiser steps. Subsampled logs
need thresholds chosen for that cadence. Spike steps inside an
episode are correlated, so the Wilson interval on the spike rate
treats them as more independent than they are and reads narrower
than the evidence deserves; the episode count ships next to it.
Loss elevation is relative to the pre-episode median, so it
needs a positive loss on a comparable scale before and after,
and a curriculum change or data phase boundary inside the
recovery window can look like damage. The baseline window
adapts to genuine regime changes, which is the point, but it
also means a run that gets steadily worse at a steady ratio
under the spike multiple is judged by the growth ratio alone.
Nothing here trains a model or reads a checkpoint; it judges
caller telemetry, step by step.
"""

from __future__ import annotations

import bisect
import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .accounting import percentile
from .stats import wilson_interval

__all__ = [
    "GradientStep",
    "GradientSummary",
    "GradientThresholds",
    "SpikeEpisode",
    "audit_gradient_norms",
    "gradient_markdown",
    "steps_needed_for_spike_rate",
]

VERDICTS = ("stable", "unstable", "diverged", "unknown")


def _check_number(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")


def _check_count(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


@dataclass(frozen=True)
class GradientStep:
    """One logged training step.

    ``grad_norm`` is the pre-clip global gradient norm, the value
    before any clipping rescales it; post-clip norms hide exactly
    the spikes this audit exists to find. It may be zero, which is
    judged as possible frozen training, or non-finite, which is
    divergence and is counted rather than refused. ``loss`` is the
    training loss at the same step, or None when it was not
    logged; episode damage can only be judged where loss exists
    on both sides of the episode. ``clipped`` records whether
    clipping actually rescaled this step, or None when the logger
    does not say.
    """

    step: int
    grad_norm: float
    loss: Optional[float] = None
    clipped: Optional[bool] = None

    def __post_init__(self) -> None:
        _check_count("step", self.step, 0)
        _check_number("grad_norm", self.grad_norm)
        if math.isfinite(self.grad_norm) and self.grad_norm < 0:
            raise ValueError("grad_norm must not be negative")
        if self.loss is not None:
            _check_number("loss", self.loss)
        if self.clipped is not None and not isinstance(
                self.clipped, bool):
            raise ValueError("clipped must be a bool or None")


@dataclass(frozen=True)
class GradientThresholds:
    """Decision rules, meant to be set before looking at results.

    A step spikes when its pre-clip norm reaches ``spike_ratio``
    times the median norm of the trailing ``baseline_window``
    logged steps, judged only once ``min_baseline`` finite norms
    precede it, so warmup transients are unjudged rather than
    flagged. An episode is severe when its effective peak ratio,
    after clipping where the clip threshold is known, reaches
    ``severe_ratio``. Recovery means the norm returns to within
    ``recovery_ratio`` of the episode baseline inside
    ``recovery_window`` logged steps, with the median loss over
    that window no more than ``max_loss_elevation`` above the
    median loss over the ``loss_window`` steps before the
    episode. ``max_spike_rate`` bounds spike steps per judged
    step on the Wilson interval, and a stable verdict needs at
    least ``min_judged_steps`` judged steps. ``max_clipped_share``
    bounds the share of measured steps that were clipped,
    ``max_zero_run`` the longest run of exactly zero norms, and
    ``max_growth_ratio`` the late to early median norm ratio that
    catches a slow explosion no single step reveals.
    """

    baseline_window: int = 200
    min_baseline: int = 50
    spike_ratio: float = 5.0
    severe_ratio: float = 20.0
    recovery_ratio: float = 1.5
    recovery_window: int = 50
    loss_window: int = 20
    max_loss_elevation: float = 0.10
    max_spike_rate: float = 0.01
    min_judged_steps: int = 400
    max_clipped_share: float = 0.25
    max_zero_run: int = 10
    max_growth_ratio: float = 10.0
    confidence: float = 0.95

    def __post_init__(self) -> None:
        for name in ("baseline_window", "min_baseline",
                     "recovery_window", "loss_window",
                     "min_judged_steps", "max_zero_run"):
            _check_count(name, getattr(self, name), 1)
        if self.min_baseline > self.baseline_window:
            raise ValueError(
                "min_baseline cannot exceed baseline_window: no "
                "step could ever be judged")
        for name in ("spike_ratio", "severe_ratio",
                     "recovery_ratio", "max_growth_ratio"):
            _check_number(name, getattr(self, name))
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.recovery_ratio < 1.0:
            raise ValueError("recovery_ratio must be at least 1")
        if self.spike_ratio <= self.recovery_ratio:
            raise ValueError(
                "spike_ratio must exceed recovery_ratio")
        if self.severe_ratio <= self.spike_ratio:
            raise ValueError(
                "severe_ratio must exceed spike_ratio")
        if self.max_growth_ratio <= 1.0:
            raise ValueError("max_growth_ratio must exceed 1")
        _check_number("max_loss_elevation", self.max_loss_elevation)
        if (not math.isfinite(self.max_loss_elevation)
                or self.max_loss_elevation <= 0):
            raise ValueError("max_loss_elevation must be positive")
        for name in ("max_spike_rate", "max_clipped_share"):
            value = getattr(self, name)
            _check_number(name, value)
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        _check_number("confidence", self.confidence)
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1")


def steps_needed_for_spike_rate(
        max_spike_rate: float = 0.01,
        confidence: float = 0.95) -> int:
    """Smallest spike-free judged sample whose rate interval clears.

    With no spike steps at all, ruling out a spike rate above the
    tolerance still takes a real log: 381 judged steps for the
    default 0.01 at 95 percent confidence, on top of the baseline
    steps before judging starts. A planning floor, not a logging
    recommendation: any observed spike needs more judged steps
    than this, and clustered spike steps need more still.
    """
    _check_number("max_spike_rate", max_spike_rate)
    if not 0.0 < max_spike_rate < 1.0:
        raise ValueError(
            f"max_spike_rate must be in (0, 1), "
            f"got {max_spike_rate!r}")
    _check_number("confidence", confidence)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    n = 1
    while wilson_interval(0, n, confidence)[1] > max_spike_rate:
        n += 1
    return n


@dataclass
class SpikeEpisode:
    """One run of consecutive spike steps and what followed it.

    ``peak_ratio`` is the pre-clip peak against its trailing
    baseline; ``effective_peak_ratio`` applies the clip threshold
    when one was supplied and the peak step was clipped, and is
    None when a clipped peak cannot be priced without it.
    ``recovered`` is True when the norm returned near baseline
    inside the recovery window without sustained loss elevation,
    False when the full window was observed and it did not, and
    None when the log ends before the window closes, so recovery
    is censored rather than assumed. ``loss_elevation`` is the
    sustained change, median loss after against median loss
    before; ``peak_loss_elevation`` is the worst single logged
    loss after the episode on the same scale. Either is None
    when loss was not logged on both sides, or the pre-episode
    median is not positive and a relative change means nothing.
    """

    start_step: int
    end_step: int
    spike_steps: int
    peak_step: int
    peak_norm: float
    baseline_at_peak: float
    peak_ratio: float
    effective_peak_ratio: Optional[float]
    severe: bool
    clipped_at_peak: Optional[bool]
    pre_loss_median: Optional[float]
    post_loss_median: Optional[float]
    loss_elevation: Optional[float]
    peak_loss_elevation: Optional[float]
    recovered: Optional[bool]
    recovery_steps: Optional[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_step": self.start_step,
            "end_step": self.end_step,
            "spike_steps": self.spike_steps,
            "peak_step": self.peak_step,
            "peak_norm": self.peak_norm,
            "baseline_at_peak": self.baseline_at_peak,
            "peak_ratio": self.peak_ratio,
            "effective_peak_ratio": self.effective_peak_ratio,
            "severe": self.severe,
            "clipped_at_peak": self.clipped_at_peak,
            "pre_loss_median": self.pre_loss_median,
            "post_loss_median": self.post_loss_median,
            "loss_elevation": self.loss_elevation,
            "peak_loss_elevation": self.peak_loss_elevation,
            "recovered": self.recovered,
            "recovery_steps": self.recovery_steps,
        }


@dataclass
class GradientSummary:
    """The audit result: verdict, spike rate, episodes, clip share."""

    run: str
    verdict: str
    steps: int
    judged_steps: int
    first_step: int
    last_step: int
    median_norm: Optional[float]
    p95_norm: Optional[float]
    max_norm: Optional[float]
    spike_steps: int
    spike_rate: Optional[float]
    spike_rate_interval: Optional[tuple]
    episodes: list = field(default_factory=list)
    severe_episodes: int = 0
    unrecovered_episodes: int = 0
    censored_episodes: int = 0
    nonfinite_steps: int = 0
    zero_steps: int = 0
    longest_zero_run: int = 0
    clipped_measured: int = 0
    clipped_share: Optional[float] = None
    growth_ratio: Optional[float] = None
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run": self.run,
            "verdict": self.verdict,
            "steps": self.steps,
            "judged_steps": self.judged_steps,
            "first_step": self.first_step,
            "last_step": self.last_step,
            "median_norm": self.median_norm,
            "p95_norm": self.p95_norm,
            "max_norm": self.max_norm,
            "spike_steps": self.spike_steps,
            "spike_rate": self.spike_rate,
            "spike_rate_interval": (
                list(self.spike_rate_interval)
                if self.spike_rate_interval is not None else None),
            "episodes": [row.to_dict() for row in self.episodes],
            "severe_episodes": self.severe_episodes,
            "unrecovered_episodes": self.unrecovered_episodes,
            "censored_episodes": self.censored_episodes,
            "nonfinite_steps": self.nonfinite_steps,
            "zero_steps": self.zero_steps,
            "longest_zero_run": self.longest_zero_run,
            "clipped_measured": self.clipped_measured,
            "clipped_share": self.clipped_share,
            "growth_ratio": self.growth_ratio,
            "reasons": list(self.reasons),
        }


def _finite_losses(rows: Sequence[GradientStep]) -> list:
    return [r.loss for r in rows
            if r.loss is not None and math.isfinite(r.loss)]


def _build_episode(rows, start, end, ratios, baselines,
                   limits, clip_norm) -> SpikeEpisode:
    peak_index = max(range(start, end + 1),
                     key=lambda i: ratios[i])
    peak = rows[peak_index]
    baseline = baselines[peak_index]
    effective = None
    if peak.clipped is False:
        effective = ratios[peak_index]
    elif peak.clipped is True and clip_norm is not None:
        effective = min(peak.grad_norm, clip_norm) / baseline
    elif peak.clipped is None and clip_norm is not None:
        # The threshold alone prices the worst case: whether or
        # not the logger recorded it, a norm past the threshold
        # is rescaled to it by a working clipper. The audit does
        # not assume the clipper worked, so this stays unknown
        # unless the norm never reached the threshold at all.
        if peak.grad_norm <= clip_norm:
            effective = ratios[peak_index]
    severe = (effective is not None
              and effective >= limits.severe_ratio)

    pre_losses = _finite_losses(
        rows[max(0, start - limits.loss_window):start])
    post_rows = rows[end + 1:end + 1 + limits.recovery_window]
    post_losses = _finite_losses(post_rows)
    pre_median = (statistics.median(pre_losses)
                  if pre_losses else None)
    post_median = (statistics.median(post_losses)
                   if post_losses else None)
    loss_elevation = None
    peak_loss_elevation = None
    if (pre_median is not None and pre_median > 0
            and post_median is not None):
        loss_elevation = post_median / pre_median - 1.0
        peak_loss_elevation = max(post_losses) / pre_median - 1.0

    recovery_steps = None
    for offset, row in enumerate(post_rows, start=1):
        if (math.isfinite(row.grad_norm)
                and row.grad_norm
                <= limits.recovery_ratio * baseline):
            recovery_steps = offset
            break
    full_window = len(post_rows) >= limits.recovery_window
    loss_damaged = (loss_elevation is not None
                    and loss_elevation > limits.max_loss_elevation)
    if full_window:
        recovered = recovery_steps is not None and not loss_damaged
    elif recovery_steps is not None and not loss_damaged \
            and len(post_losses) >= min(10, limits.recovery_window):
        # The norm came back and enough post-episode loss was
        # logged to see no sustained elevation; the tail of the
        # window is missing but the recovery itself was observed.
        recovered = True
    else:
        recovered = None

    return SpikeEpisode(
        start_step=rows[start].step,
        end_step=rows[end].step,
        spike_steps=end - start + 1,
        peak_step=peak.step,
        peak_norm=peak.grad_norm,
        baseline_at_peak=baseline,
        peak_ratio=ratios[peak_index],
        effective_peak_ratio=effective,
        severe=severe,
        clipped_at_peak=peak.clipped,
        pre_loss_median=pre_median,
        post_loss_median=post_median,
        loss_elevation=loss_elevation,
        peak_loss_elevation=peak_loss_elevation,
        recovered=recovered,
        recovery_steps=recovery_steps)


def audit_gradient_norms(
        run: str,
        steps: Sequence[GradientStep],
        thresholds: Optional[GradientThresholds] = None,
        clip_norm: Optional[float] = None) -> GradientSummary:
    """Audit one training run log for gradient norm stability.

    ``clip_norm`` is the clipping threshold the run was configured
    with, when known. It prices clipped spikes at the norm that
    actually reached the weights, and telemetry that contradicts
    it, a step marked clipped below the threshold or unclipped
    above it, is refused rather than audited, because one of the
    two records is wrong and the audit cannot tell which.
    """
    if not isinstance(run, str) or not run:
        raise ValueError("run must be a non-empty string")
    limits = thresholds or GradientThresholds()
    if clip_norm is not None:
        _check_number("clip_norm", clip_norm)
        if not math.isfinite(clip_norm) or clip_norm <= 0:
            raise ValueError("clip_norm must be positive and finite")
    rows = list(steps)
    if not rows:
        raise ValueError("steps must not be empty")
    for previous, row in zip(rows, rows[1:]):
        if row.step <= previous.step:
            raise ValueError(
                "steps must be strictly increasing: got "
                f"{previous.step} then {row.step}; a log that "
                "repeats or reorders steps cannot be audited as "
                "a time series")
    if clip_norm is not None:
        for row in rows:
            if not math.isfinite(row.grad_norm) \
                    or row.clipped is None:
                continue
            if row.clipped and row.grad_norm < clip_norm * (
                    1.0 - 1e-9):
                raise ValueError(
                    f"step {row.step} is marked clipped at norm "
                    f"{row.grad_norm} below clip_norm {clip_norm}: "
                    "the telemetry contradicts the configuration")
            if not row.clipped and row.grad_norm > clip_norm * (
                    1.0 + 1e-9):
                raise ValueError(
                    f"step {row.step} is marked unclipped at norm "
                    f"{row.grad_norm} above clip_norm {clip_norm}: "
                    "the telemetry contradicts the configuration")

    finite_norms = [r.grad_norm for r in rows
                    if math.isfinite(r.grad_norm)]
    nonfinite_steps = sum(
        1 for r in rows
        if not math.isfinite(r.grad_norm)
        or (r.loss is not None and not math.isfinite(r.loss)))
    zero_steps = sum(1 for r in rows if r.grad_norm == 0)
    longest_zero_run = 0
    current_zero_run = 0
    for row in rows:
        current_zero_run = (current_zero_run + 1
                            if row.grad_norm == 0 else 0)
        longest_zero_run = max(longest_zero_run, current_zero_run)

    ratios: dict[int, float] = {}
    baselines: dict[int, float] = {}
    # Trailing window of finite norms, kept sorted so each step
    # costs a bisect and an insert rather than a fresh median
    # over the whole window; training logs run to six figures.
    window_sorted: list = []
    for index, row in enumerate(rows):
        if math.isfinite(row.grad_norm) \
                and len(window_sorted) >= limits.min_baseline:
            middle = len(window_sorted) // 2
            if len(window_sorted) % 2:
                baseline = window_sorted[middle]
            else:
                baseline = (window_sorted[middle - 1]
                            + window_sorted[middle]) / 2.0
            if baseline > 0:
                baselines[index] = baseline
                ratios[index] = row.grad_norm / baseline
        if math.isfinite(row.grad_norm):
            bisect.insort(window_sorted, row.grad_norm)
        leaving = index - limits.baseline_window
        if leaving >= 0 and math.isfinite(rows[leaving].grad_norm):
            del window_sorted[bisect.bisect_left(
                window_sorted, rows[leaving].grad_norm)]
    judged_steps = len(ratios)
    spike_indices = sorted(
        i for i, ratio in ratios.items()
        if ratio >= limits.spike_ratio)
    spike_steps = len(spike_indices)
    spike_rate = (spike_steps / judged_steps
                  if judged_steps else None)
    spike_interval = (
        wilson_interval(spike_steps, judged_steps,
                        limits.confidence)
        if judged_steps else None)

    episodes = []
    if spike_indices:
        start = previous = spike_indices[0]
        for index in spike_indices[1:]:
            if index == previous + 1:
                previous = index
                continue
            episodes.append(_build_episode(
                rows, start, previous, ratios, baselines,
                limits, clip_norm))
            start = previous = index
        episodes.append(_build_episode(
            rows, start, previous, ratios, baselines,
            limits, clip_norm))

    clipped_rows = [r for r in rows if r.clipped is not None]
    clipped_share = (
        sum(1 for r in clipped_rows if r.clipped)
        / len(clipped_rows) if clipped_rows else None)
    clipped_coverage = (len(clipped_rows) / len(rows))

    growth_ratio = None
    if len(finite_norms) >= 40:
        width = max(20, len(rows) // 10)
        early = [r.grad_norm for r in rows[
            limits.min_baseline:limits.min_baseline + width]
            if math.isfinite(r.grad_norm)]
        late = [r.grad_norm for r in rows[-width:]
                if math.isfinite(r.grad_norm)]
        if early and late:
            early_median = statistics.median(early)
            if early_median > 0:
                growth_ratio = (statistics.median(late)
                                / early_median)

    severe_episodes = [e for e in episodes if e.severe]
    unpriced_severe = [
        e for e in episodes
        if e.peak_ratio >= limits.severe_ratio
        and e.effective_peak_ratio is None]
    damaged = [
        e for e in episodes
        if e.loss_elevation is not None
        and e.loss_elevation > limits.max_loss_elevation
        and e.recovered is False]
    unrecovered = [e for e in episodes if e.recovered is False]
    censored = [e for e in episodes if e.recovered is None]
    loss_unmeasured = [
        e for e in episodes if e.loss_elevation is None]

    reasons: list[str] = []
    if nonfinite_steps:
        reasons.append(
            f"{nonfinite_steps} logged step(s) carry a non-finite "
            "gradient norm or loss: that is divergence in the "
            "record, not a stability question, and checkpoints "
            "after the first such step inherit it")
    reasons.append(
        f"{judged_steps} of {len(rows)} logged steps judged "
        f"against a trailing {limits.baseline_window} step median "
        f"baseline (first {limits.min_baseline} steps unjudged "
        f"while the baseline forms), {spike_steps} spike step(s) "
        f"at {limits.spike_ratio:.1f}x baseline or more in "
        f"{len(episodes)} episode(s)")
    if spike_interval is not None:
        reasons.append(
            f"spike rate {spike_rate:.4f} of judged steps, "
            f"interval [{spike_interval[0]:.4f}, "
            f"{spike_interval[1]:.4f}] against tolerance "
            f"{limits.max_spike_rate:.4f}; spike steps inside an "
            "episode are correlated, so the interval is optimistic "
            "and the episode count is the conservative read")
    for episode in episodes:
        loss_text = (
            "loss change unmeasured"
            if episode.loss_elevation is None else
            f"sustained loss change "
            f"{episode.loss_elevation:+.3f}, worst logged "
            f"{episode.peak_loss_elevation:+.3f}")
        recovery_text = (
            f"norm back within {limits.recovery_ratio:.1f}x "
            f"baseline after {episode.recovery_steps} logged "
            "step(s)" if episode.recovered else
            "norm or loss did not recover inside "
            f"{limits.recovery_window} logged steps"
            if episode.recovered is False else
            "recovery censored by the end of the log")
        effective_text = (
            "effective peak unpriced, clipping state or "
            "threshold unknown"
            if episode.effective_peak_ratio is None else
            f"effective peak "
            f"{episode.effective_peak_ratio:.1f}x after clipping")
        reasons.append(
            f"episode at step {episode.start_step} to "
            f"{episode.end_step}: peak norm "
            f"{episode.peak_norm:.4g} at step "
            f"{episode.peak_step}, {episode.peak_ratio:.1f}x "
            f"baseline {episode.baseline_at_peak:.4g}, "
            f"{effective_text}, {loss_text}, {recovery_text}")
    if clipped_share is not None:
        reasons.append(
            f"clipped on {clipped_share:.3f} of "
            f"{len(clipped_rows)} measured steps against a "
            f"{limits.max_clipped_share:.3f} bound"
            + ("" if clipped_coverage >= 0.5 else
               f", but clipping was measured on only "
               f"{clipped_coverage:.3f} of steps, too thin to "
               "gate on"))
    else:
        reasons.append(
            "clipping was not logged, so the clipped share is "
            "unjudged; spike detection still uses pre-clip norms")
    if longest_zero_run:
        reasons.append(
            f"{zero_steps} zero norm step(s), longest run "
            f"{longest_zero_run} against a bound of "
            f"{limits.max_zero_run}: a long zero run is frozen "
            "training, not stability")
    if growth_ratio is not None:
        reasons.append(
            f"median norm late in the run is {growth_ratio:.2f}x "
            f"the early median against a "
            f"{limits.max_growth_ratio:.1f}x bound; a slow "
            "explosion raises its own baseline, so no single step "
            "needs to spike for this to matter")

    rate_proven_bad = (spike_interval is not None
                       and spike_interval[0]
                       > limits.max_spike_rate)
    clip_bound = (clipped_share is not None
                  and clipped_coverage >= 0.5
                  and clipped_share > limits.max_clipped_share)
    frozen = longest_zero_run > limits.max_zero_run
    exploding = (growth_ratio is not None
                 and growth_ratio > limits.max_growth_ratio)

    if nonfinite_steps or damaged:
        verdict = "diverged"
        if damaged:
            worst = max(damaged, key=lambda e: e.loss_elevation)
            reasons.append(
                f"the episode at step {worst.start_step} left "
                f"the loss {worst.loss_elevation:+.3f} sustained "
                f"over {limits.recovery_window} logged steps, "
                f"past the {limits.max_loss_elevation:.3f} "
                "bound: the spike damaged the run and the damage "
                "did not heal, so later checkpoints are built on "
                "it; roll back to before the episode or find the "
                "batch, shard, or loss scale fault that caused it")
    elif severe_episodes or unrecovered or rate_proven_bad \
            or clip_bound or frozen or exploding:
        verdict = "unstable"
        if severe_episodes:
            worst = max(severe_episodes,
                        key=lambda e: e.effective_peak_ratio)
            reasons.append(
                f"severe episode at step {worst.start_step}: "
                f"effective peak "
                f"{worst.effective_peak_ratio:.1f}x baseline "
                f"reached the weights, past the "
                f"{limits.severe_ratio:.1f}x severe bound, "
                "whatever the loss did afterwards")
        if unrecovered and not damaged:
            reasons.append(
                f"{len(unrecovered)} episode(s) did not return "
                f"to within {limits.recovery_ratio:.1f}x baseline "
                f"inside {limits.recovery_window} logged steps")
        if rate_proven_bad:
            reasons.append(
                f"spike rate interval lower bound "
                f"{spike_interval[0]:.4f} exceeds tolerance "
                f"{limits.max_spike_rate:.4f}: spikes are a habit "
                "of this run, not an unlucky batch")
        if clip_bound:
            reasons.append(
                f"clipped share {clipped_share:.3f} exceeds "
                f"{limits.max_clipped_share:.3f}: the clip bound, "
                "not the declared schedule, is setting the step "
                "size on a large share of steps")
        if frozen:
            reasons.append(
                f"longest zero norm run {longest_zero_run} "
                f"exceeds {limits.max_zero_run}: gradients "
                "stopped flowing for that stretch, check the "
                "data pipeline, loss scale, and frozen parameters")
        if exploding:
            reasons.append(
                f"late to early median norm ratio "
                f"{growth_ratio:.2f}x exceeds "
                f"{limits.max_growth_ratio:.1f}x: the norm is "
                "exploding slowly enough that the trailing "
                "baseline rises with it")
    elif judged_steps < limits.min_judged_steps \
            or spike_interval is None \
            or spike_interval[1] > limits.max_spike_rate \
            or censored or unpriced_severe or loss_unmeasured:
        verdict = "unknown"
        if judged_steps < limits.min_judged_steps:
            reasons.append(
                f"only {judged_steps} judged steps, below the "
                f"minimum {limits.min_judged_steps} for a stable "
                "verdict; a spike-free log alone needs "
                f"{steps_needed_for_spike_rate(limits.max_spike_rate, limits.confidence)} "
                "judged steps to clear the rate tolerance, plus "
                "the baseline steps before judging starts")
        elif spike_interval is not None \
                and spike_interval[1] > limits.max_spike_rate:
            reasons.append(
                f"spike rate interval upper bound "
                f"{spike_interval[1]:.4f} does not clear "
                f"tolerance {limits.max_spike_rate:.4f}: more "
                "judged steps decide it")
        if censored:
            reasons.append(
                f"{len(censored)} episode(s) sit too close to "
                "the end of the log to judge recovery; extend "
                "the log past the recovery window or hold the "
                "checkpoint taken after the episode")
        if unpriced_severe:
            reasons.append(
                f"{len(unpriced_severe)} episode(s) peaked past "
                f"the {limits.severe_ratio:.1f}x severe bound "
                "with clipping state or clip threshold unknown, "
                "so what reached the weights cannot be priced; "
                "log clipping and pass clip_norm")
        if loss_unmeasured:
            reasons.append(
                f"{len(loss_unmeasured)} episode(s) have no "
                "comparable loss on both sides, so damage is "
                "unjudged; a recovered norm alone does not prove "
                "the loss healed")
    else:
        verdict = "stable"
        reasons.append(
            f"spike rate interval upper bound "
            f"{spike_interval[1]:.4f} clears tolerance "
            f"{limits.max_spike_rate:.4f} over {judged_steps} "
            "judged steps, no severe effective episode, every "
            "episode recovered without sustained loss elevation, "
            "and the clipped share, zero run, and growth ratio "
            "all clear their bounds")

    return GradientSummary(
        run=run, verdict=verdict, steps=len(rows),
        judged_steps=judged_steps,
        first_step=rows[0].step, last_step=rows[-1].step,
        median_norm=(statistics.median(finite_norms)
                     if finite_norms else None),
        p95_norm=(percentile(finite_norms, 95)
                  if finite_norms else None),
        max_norm=max(finite_norms) if finite_norms else None,
        spike_steps=spike_steps, spike_rate=spike_rate,
        spike_rate_interval=spike_interval,
        episodes=episodes,
        severe_episodes=len(severe_episodes),
        unrecovered_episodes=len(unrecovered),
        censored_episodes=len(censored),
        nonfinite_steps=nonfinite_steps,
        zero_steps=zero_steps,
        longest_zero_run=longest_zero_run,
        clipped_measured=len(clipped_rows),
        clipped_share=clipped_share,
        growth_ratio=growth_ratio,
        reasons=reasons)


def gradient_markdown(summary: GradientSummary) -> str:
    """Render the audit for a pull request or report."""
    lines = [
        f"## Gradient norm audit: {summary.run}",
        "",
        f"Verdict: **{summary.verdict}**, {summary.steps} logged "
        f"steps, {summary.judged_steps} judged.",
        "",
        "| measure | value |",
        "|---|---|",
    ]
    if summary.median_norm is not None:
        lines.append(
            f"| median grad norm | {summary.median_norm:.4g} |")
        lines.append(
            f"| p95 grad norm | {summary.p95_norm:.4g} |")
        lines.append(
            f"| max grad norm | {summary.max_norm:.4g} |")
    if summary.spike_rate is not None:
        lines.append(
            f"| spike steps | {summary.spike_steps} "
            f"({summary.spike_rate:.4f} of judged, interval "
            f"[{summary.spike_rate_interval[0]:.4f}, "
            f"{summary.spike_rate_interval[1]:.4f}]) |")
    lines.append(f"| spike episodes | {len(summary.episodes)} |")
    lines.append(
        f"| severe episodes | {summary.severe_episodes} |")
    lines.append(
        f"| non-finite steps | {summary.nonfinite_steps} |")
    lines.append(
        f"| longest zero norm run | "
        f"{summary.longest_zero_run} |")
    if summary.clipped_share is not None:
        lines.append(
            f"| clipped share | {summary.clipped_share:.3f} of "
            f"{summary.clipped_measured} measured steps |")
    else:
        lines.append("| clipped share | not measured |")
    if summary.growth_ratio is not None:
        lines.append(
            f"| late to early median norm | "
            f"{summary.growth_ratio:.2f}x |")
    if summary.episodes:
        lines += [
            "",
            "| episode steps | peak ratio | effective peak | "
            "loss change | recovered |",
            "|---|---|---|---|---|",
        ]
        for episode in summary.episodes:
            effective = (
                "unpriced"
                if episode.effective_peak_ratio is None
                else f"{episode.effective_peak_ratio:.1f}x")
            loss = (
                "unmeasured" if episode.loss_elevation is None
                else f"{episode.loss_elevation:+.3f}")
            recovered = (
                "censored" if episode.recovered is None
                else "yes" if episode.recovered else "no")
            lines.append(
                f"| {episode.start_step} to {episode.end_step} | "
                f"{episode.peak_ratio:.1f}x | {effective} | "
                f"{loss} | {recovered} |")
    lines += ["", *[f"- {reason}" for reason in summary.reasons],
              ""]
    return "\n".join(lines)
