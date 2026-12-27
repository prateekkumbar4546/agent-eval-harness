"""Training run contracts: which checkpoint may ship, and why.

A training run produces a row of checkpoints and, usually, one
headline number per checkpoint. Picking the checkpoint with the
best headline is how four known failures ship:

- Data mixture drift. The run was supposed to train on a stated
  mixture of sources. A pipeline bug, a deduplication pass, or a
  late data drop changes the shares, and the checkpoint is no
  longer the run that was designed. The drift is measurable as the
  total variation distance between the intended and actual shares.
- Contamination. Evaluation data leaks into training data, the
  headline rises, and the rise means nothing. Overlap between the
  training corpus and the eval set is measurable before training,
  and an unmeasured overlap is not a clean one.
- Catastrophic forgetting. Fine-tuning on a narrow task improves
  that task and quietly damages capabilities the base model had.
  A primary score cannot see the damage; a per-capability floor
  against the baseline can.
- Reward hacking in post-training. The reward score climbs while
  held-out quality stalls or falls, because the policy found what
  the reward model rewards rather than what was wanted. Reward
  alone cannot detect this. Reward moving one way and held-out
  quality moving the other, or drifting far from the reference
  policy, can.

This module states those checks as a contract, evaluated per
checkpoint across pre-training, fine-tuning, and post-training
stages, and selects the best eligible checkpoint by primary score.
Eligible means every check passed. A checkpoint that fails one
check is not rescued by a higher headline, and the selection
report names the reason each later or higher-scoring checkpoint
was passed over, because "we shipped step 8000" is not an audit
trail.

Inputs are caller measurements: per-capability scores, mixture
shares, contamination overlap, reward and held-out scores, and KL
divergence from the reference policy. Nothing here trains a model,
reads a corpus, or measures overlap. Scores are expected on a
common 0 to 1 scale where the contract compares them, and the
contract thresholds are in those units. A missing measurement
fails its check as unknown rather than passing as zero: unknown
contamination, a missing capability score, and a missing KL where
the contract requires one all make a checkpoint ineligible. That
is the point. The checks exist because the unmeasured case is
where the failures hide.

Selection ties go to the earlier checkpoint: equal primary score
for less training, less drift, and less forgetting risk. When no
checkpoint is eligible the verdict is hold, with every reason
listed, not a quiet pick of the least bad.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

__all__ = [
    "CheckpointEval",
    "CheckpointVerdict",
    "TrainingContract",
    "TrainingRunSummary",
    "evaluate_training_run",
    "mixture_drift",
    "training_markdown",
]

STAGES = ("pretrain", "finetune", "posttrain")


def _check_score(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")


def _check_nonnegative(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _check_shares(name: str, shares: Mapping[str, float]) -> None:
    if not shares:
        raise ValueError(f"{name} must name at least one source")
    total = 0.0
    for source, share in shares.items():
        if not isinstance(source, str) or not source:
            raise ValueError(f"{name} source names must be non-empty strings")
        _check_score(f"{name}[{source!r}]", share)
        total += share
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"{name} shares must sum to 1, got {total}")


def mixture_drift(target: Mapping[str, float],
                  actual: Mapping[str, float]) -> float:
    """Total variation distance between two mixture share maps.

    Half the sum of absolute share differences over the union of
    sources, so a source that appears or vanishes counts in full.
    The result is in [0, 1]: 0 is the designed mixture, and 0.10
    means a tenth of the training tokens came from somewhere other
    than where the design put them.
    """
    _check_shares("target_mixture", target)
    _check_shares("actual_mixture", actual)
    sources = set(target) | set(actual)
    return 0.5 * sum(
        abs(target.get(source, 0.0) - actual.get(source, 0.0))
        for source in sources
    )


@dataclass(frozen=True)
class CheckpointEval:
    """Caller measurements for one checkpoint.

    ``scores`` maps capability name to a 0 to 1 score and must
    include the contract's primary capability. ``mixture`` is the
    actual data mixture the checkpoint trained on, as shares.
    ``contamination`` is the measured fraction of eval items found
    in training data, or None when nobody measured it.
    ``reward`` and ``heldout`` are post-training scores on a common
    0 to 1 scale; ``kl_from_reference`` is divergence from the
    reference policy in nats. Any of the three may be None outside
    post-training, and the contract decides whether that is
    acceptable.
    """

    checkpoint_id: str
    step: int
    stage: str
    scores: Mapping[str, float]
    mixture: Optional[Mapping[str, float]] = None
    contamination: Optional[float] = None
    reward: Optional[float] = None
    heldout: Optional[float] = None
    kl_from_reference: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.checkpoint_id, str) or not self.checkpoint_id:
            raise ValueError("checkpoint_id must be a non-empty string")
        if isinstance(self.step, bool) or not isinstance(self.step, int):
            raise ValueError(f"step must be an int, got {self.step!r}")
        if self.step < 0:
            raise ValueError(f"step must be >= 0, got {self.step}")
        if self.stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {self.stage!r}")
        if not self.scores:
            raise ValueError("scores must name at least one capability")
        for capability, score in self.scores.items():
            _check_score(f"scores[{capability!r}]", score)
        if self.mixture is not None:
            _check_shares("mixture", self.mixture)
        if self.contamination is not None:
            _check_score("contamination", self.contamination)
        if self.reward is not None:
            _check_score("reward", self.reward)
        if self.heldout is not None:
            _check_score("heldout", self.heldout)
        if self.kl_from_reference is not None:
            _check_nonnegative("kl_from_reference", self.kl_from_reference)


@dataclass(frozen=True)
class TrainingContract:
    """Thresholds a checkpoint must meet to be eligible to ship.

    Defaults are starting points, not findings: a 5 point mixture
    drift, 1 percent contamination, 3 points of forgetting on any
    tracked capability, reward outrunning held-out quality by more
    than 10 points since the baseline checkpoint, and KL above 0.5
    nats from the reference all fail. Set them from the run's own
    risk tolerance and measurement noise, and state them before
    looking at which checkpoint wins.
    """

    primary: str = "primary"
    max_mixture_drift: float = 0.05
    max_contamination: float = 0.01
    max_forgetting: float = 0.03
    max_reward_divergence: float = 0.10
    max_kl: Optional[float] = 0.5
    require_contamination_measured: bool = True
    require_mixture: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.primary, str) or not self.primary:
            raise ValueError("primary must be a non-empty string")
        for name in ("max_mixture_drift", "max_contamination",
                     "max_forgetting", "max_reward_divergence"):
            _check_score(name, getattr(self, name))
        if self.max_kl is not None:
            _check_nonnegative("max_kl", self.max_kl)


@dataclass(frozen=True)
class CheckpointVerdict:
    checkpoint_id: str
    step: int
    stage: str
    primary_score: float
    eligible: bool
    failures: tuple[str, ...]
    mixture_drift: Optional[float]
    worst_forgetting: Optional[float]
    worst_capability: Optional[str]
    reward_divergence: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "step": self.step,
            "stage": self.stage,
            "primary_score": self.primary_score,
            "eligible": self.eligible,
            "failures": list(self.failures),
            "mixture_drift": self.mixture_drift,
            "worst_forgetting": self.worst_forgetting,
            "worst_capability": self.worst_capability,
            "reward_divergence": self.reward_divergence,
        }


@dataclass(frozen=True)
class TrainingRunSummary:
    verdict: str  # "promote" or "hold"
    selected: Optional[str]
    selected_primary_score: Optional[float]
    checkpoints: tuple[CheckpointVerdict, ...]
    reasons: tuple[str, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def eligible_ids(self) -> tuple[str, ...]:
        return tuple(c.checkpoint_id for c in self.checkpoints if c.eligible)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "selected": self.selected,
            "selected_primary_score": self.selected_primary_score,
            "eligible": list(self.eligible_ids),
            "checkpoints": [c.to_dict() for c in self.checkpoints],
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
        }


def evaluate_training_run(
    checkpoints: Sequence[CheckpointEval],
    *,
    target_mixture: Optional[Mapping[str, float]] = None,
    baseline_scores: Optional[Mapping[str, float]] = None,
    contract: Optional[TrainingContract] = None,
) -> TrainingRunSummary:
    """Evaluate checkpoints against the contract and select one.

    ``baseline_scores`` are the capability scores before this run
    (the base model, for a fine-tune), and forgetting is measured
    against them. Without a baseline, forgetting cannot be checked
    and the summary warns instead of pretending otherwise.
    ``target_mixture`` is the designed data mixture; without one,
    drift cannot be checked and the summary warns. Reward
    divergence is measured against the first checkpoint that
    reports both reward and held-out scores, so a run that starts
    post-training already diverged needs that starting point
    supplied as its first checkpoint.
    """
    contract = contract or TrainingContract()
    checkpoints = list(checkpoints)
    if not checkpoints:
        raise ValueError("at least one checkpoint is required")
    ids = [c.checkpoint_id for c in checkpoints]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate checkpoint ids in {ids!r}")
    steps = [c.step for c in checkpoints]
    if steps != sorted(steps) or len(set(steps)) != len(steps):
        raise ValueError("checkpoint steps must be strictly increasing")
    stage_order = [STAGES.index(c.stage) for c in checkpoints]
    if stage_order != sorted(stage_order):
        raise ValueError(
            "checkpoint stages must not go backwards "
            "(pretrain, then finetune, then posttrain)"
        )
    for checkpoint in checkpoints:
        if contract.primary not in checkpoint.scores:
            raise ValueError(
                f"checkpoint {checkpoint.checkpoint_id!r} has no "
                f"{contract.primary!r} score"
            )
    if target_mixture is not None:
        _check_shares("target_mixture", target_mixture)
    if baseline_scores is not None:
        for capability, score in baseline_scores.items():
            _check_score(f"baseline_scores[{capability!r}]", score)

    warnings: list[str] = []
    if target_mixture is None:
        warnings.append(
            "no target mixture supplied: mixture drift was not checked"
        )
    if baseline_scores is None:
        warnings.append(
            "no baseline scores supplied: forgetting was not checked"
        )

    reward_anchor = next(
        (c for c in checkpoints
         if c.reward is not None and c.heldout is not None),
        None,
    )

    verdicts: list[CheckpointVerdict] = []
    for checkpoint in checkpoints:
        failures: list[str] = []

        drift: Optional[float] = None
        if target_mixture is not None:
            if checkpoint.mixture is None:
                if contract.require_mixture:
                    failures.append(
                        "mixture not reported: drift is unknown, "
                        "not zero"
                    )
            else:
                drift = mixture_drift(target_mixture, checkpoint.mixture)
                if drift > contract.max_mixture_drift:
                    failures.append(
                        f"mixture drift {drift:.3f} exceeds "
                        f"{contract.max_mixture_drift:.3f}"
                    )

        if checkpoint.contamination is None:
            if contract.require_contamination_measured:
                failures.append(
                    "contamination not measured: overlap is unknown, "
                    "not zero"
                )
        elif checkpoint.contamination > contract.max_contamination:
            failures.append(
                f"contamination {checkpoint.contamination:.3f} exceeds "
                f"{contract.max_contamination:.3f}"
            )

        worst_forgetting: Optional[float] = None
        worst_capability: Optional[str] = None
        if baseline_scores is not None:
            for capability, baseline in baseline_scores.items():
                if capability == contract.primary:
                    continue
                if capability not in checkpoint.scores:
                    failures.append(
                        f"capability {capability!r} not scored: "
                        "forgetting is unknown, not zero"
                    )
                    continue
                drop = baseline - checkpoint.scores[capability]
                if worst_forgetting is None or drop > worst_forgetting:
                    worst_forgetting = drop
                    worst_capability = capability
                if drop > contract.max_forgetting:
                    failures.append(
                        f"forgetting on {capability!r}: "
                        f"{baseline:.3f} to "
                        f"{checkpoint.scores[capability]:.3f} "
                        f"(drop {drop:.3f} exceeds "
                        f"{contract.max_forgetting:.3f})"
                    )

        divergence: Optional[float] = None
        if checkpoint.reward is not None or checkpoint.heldout is not None:
            if checkpoint.reward is None or checkpoint.heldout is None:
                failures.append(
                    "reward and held-out must both be reported to "
                    "check reward divergence"
                )
            elif reward_anchor is not None:
                divergence = (
                    (checkpoint.reward - reward_anchor.reward)
                    - (checkpoint.heldout - reward_anchor.heldout)
                )
                if divergence > contract.max_reward_divergence:
                    failures.append(
                        f"reward divergence {divergence:.3f} exceeds "
                        f"{contract.max_reward_divergence:.3f}: reward "
                        "rose faster than held-out quality since "
                        f"{reward_anchor.checkpoint_id!r}"
                    )

        if contract.max_kl is not None and checkpoint.stage == "posttrain":
            if checkpoint.kl_from_reference is None:
                failures.append(
                    "KL from reference not reported for a "
                    "post-training checkpoint"
                )
            elif checkpoint.kl_from_reference > contract.max_kl:
                failures.append(
                    f"KL from reference "
                    f"{checkpoint.kl_from_reference:.3f} exceeds "
                    f"{contract.max_kl:.3f}"
                )

        verdicts.append(CheckpointVerdict(
            checkpoint_id=checkpoint.checkpoint_id,
            step=checkpoint.step,
            stage=checkpoint.stage,
            primary_score=checkpoint.scores[contract.primary],
            eligible=not failures,
            failures=tuple(failures),
            mixture_drift=drift,
            worst_forgetting=worst_forgetting,
            worst_capability=worst_capability,
            reward_divergence=divergence,
        ))

    eligible = [v for v in verdicts if v.eligible]
    reasons: list[str] = []
    if not eligible:
        reasons.append("no checkpoint passed every contract check")
        for verdict in verdicts:
            reasons.append(
                f"{verdict.checkpoint_id}: " + "; ".join(verdict.failures)
            )
        return TrainingRunSummary(
            verdict="hold",
            selected=None,
            selected_primary_score=None,
            checkpoints=tuple(verdicts),
            reasons=tuple(reasons),
            warnings=tuple(warnings),
        )

    selected = max(
        eligible, key=lambda v: (v.primary_score, -v.step)
    )
    reasons.append(
        f"selected {selected.checkpoint_id} at step {selected.step}: "
        f"best primary score {selected.primary_score:.3f} among "
        f"{len(eligible)} eligible checkpoint(s)"
    )
    for verdict in verdicts:
        if verdict.checkpoint_id == selected.checkpoint_id:
            continue
        if not verdict.eligible:
            if verdict.primary_score > selected.primary_score:
                reasons.append(
                    f"{verdict.checkpoint_id} scored higher "
                    f"({verdict.primary_score:.3f}) but was ineligible: "
                    + "; ".join(verdict.failures)
                )
            elif verdict.step > selected.step:
                reasons.append(
                    f"later checkpoint {verdict.checkpoint_id} was "
                    "ineligible: " + "; ".join(verdict.failures)
                )
        elif verdict.primary_score == selected.primary_score:
            reasons.append(
                f"{verdict.checkpoint_id} tied on primary score; "
                "the earlier checkpoint wins"
            )
    return TrainingRunSummary(
        verdict="promote",
        selected=selected.checkpoint_id,
        selected_primary_score=selected.primary_score,
        checkpoints=tuple(verdicts),
        reasons=tuple(reasons),
        warnings=tuple(warnings),
    )


def training_markdown(summary: TrainingRunSummary) -> str:
    lines = [
        f"Training run verdict: **{summary.verdict}**"
        + (f", selected `{summary.selected}`" if summary.selected else ""),
        "",
        "| Checkpoint | Step | Stage | Primary | Eligible | Failures |",
        "|---|---|---|---|---|---|",
    ]
    for checkpoint in summary.checkpoints:
        failures = "; ".join(checkpoint.failures) or "none"
        lines.append(
            f"| {checkpoint.checkpoint_id} | {checkpoint.step} | "
            f"{checkpoint.stage} | {checkpoint.primary_score:.3f} | "
            f"{'yes' if checkpoint.eligible else 'no'} | {failures} |"
        )
    lines.append("")
    for reason in summary.reasons:
        lines.append(f"- {reason}")
    for warning in summary.warnings:
        lines.append(f"- warning: {warning}")
    return "\n".join(lines)
