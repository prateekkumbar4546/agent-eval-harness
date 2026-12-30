"""Mixture of experts routing audit: balanced is a claim, not a log line.

A sparse mixture of experts model advertises capacity cheaply: many
experts, a router that sends each token to a few of them, and a load
balancing loss that is supposed to keep the work spread. The failure
mode is quiet. The router collapses onto a handful of experts, the
rest go dead and stop learning, the hot experts overflow their
capacity and tokens are dropped or passed through unprocessed, and
the training loss still goes down, because the surviving experts are
the ones doing all the work. A single utilisation number averaged
over layers and traffic hides every part of that: one collapsed
layer, one domain slice routed to a single expert, one hot window
averaged away by the quiet windows around it.

This module audits a balanced routing claim from caller telemetry.
Nothing here runs a model or a router.

- Each ``RoutingWindow`` is one layer over one slice of traffic:
  tokens routed, the top-k selections that landed on each expert,
  selections dropped at capacity, and optionally the summed router
  probability mass per expert and the per expert capacity. The
  accounting must close: selections that landed plus selections
  dropped equals tokens times top-k. Telemetry that does not add up
  reads ``unknown``, never balanced.
- Shares are judged per layer and per slice, not only in aggregate.
  An expert is flagged only when its share is far from its expected
  share in effect size (a declared ratio either way) and the
  deviation survives Holm correction across every expert, layer, and
  slice tested, so a huge token count cannot convict a trivial wobble
  and a family of tests cannot manufacture a false alarm. Dead
  experts, an effective expert count far below the roster, a load
  balancing loss above its bound, and a dropped selection rate above
  its bound each fail the claim on their own.
- Thin evidence reads ``unknown``: too few tokens in a layer or a
  slice, or capacity declared with dropped selections unreported.
  ``tokens_needed_for_share_tolerance`` states the planning number
  before the caller spends the routing budget.

Limits, stated plainly: the expected share defaults to uniform,
which is the load balancing claim most routers make, but a router
designed to specialise by domain will read imbalanced on a domain
slice unless the caller declares ``expected_shares`` or looser
ratios. That is a statement about the declared claim, not about
quality: balanced routing can still route badly, and this audit
cannot see whether the right expert got the token, only whether the
work spread as claimed. Selections from the same token under top-k
above 1 are correlated, and tokens in one sequence are correlated,
so the intervals read narrower than fully independent draws would
deserve. Gate probability mass, when supplied, must be summed over
the same tokens as the selections or the load balancing loss judges
a different window than the one that ran.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .slices import holm_adjust
from .stats import wilson_interval

__all__ = [
    "ExpertShare",
    "LayerRoutingSummary",
    "MoeRoutingSummary",
    "MoeRoutingThresholds",
    "RoutingWindow",
    "audit_moe_routing",
    "effective_experts",
    "load_balance_loss",
    "moe_routing_markdown",
    "tokens_needed_for_share_tolerance",
]

VERDICTS = ("balanced", "imbalanced", "unknown")


def _check_int(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def _check_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class RoutingWindow:
    """Router telemetry for one layer over one slice of traffic.

    ``assignments`` counts selections that landed on each expert, in
    expert order, so its length is the expert count. ``dropped`` is
    selections refused at capacity; leave it ``None`` only when the
    stack does not report it, which caps the verdict at ``unknown``
    when a capacity is declared. ``gate_mass`` is the summed router
    probability per expert over the same tokens. ``slice`` names the
    traffic slice (a domain, a language, a phase); the default is
    the whole stream.
    """

    layer: str
    tokens: int
    assignments: tuple[int, ...]
    top_k: int = 1
    dropped: Optional[int] = None
    gate_mass: Optional[tuple[float, ...]] = None
    capacity_per_expert: Optional[int] = None
    slice: str = "all"
    window_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.layer, str) or not self.layer:
            raise ValueError("layer must be a non-empty string")
        if not isinstance(self.slice, str) or not self.slice:
            raise ValueError("slice must be a non-empty string")
        _check_int("tokens", self.tokens, 1)
        _check_int("top_k", self.top_k, 1)
        if not isinstance(self.assignments, tuple) or not self.assignments:
            raise ValueError("assignments must be a non-empty tuple")
        for count in self.assignments:
            _check_int("assignments entry", count, 0)
        if self.top_k > len(self.assignments):
            raise ValueError("top_k cannot exceed the expert count")
        if self.dropped is not None:
            _check_int("dropped", self.dropped, 0)
        if self.capacity_per_expert is not None:
            _check_int("capacity_per_expert", self.capacity_per_expert, 1)
        if self.gate_mass is not None:
            if (not isinstance(self.gate_mass, tuple)
                    or len(self.gate_mass) != len(self.assignments)):
                raise ValueError(
                    "gate_mass must be a tuple with one entry per expert")
            for mass in self.gate_mass:
                if _check_number("gate_mass entry", mass) < 0.0:
                    raise ValueError("gate_mass entries must be non-negative")

    @property
    def num_experts(self) -> int:
        return len(self.assignments)

    @property
    def selections(self) -> int:
        return sum(self.assignments)


@dataclass(frozen=True)
class MoeRoutingThresholds:
    """Decision rules, meant to be set before looking at the results.

    ``max_share_ratio`` and ``min_share_ratio`` bound an expert share
    relative to its expected share before effect size alone counts
    as imbalance. ``expected_shares`` replaces the uniform default
    when the router claims a non-uniform split; it must sum to 1.
    ``min_effective_fraction`` floors the effective expert count as
    a fraction of the roster. Token floors are per layer and per
    slice; below them the verdict is ``unknown``, not balanced.
    """

    max_share_ratio: float = 1.5
    min_share_ratio: float = 0.5
    max_dropped_rate: float = 0.001
    max_load_balance_loss: float = 1.25
    min_effective_fraction: float = 0.6
    max_dead_experts: int = 0
    min_tokens_per_layer: int = 2000
    min_tokens_per_slice: int = 1000
    alpha: float = 0.05
    confidence: float = 0.95
    expected_shares: Optional[tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if _check_number("max_share_ratio", self.max_share_ratio) <= 1.0:
            raise ValueError("max_share_ratio must exceed 1")
        if not 0.0 < _check_number(
                "min_share_ratio", self.min_share_ratio) < 1.0:
            raise ValueError("min_share_ratio must be between 0 and 1")
        if not 0.0 <= _check_number(
                "max_dropped_rate", self.max_dropped_rate) < 1.0:
            raise ValueError("max_dropped_rate must be in [0, 1)")
        if _check_number(
                "max_load_balance_loss", self.max_load_balance_loss) < 1.0:
            raise ValueError("max_load_balance_loss must be at least 1")
        if not 0.0 < _check_number(
                "min_effective_fraction",
                self.min_effective_fraction) <= 1.0:
            raise ValueError(
                "min_effective_fraction must be in (0, 1]")
        _check_int("max_dead_experts", self.max_dead_experts, 0)
        _check_int("min_tokens_per_layer", self.min_tokens_per_layer, 1)
        _check_int("min_tokens_per_slice", self.min_tokens_per_slice, 1)
        if not 0.0 < _check_number("alpha", self.alpha) < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if not 0.0 < _check_number("confidence", self.confidence) < 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if self.expected_shares is not None:
            if (not isinstance(self.expected_shares, tuple)
                    or not self.expected_shares):
                raise ValueError(
                    "expected_shares must be a non-empty tuple")
            for share in self.expected_shares:
                if _check_number("expected_shares entry", share) <= 0.0:
                    raise ValueError(
                        "expected_shares entries must be positive")
            if abs(sum(self.expected_shares) - 1.0) > 1e-6:
                raise ValueError("expected_shares must sum to 1")


def effective_experts(counts: Sequence[int]) -> float:
    """Effective expert count: exp of the assignment share entropy.

    Equals the roster size under a uniform split and falls toward 1
    as selections concentrate. It is a summary, not a verdict: a
    roster can clear an effective count floor while one expert is
    dead and another is hot, which is why the audit also tests
    shares one by one.
    """
    total = sum(counts)
    if total <= 0:
        raise ValueError("counts must sum to a positive total")
    entropy = 0.0
    for count in counts:
        if count < 0:
            raise ValueError("counts must be non-negative")
        if count:
            share = count / total
            entropy -= share * math.log(share)
    return math.exp(entropy)


def load_balance_loss(fractions: Sequence[float],
                      gate_shares: Sequence[float]) -> float:
    """Switch style load balancing loss: E * sum(f_i * P_i).

    ``fractions`` is the share of selections dispatched to each
    expert and ``gate_shares`` the mean router probability per
    expert. The loss is 1.0 at a uniform split and rises toward the
    expert count under total collapse. Both inputs must be shares
    over the same experts summing to 1.
    """
    if len(fractions) != len(gate_shares) or not fractions:
        raise ValueError(
            "fractions and gate_shares must cover the same experts")
    for name, values in (("fractions", fractions),
                         ("gate_shares", gate_shares)):
        for value in values:
            if _check_number(name + " entry", value) < 0.0:
                raise ValueError(f"{name} entries must be non-negative")
        if abs(sum(values) - 1.0) > 1e-6:
            raise ValueError(f"{name} must sum to 1")
    return len(fractions) * sum(
        f * p for f, p in zip(fractions, gate_shares))


def tokens_needed_for_share_tolerance(num_experts: int,
                                      tolerance: float = 0.25,
                                      confidence: float = 0.95) -> int:
    """Tokens so a uniform share is measured within a relative band.

    Normal approximation for one expert at the uniform share: the
    count whose confidence half width is ``tolerance`` times the
    share itself. A planning floor, not a guarantee: correlated
    tokens and top-k selections need more, and testing every expert
    at once needs more again.
    """
    _check_int("num_experts", num_experts, 1)
    if _check_number("tolerance", tolerance) <= 0.0:
        raise ValueError("tolerance must be positive")
    if not 0.0 < _check_number("confidence", confidence) < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    share = 1.0 / num_experts
    z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0)
    half = tolerance * share
    return math.ceil(z * z * share * (1.0 - share) / (half * half))


@dataclass(frozen=True)
class ExpertShare:
    """One expert in one layer and slice, with its interval and test."""

    layer: str
    slice: str
    expert: int
    assignments: int
    selections: int
    share: float
    expected_share: float
    ratio: float
    ci_lo: float
    ci_hi: float
    p_value: float
    p_holm: float
    flagged: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer, "slice": self.slice,
            "expert": self.expert, "assignments": self.assignments,
            "selections": self.selections, "share": self.share,
            "expected_share": self.expected_share, "ratio": self.ratio,
            "ci_lo": self.ci_lo, "ci_hi": self.ci_hi,
            "p_value": self.p_value, "p_holm": self.p_holm,
            "flagged": self.flagged,
        }


@dataclass(frozen=True)
class LayerRoutingSummary:
    """One layer (or one layer and slice) rolled up."""

    layer: str
    slice: str
    tokens: int
    selections: int
    dropped: Optional[int]
    dropped_rate: Optional[float]
    num_experts: int
    dead_experts: tuple[int, ...]
    effective_experts: float
    load_balance_loss: Optional[float]
    load_balance_estimated: bool
    max_ratio: float
    min_ratio: float
    sufficient: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer, "slice": self.slice,
            "tokens": self.tokens, "selections": self.selections,
            "dropped": self.dropped, "dropped_rate": self.dropped_rate,
            "num_experts": self.num_experts,
            "dead_experts": list(self.dead_experts),
            "effective_experts": self.effective_experts,
            "load_balance_loss": self.load_balance_loss,
            "load_balance_estimated": self.load_balance_estimated,
            "max_ratio": self.max_ratio, "min_ratio": self.min_ratio,
            "sufficient": self.sufficient,
        }


@dataclass(frozen=True)
class MoeRoutingSummary:
    """The audit verdict with every reason that produced it."""

    name: str
    verdict: str
    reasons: tuple[str, ...]
    total_tokens: int
    total_selections: int
    dropped_rate: Optional[float]
    layers: tuple[LayerRoutingSummary, ...]
    slices: tuple[LayerRoutingSummary, ...]
    expert_shares: tuple[ExpertShare, ...]

    @property
    def flagged(self) -> tuple[ExpertShare, ...]:
        return tuple(row for row in self.expert_shares if row.flagged)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "verdict": self.verdict,
            "reasons": list(self.reasons),
            "total_tokens": self.total_tokens,
            "total_selections": self.total_selections,
            "dropped_rate": self.dropped_rate,
            "layers": [row.to_dict() for row in self.layers],
            "slices": [row.to_dict() for row in self.slices],
            "expert_shares": [row.to_dict()
                              for row in self.expert_shares],
        }


def _share_p_value(count: int, total: int, expected: float) -> float:
    """Two sided normal approximation for one expert share.

    Only called when the expected count is large enough for the
    approximation to mean anything; the caller gates on that.
    """
    mean = total * expected
    sd = math.sqrt(total * expected * (1.0 - expected))
    if sd == 0.0:
        return 1.0
    z = abs(count - mean) / sd
    return min(1.0, math.erfc(z / math.sqrt(2.0)))


def _rollup(windows: Sequence[RoutingWindow], slice_name: str,
            min_tokens: int,
            thresholds: MoeRoutingThresholds) -> LayerRoutingSummary:
    num_experts = windows[0].num_experts
    counts = [0] * num_experts
    gate = [0.0] * num_experts
    gate_complete = True
    dropped: Optional[int] = 0
    tokens = 0
    for window in windows:
        tokens += window.tokens
        for index, count in enumerate(window.assignments):
            counts[index] += count
        if window.gate_mass is None:
            gate_complete = False
        else:
            for index, mass in enumerate(window.gate_mass):
                gate[index] += mass
        if window.dropped is None:
            dropped = None
        elif dropped is not None:
            dropped += window.dropped
    selections = sum(counts)
    expected = (thresholds.expected_shares
                or tuple(1.0 / num_experts for _ in range(num_experts)))
    ratios = [(count / selections) / expected[index]
              if selections else 0.0
              for index, count in enumerate(counts)]
    loss: Optional[float] = None
    estimated = False
    if selections:
        fractions = [count / selections for count in counts]
        if gate_complete and sum(gate) > 0.0:
            gate_shares = [mass / sum(gate) for mass in gate]
        else:
            gate_shares = fractions
            estimated = True
        loss = load_balance_loss(fractions, gate_shares)
    return LayerRoutingSummary(
        layer=windows[0].layer, slice=slice_name, tokens=tokens,
        selections=selections, dropped=dropped,
        dropped_rate=(dropped / (selections + dropped)
                      if dropped is not None
                      and selections + dropped > 0 else None),
        num_experts=num_experts,
        dead_experts=tuple(i for i, c in enumerate(counts) if c == 0),
        effective_experts=(effective_experts(counts)
                           if selections else 0.0),
        load_balance_loss=loss, load_balance_estimated=estimated,
        max_ratio=max(ratios) if ratios else 0.0,
        min_ratio=min(ratios) if ratios else 0.0,
        sufficient=tokens >= min_tokens)


def audit_moe_routing(
        name: str, windows: Sequence[RoutingWindow],
        thresholds: Optional[MoeRoutingThresholds] = None,
) -> MoeRoutingSummary:
    """Judge a balanced routing claim from per layer telemetry.

    Verdicts: ``balanced`` when every layer and slice clears the
    share, dead expert, effective count, load balancing, and dropped
    bounds on enough tokens; ``imbalanced`` when any bound is
    breached on evidence that can carry it; ``unknown`` when the
    telemetry is thin, internally inconsistent, or missing the
    dropped count a declared capacity needs. A breach found on
    sufficient evidence convicts even if another layer is thin.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    limits = thresholds or MoeRoutingThresholds()
    rows = list(windows)
    if not rows:
        raise ValueError("windows must not be empty")
    seen_ids = set()
    by_layer: dict[str, list[RoutingWindow]] = {}
    for window in rows:
        if window.window_id:
            key = (window.layer, window.slice, window.window_id)
            if key in seen_ids:
                raise ValueError(f"duplicate window {key!r}")
            seen_ids.add(key)
        peers = by_layer.setdefault(window.layer, [])
        if peers and (peers[0].num_experts != window.num_experts
                      or peers[0].top_k != window.top_k):
            raise ValueError(
                f"layer {window.layer!r} mixes expert counts or top_k")
        peers.append(window)
    if limits.expected_shares is not None:
        for layer, peers in by_layer.items():
            if len(limits.expected_shares) != peers[0].num_experts:
                raise ValueError(
                    "expected_shares length does not match the expert "
                    f"count of layer {layer!r}")

    faults: list[str] = []
    unknowns: list[str] = []

    for window in rows:
        attempted = window.tokens * window.top_k
        if window.dropped is not None:
            if window.selections + window.dropped != attempted:
                unknowns.append(
                    f"{window.layer}/{window.slice}: selections landed "
                    f"({window.selections}) plus dropped "
                    f"({window.dropped}) do not equal tokens times "
                    f"top_k ({attempted}), so the telemetry cannot "
                    "support a balance claim")
        elif window.selections > attempted:
            unknowns.append(
                f"{window.layer}/{window.slice}: selections landed "
                f"({window.selections}) exceed tokens times top_k "
                f"({attempted})")
        if window.capacity_per_expert is not None:
            over = [i for i, c in enumerate(window.assignments)
                    if c > window.capacity_per_expert]
            if over:
                faults.append(
                    f"{window.layer}/{window.slice}: experts {over} "
                    f"took more than the declared capacity of "
                    f"{window.capacity_per_expert} selections")
            if window.dropped is None:
                unknowns.append(
                    f"{window.layer}/{window.slice}: capacity is "
                    "declared but dropped selections are unreported, "
                    "so overflow cannot be ruled out")

    layers = tuple(
        _rollup(peers, "all", limits.min_tokens_per_layer, limits)
        for peers in by_layer.values())
    slice_groups: dict[tuple[str, str], list[RoutingWindow]] = {}
    for window in rows:
        slice_groups.setdefault(
            (window.layer, window.slice), []).append(window)
    slices = tuple(
        _rollup(peers, slice_name, limits.min_tokens_per_slice, limits)
        for (layer, slice_name), peers in sorted(slice_groups.items()))

    # Per expert tests across every layer and slice in one family.
    # The whole-layer rollup is tested only when it is not already a
    # single slice, so the same selections are never counted twice.
    test_groups: list[tuple[str, str, list[RoutingWindow], bool]] = []
    for (layer, slice_name), peers in sorted(slice_groups.items()):
        test_groups.append((layer, slice_name, peers,
                            sum(w.tokens for w in peers)
                            >= limits.min_tokens_per_slice))
    for layer, peers in by_layer.items():
        if len({w.slice for w in peers}) > 1:
            test_groups.append((layer, "all", peers,
                                sum(w.tokens for w in peers)
                                >= limits.min_tokens_per_layer))

    raw: dict[str, float] = {}
    pending = []
    for layer, slice_name, peers, sufficient in test_groups:
        num_experts = peers[0].num_experts
        counts = [0] * num_experts
        for window in peers:
            for index, count in enumerate(window.assignments):
                counts[index] += count
        selections = sum(counts)
        expected = (limits.expected_shares or tuple(
            1.0 / num_experts for _ in range(num_experts)))
        for index, count in enumerate(counts):
            key = f"{layer}\x00{slice_name}\x00{index}"
            p_value = (_share_p_value(count, selections, expected[index])
                       if selections * expected[index] >= 10.0 else 1.0)
            raw[key] = p_value
            pending.append((layer, slice_name, index, count, selections,
                            expected[index], p_value, sufficient,
                            sum(1 for c in counts if c == 0)))
    adjusted = holm_adjust(raw) if raw else {}
    shares = []
    for (layer, slice_name, index, count, selections, expected,
         p_value, sufficient, dead_in_group) in pending:
        share = count / selections if selections else 0.0
        ratio = share / expected if expected else 0.0
        ci_lo, ci_hi = (wilson_interval(count, selections,
                                        limits.confidence)
                        if selections else (0.0, 1.0))
        p_holm = adjusted[f"{layer}\x00{slice_name}\x00{index}"]
        # A dead expert inside the declared allowance is a design
        # choice the caller already priced in, not a share fault.
        dead_allowed = count == 0 and dead_in_group <= limits.max_dead_experts
        flagged = bool(
            sufficient and not dead_allowed
            and (ratio > limits.max_share_ratio
                 or ratio < limits.min_share_ratio)
            and p_holm < limits.alpha)
        shares.append(ExpertShare(
            layer=layer, slice=slice_name, expert=index,
            assignments=count, selections=selections, share=share,
            expected_share=expected, ratio=ratio, ci_lo=ci_lo,
            ci_hi=ci_hi, p_value=p_value, p_holm=p_holm,
            flagged=flagged))
        if flagged:
            faults.append(
                f"{layer}/{slice_name} expert {index} took share "
                f"{share:.3f} against expected {expected:.3f} "
                f"(ratio {ratio:.2f}, Holm p {p_holm:.4f})")

    for row in layers:
        if (row.tokens < limits.min_tokens_per_layer
                and row.tokens >= limits.min_tokens_per_slice
                and len({w.slice for w in by_layer[row.layer]}) == 1):
            unknowns.append(
                f"{row.layer}/all: {row.tokens} tokens is below the "
                f"{limits.min_tokens_per_layer} token layer floor, "
                "so balance there is unproven")
    multi_slice = {layer for layer, peers in by_layer.items()
                   if len({w.slice for w in peers}) > 1}
    checked = list(slices) + [row for row in layers
                              if row.layer in multi_slice]
    for summary in checked:
        label = f"{summary.layer}/{summary.slice}"
        if not summary.sufficient:
            floor = (limits.min_tokens_per_layer
                     if summary.slice == "all"
                     and summary.layer in multi_slice
                     else limits.min_tokens_per_slice)
            unknowns.append(
                f"{label}: {summary.tokens} tokens is below the "
                f"{floor} token floor, so balance there is unproven")
            continue
        if len(summary.dead_experts) > limits.max_dead_experts:
            faults.append(
                f"{label}: experts {list(summary.dead_experts)} took "
                "no selections at all")
        effective_fraction = (summary.effective_experts
                              / summary.num_experts)
        if effective_fraction < limits.min_effective_fraction:
            faults.append(
                f"{label}: effective expert count "
                f"{summary.effective_experts:.2f} of "
                f"{summary.num_experts} is below the "
                f"{limits.min_effective_fraction:.2f} fraction floor")
        if (summary.load_balance_loss is not None
                and not summary.load_balance_estimated
                and summary.load_balance_loss
                > limits.max_load_balance_loss):
            faults.append(
                f"{label}: load balancing loss "
                f"{summary.load_balance_loss:.3f} exceeds "
                f"{limits.max_load_balance_loss:.3f}")
        if (summary.dropped_rate is not None
                and summary.dropped_rate > limits.max_dropped_rate):
            faults.append(
                f"{label}: dropped selection rate "
                f"{summary.dropped_rate:.4f} exceeds "
                f"{limits.max_dropped_rate:.4f}")

    total_tokens = sum(w.tokens for w in rows)
    total_selections = sum(w.selections for w in rows)
    total_dropped = (sum(w.dropped for w in rows)
                     if all(w.dropped is not None for w in rows)
                     else None)
    if faults:
        verdict = "imbalanced"
        reasons = tuple(faults + unknowns)
    elif unknowns:
        verdict = "unknown"
        reasons = tuple(unknowns)
    else:
        verdict = "balanced"
        reasons = (
            f"every layer and slice held share ratios inside "
            f"[{limits.min_share_ratio}, {limits.max_share_ratio}] "
            "after Holm correction, with no dead experts beyond the "
            "allowance and dropped selections inside the bound",)
    return MoeRoutingSummary(
        name=name, verdict=verdict, reasons=reasons,
        total_tokens=total_tokens, total_selections=total_selections,
        dropped_rate=(total_dropped / (total_selections + total_dropped)
                      if total_dropped is not None
                      and total_selections + total_dropped > 0 else None),
        layers=layers, slices=slices, expert_shares=tuple(shares))


def moe_routing_markdown(summary: MoeRoutingSummary) -> str:
    """Render the audit as a markdown table per layer and slice."""
    lines = [
        f"## Mixture of experts routing audit: {summary.name}",
        "",
        f"Verdict: **{summary.verdict}** over "
        f"{summary.total_tokens} tokens and "
        f"{summary.total_selections} selections.",
        "",
        "| layer | slice | tokens | effective experts | dead | "
        "load balance loss | dropped rate | share ratio range |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in summary.slices:
        loss = ("n/a" if row.load_balance_loss is None else
                f"{row.load_balance_loss:.3f}"
                + (" (estimated)" if row.load_balance_estimated else ""))
        dropped = ("unreported" if row.dropped_rate is None
                   else f"{row.dropped_rate:.4f}")
        lines.append(
            f"| {row.layer} | {row.slice} | {row.tokens} | "
            f"{row.effective_experts:.2f} of {row.num_experts} | "
            f"{list(row.dead_experts)} | {loss} | {dropped} | "
            f"{row.min_ratio:.2f} to {row.max_ratio:.2f} |")
    lines.append("")
    for reason in summary.reasons:
        lines.append(f"- {reason}")
    return "\n".join(lines) + "\n"
