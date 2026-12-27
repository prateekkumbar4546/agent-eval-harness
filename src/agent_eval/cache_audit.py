"""Prefix cache audit: when a latency win is only a warmer cache.

Modern inference servers reuse the key-value cache for a shared
prompt prefix. The second run over the same suite, the run that
happens to share a long system prompt with whatever ran before it,
or the candidate evaluated after the baseline warmed the cache all
skip most of prefill. Time to first token falls, total latency
falls, and where cached input tokens are billed at a discount the
cost falls too. None of that says the candidate is faster or
cheaper. It says the cache was warm.

This is the quiet failure in latency and cost comparisons between
two eval runs. The harness already accounts for cost and latency,
but a token total cannot tell a cold prefill from a cache hit, so
a comparison can credit a model swap, a prompt change, or a
serving change with an improvement that belongs to cache state.
The reverse also happens: the candidate runs cold against a warm
baseline and a real improvement is buried.

This module makes cache state a measured input to the comparison
instead of a hidden variable:

- Each request record carries prompt tokens, cached prefix tokens
  (``None`` when the provider or server did not report them), and
  latency, with optional time to first token and output tokens.
- ``summarise_cache_run`` reports the token-weighted hit rate,
  uncached prefill tokens, cold and warm request counts, latency
  split by cold and warm strata, and, when cached and uncached
  input prices are supplied, billed input cost next to the
  cold-equivalent cost the same prompts would have paid with an
  empty cache. Prices are never invented: without both prices the
  cost fields are ``None``, not zero.
- ``compare_cache_runs`` audits a baseline against a candidate and
  returns one of three verdicts. ``contaminated`` when the hit
  rate moved enough to explain the headline latency move, or when
  the headline direction reverses inside both the cold and warm
  strata (the mix shifted, not the speed). ``unknown`` when too
  many requests lack cache telemetry to judge, because an
  unreported hit rate is not a zero hit rate. ``comparable``
  otherwise, including the case where the hit rate moved but the
  cold stratum, where neither run got cache help, confirms the
  headline direction at a similar size.

Stratification is the honest part. A cache-normalised latency
estimate would need a prefill rate, a decode rate, and assumptions
about batching that the caller did not measure. Comparing cold
requests against cold requests and warm against warm needs none of
that. When a stratum is too small to compare, the audit says so
and leans on the hit-rate shift alone rather than pretending a
median of two requests settles anything.

Inputs are caller measurements, typically from provider usage
fields (cached input tokens) or server logs (prefix cache hit
tokens). Nothing here runs a model, talks to a server, or infers
cache state from latency. Thresholds are starting points to set
before looking at which run won.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .accounting import percentile

__all__ = [
    "CacheAuditThresholds",
    "CacheComparison",
    "CacheRunSummary",
    "RequestCacheRecord",
    "cache_audit_markdown",
    "compare_cache_runs",
    "summarise_cache_run",
]

VERDICTS = ("comparable", "contaminated", "unknown")


def _check_nonnegative(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _check_count(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


def _check_fraction(name: str, value: Any) -> None:
    _check_nonnegative(name, value)
    if value > 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")


@dataclass(frozen=True)
class RequestCacheRecord:
    """Caller measurements for one request.

    ``cached_tokens`` is the number of prompt tokens served from
    the prefix cache, as reported by the provider or server, or
    ``None`` when nobody reported it. ``latency_ms`` is end to end
    request latency; ``ttft_ms`` is time to first token when
    measured, which is where a prefix hit shows up first.
    """

    request_id: str
    prompt_tokens: int
    latency_ms: float
    cached_tokens: Optional[int] = None
    ttft_ms: Optional[float] = None
    output_tokens: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        _check_count("prompt_tokens", self.prompt_tokens)
        _check_nonnegative("latency_ms", self.latency_ms)
        if self.cached_tokens is not None:
            _check_count("cached_tokens", self.cached_tokens)
            if self.cached_tokens > self.prompt_tokens:
                raise ValueError(
                    "cached_tokens cannot exceed prompt_tokens, got "
                    f"{self.cached_tokens} > {self.prompt_tokens}")
        if self.ttft_ms is not None:
            _check_nonnegative("ttft_ms", self.ttft_ms)
            if self.ttft_ms > self.latency_ms:
                raise ValueError(
                    "ttft_ms cannot exceed latency_ms, got "
                    f"{self.ttft_ms} > {self.latency_ms}")
        _check_count("output_tokens", self.output_tokens)

    @property
    def hit_fraction(self) -> Optional[float]:
        """Share of the prompt served from cache, or None if unknown.

        A zero-token prompt has no prefix to reuse, so its hit
        fraction is 0.0 when cache state was reported at all.
        """
        if self.cached_tokens is None:
            return None
        if self.prompt_tokens == 0:
            return 0.0
        return self.cached_tokens / self.prompt_tokens

    @property
    def uncached_tokens(self) -> Optional[int]:
        """Prefill tokens actually computed, or None if unknown."""
        if self.cached_tokens is None:
            return None
        return self.prompt_tokens - self.cached_tokens


@dataclass(frozen=True)
class CacheAuditThresholds:
    """Thresholds for calling a comparison cache-contaminated.

    Defaults are starting points, not findings. A token-weighted
    hit-rate shift above 0.10 between runs is large enough to move
    latency and billed cost on its own. A request counts as warm
    when at least half its prompt came from cache. A stratum needs
    at least 3 requests on each side before its median is treated
    as evidence. More than 5 percent of requests without cache
    telemetry makes the verdict unknown rather than comparable.
    The cold stratum confirms the headline when its latency delta
    has the same sign and at least half the headline size.
    """

    max_hit_rate_delta: float = 0.10
    warm_hit_fraction: float = 0.5
    min_stratum_requests: int = 3
    max_unknown_fraction: float = 0.05
    confirmation_ratio: float = 0.5

    def __post_init__(self) -> None:
        _check_fraction("max_hit_rate_delta", self.max_hit_rate_delta)
        _check_fraction("warm_hit_fraction", self.warm_hit_fraction)
        _check_count("min_stratum_requests", self.min_stratum_requests)
        if self.min_stratum_requests < 1:
            raise ValueError("min_stratum_requests must be >= 1")
        _check_fraction("max_unknown_fraction", self.max_unknown_fraction)
        _check_fraction("confirmation_ratio", self.confirmation_ratio)


@dataclass(frozen=True)
class CacheRunSummary:
    """Cache accounting for one run.

    ``hit_rate`` is token-weighted over requests with reported
    cache state: total cached tokens over total prompt tokens for
    those requests. It is ``None`` when no request reported cache
    state, never zero by default. Latency medians are ``None``
    for an empty stratum. Cost fields are ``None`` unless both
    input prices were supplied and at least one request reported
    cache state; they cover input tokens only, because output
    tokens are never served from the prefix cache.
    """

    name: str
    requests: int
    known_requests: int
    unknown_fraction: float
    prompt_tokens: int
    cached_tokens: int
    uncached_tokens: int
    hit_rate: Optional[float]
    cold_requests: int
    warm_requests: int
    median_latency_ms: Optional[float]
    p95_latency_ms: Optional[float]
    cold_median_latency_ms: Optional[float]
    warm_median_latency_ms: Optional[float]
    cold_median_ttft_ms: Optional[float]
    warm_median_ttft_ms: Optional[float]
    billed_input_cost_usd: Optional[float]
    cold_equivalent_input_cost_usd: Optional[float]
    cache_saving_fraction: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "requests": self.requests,
            "known_requests": self.known_requests,
            "unknown_fraction": round(self.unknown_fraction, 6),
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "uncached_tokens": self.uncached_tokens,
            "hit_rate": (round(self.hit_rate, 6)
                         if self.hit_rate is not None else None),
            "cold_requests": self.cold_requests,
            "warm_requests": self.warm_requests,
            "median_latency_ms": self.median_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "cold_median_latency_ms": self.cold_median_latency_ms,
            "warm_median_latency_ms": self.warm_median_latency_ms,
            "cold_median_ttft_ms": self.cold_median_ttft_ms,
            "warm_median_ttft_ms": self.warm_median_ttft_ms,
            "billed_input_cost_usd": self.billed_input_cost_usd,
            "cold_equivalent_input_cost_usd":
                self.cold_equivalent_input_cost_usd,
            "cache_saving_fraction": (
                round(self.cache_saving_fraction, 6)
                if self.cache_saving_fraction is not None else None),
        }


def _median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return percentile(values, 50)


def summarise_cache_run(
    name: str,
    records: Sequence[RequestCacheRecord],
    thresholds: Optional[CacheAuditThresholds] = None,
    *,
    uncached_input_per_million: Optional[float] = None,
    cached_input_per_million: Optional[float] = None,
) -> CacheRunSummary:
    """Account for cache state in one run.

    Token totals cover only requests with reported cache state, so
    an unknown request never dilutes the hit rate as a fake cold
    request. Its latency still counts in the overall median,
    because the latency was measured even when the cache state
    was not. Supply both input prices (USD per million tokens) to
    get billed versus cold-equivalent input cost; supplying one
    without the other is an error, since half a price table would
    invent the other half.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    if not records:
        raise ValueError("records must contain at least one request")
    seen: set[str] = set()
    for record in records:
        if record.request_id in seen:
            raise ValueError(
                f"duplicate request_id {record.request_id!r} in run {name!r}")
        seen.add(record.request_id)
    if (uncached_input_per_million is None) != (
            cached_input_per_million is None):
        raise ValueError(
            "supply both uncached and cached input prices or neither")
    if uncached_input_per_million is not None:
        _check_nonnegative("uncached_input_per_million",
                           uncached_input_per_million)
        _check_nonnegative("cached_input_per_million",
                           cached_input_per_million)
    limits = thresholds or CacheAuditThresholds()

    known = [r for r in records if r.cached_tokens is not None]
    warm = [r for r in known
            if (r.hit_fraction or 0.0) >= limits.warm_hit_fraction]
    cold = [r for r in known
            if (r.hit_fraction or 0.0) < limits.warm_hit_fraction]
    prompt_tokens = sum(r.prompt_tokens for r in known)
    cached_tokens = sum(r.cached_tokens or 0 for r in known)
    hit_rate = (cached_tokens / prompt_tokens) if prompt_tokens else None

    billed = cold_equivalent = saving = None
    if uncached_input_per_million is not None and known:
        billed = (
            (prompt_tokens - cached_tokens) * uncached_input_per_million
            + cached_tokens * cached_input_per_million
        ) / 1_000_000
        cold_equivalent = (
            prompt_tokens * uncached_input_per_million / 1_000_000)
        if cold_equivalent > 0:
            saving = 1.0 - billed / cold_equivalent

    latencies = [r.latency_ms for r in records]
    return CacheRunSummary(
        name=name,
        requests=len(records),
        known_requests=len(known),
        unknown_fraction=(len(records) - len(known)) / len(records),
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        uncached_tokens=prompt_tokens - cached_tokens,
        hit_rate=hit_rate,
        cold_requests=len(cold),
        warm_requests=len(warm),
        median_latency_ms=_median(latencies),
        p95_latency_ms=percentile(latencies, 95),
        cold_median_latency_ms=_median([r.latency_ms for r in cold]),
        warm_median_latency_ms=_median([r.latency_ms for r in warm]),
        cold_median_ttft_ms=_median(
            [r.ttft_ms for r in cold if r.ttft_ms is not None]),
        warm_median_ttft_ms=_median(
            [r.ttft_ms for r in warm if r.ttft_ms is not None]),
        billed_input_cost_usd=billed,
        cold_equivalent_input_cost_usd=cold_equivalent,
        cache_saving_fraction=saving,
    )


@dataclass(frozen=True)
class CacheComparison:
    """Audit verdict for a baseline versus candidate comparison.

    Deltas are candidate minus baseline. Latency deltas are
    fractions of the baseline median, so -0.40 is a 40 percent
    faster headline. Stratum deltas are ``None`` when either side
    has too few requests in that stratum to compare.
    """

    verdict: str
    baseline: CacheRunSummary
    candidate: CacheRunSummary
    hit_rate_delta: Optional[float]
    headline_latency_delta: Optional[float]
    cold_latency_delta: Optional[float]
    warm_latency_delta: Optional[float]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        def rounded(value: Optional[float]) -> Optional[float]:
            return round(value, 6) if value is not None else None

        return {
            "verdict": self.verdict,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "hit_rate_delta": rounded(self.hit_rate_delta),
            "headline_latency_delta": rounded(self.headline_latency_delta),
            "cold_latency_delta": rounded(self.cold_latency_delta),
            "warm_latency_delta": rounded(self.warm_latency_delta),
            "reasons": list(self.reasons),
        }


def _delta_fraction(baseline: Optional[float],
                    candidate: Optional[float]) -> Optional[float]:
    if baseline is None or candidate is None or baseline == 0:
        return None
    return (candidate - baseline) / baseline


def _stratum_delta(baseline: CacheRunSummary, candidate: CacheRunSummary,
                   stratum: str, limits: CacheAuditThresholds
                   ) -> Optional[float]:
    base_count = getattr(baseline, f"{stratum}_requests")
    cand_count = getattr(candidate, f"{stratum}_requests")
    if (base_count < limits.min_stratum_requests
            or cand_count < limits.min_stratum_requests):
        return None
    return _delta_fraction(
        getattr(baseline, f"{stratum}_median_latency_ms"),
        getattr(candidate, f"{stratum}_median_latency_ms"))


def compare_cache_runs(
    baseline_name: str,
    baseline_records: Sequence[RequestCacheRecord],
    candidate_name: str,
    candidate_records: Sequence[RequestCacheRecord],
    thresholds: Optional[CacheAuditThresholds] = None,
    *,
    uncached_input_per_million: Optional[float] = None,
    cached_input_per_million: Optional[float] = None,
) -> CacheComparison:
    """Audit whether cache state contaminates a latency comparison.

    The verdict is ``unknown`` when either run has too many
    requests without cache telemetry, or no hit rate at all.
    It is ``contaminated`` when the headline latency direction
    reverses inside both comparable strata, or when the hit rate
    shifted past the threshold in the direction that flatters (or
    buries) the candidate and the cold stratum does not confirm
    the headline. Otherwise it is ``comparable`` and the reasons
    say which checks ran, so a clean verdict is an audit trail and
    not a shrug.
    """
    limits = thresholds or CacheAuditThresholds()
    baseline = summarise_cache_run(
        baseline_name, baseline_records, limits,
        uncached_input_per_million=uncached_input_per_million,
        cached_input_per_million=cached_input_per_million)
    candidate = summarise_cache_run(
        candidate_name, candidate_records, limits,
        uncached_input_per_million=uncached_input_per_million,
        cached_input_per_million=cached_input_per_million)

    headline = _delta_fraction(baseline.median_latency_ms,
                               candidate.median_latency_ms)
    cold_delta = _stratum_delta(baseline, candidate, "cold", limits)
    warm_delta = _stratum_delta(baseline, candidate, "warm", limits)
    hit_delta = None
    if baseline.hit_rate is not None and candidate.hit_rate is not None:
        hit_delta = candidate.hit_rate - baseline.hit_rate

    reasons: list[str] = []
    unknown = False
    for summary in (baseline, candidate):
        if summary.hit_rate is None:
            unknown = True
            reasons.append(
                f"{summary.name} reported no cache telemetry, so its "
                "hit rate is unknown, not zero")
        elif summary.unknown_fraction > limits.max_unknown_fraction:
            unknown = True
            reasons.append(
                f"{summary.name} has cache telemetry missing for "
                f"{summary.unknown_fraction:.1%} of requests, above "
                f"the {limits.max_unknown_fraction:.1%} limit")
    if unknown:
        return CacheComparison(
            verdict="unknown", baseline=baseline, candidate=candidate,
            hit_rate_delta=hit_delta, headline_latency_delta=headline,
            cold_latency_delta=cold_delta, warm_latency_delta=warm_delta,
            reasons=tuple(reasons))

    assert hit_delta is not None  # both hit rates known past this point
    reasons.append(
        f"hit rate {baseline.hit_rate:.1%} to {candidate.hit_rate:.1%} "
        f"(delta {hit_delta:+.1%}, limit "
        f"{limits.max_hit_rate_delta:.1%})")
    if headline is not None:
        reasons.append(f"headline median latency delta {headline:+.1%}")
    for label, delta in (("cold", cold_delta), ("warm", warm_delta)):
        if delta is None:
            reasons.append(
                f"{label} stratum too small to compare "
                f"(needs {limits.min_stratum_requests} requests a side)")
        else:
            reasons.append(f"{label} stratum median latency delta "
                           f"{delta:+.1%}")

    # Mix shift: headline moves one way, both strata the other.
    if (headline is not None and headline != 0
            and cold_delta is not None and warm_delta is not None
            and cold_delta * headline < 0 and warm_delta * headline < 0):
        reasons.append(
            "headline direction reverses inside both strata, so the "
            "cold and warm mix shifted rather than the speed")
        return CacheComparison(
            verdict="contaminated", baseline=baseline, candidate=candidate,
            hit_rate_delta=hit_delta, headline_latency_delta=headline,
            cold_latency_delta=cold_delta, warm_latency_delta=warm_delta,
            reasons=tuple(reasons))

    # Cache shift in the direction that explains the headline: a
    # warmer candidate looking faster, or a colder candidate
    # looking slower. Either way the headline is not the model.
    explains = (
        headline is not None and headline != 0
        and abs(hit_delta) > limits.max_hit_rate_delta
        and hit_delta * headline < 0)
    if explains:
        confirmed = (
            cold_delta is not None
            and cold_delta * headline > 0
            and abs(cold_delta)
            >= limits.confirmation_ratio * abs(headline))
        if confirmed:
            reasons.append(
                "hit rate shifted, but the cold stratum confirms the "
                "headline direction at a similar size, so the move "
                "survives with no cache help on either side")
        else:
            reasons.append(
                "hit rate shifted past the limit in the direction "
                "that explains the headline, and the cold stratum "
                "does not confirm it; rerun with matched cache "
                "state or compare cold requests only")
            return CacheComparison(
                verdict="contaminated", baseline=baseline,
                candidate=candidate, hit_rate_delta=hit_delta,
                headline_latency_delta=headline,
                cold_latency_delta=cold_delta,
                warm_latency_delta=warm_delta, reasons=tuple(reasons))
    elif abs(hit_delta) > limits.max_hit_rate_delta:
        reasons.append(
            "hit rate shifted past the limit, but against the "
            "headline direction, so cache state is not what "
            "produced the headline")
    return CacheComparison(
        verdict="comparable", baseline=baseline, candidate=candidate,
        hit_rate_delta=hit_delta, headline_latency_delta=headline,
        cold_latency_delta=cold_delta, warm_latency_delta=warm_delta,
        reasons=tuple(reasons))


def _fmt(value: Optional[float], spec: str) -> str:
    return format(value, spec) if value is not None else "n/a"


def cache_audit_markdown(comparison: CacheComparison) -> str:
    """Render the audit as a small markdown table plus reasons."""
    lines = [
        f"Cache audit verdict: **{comparison.verdict}**",
        "",
        "| run | requests | hit rate | cold | warm | median ms | "
        "cold median ms | warm median ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in (comparison.baseline, comparison.candidate):
        lines.append(
            f"| {summary.name} | {summary.requests} | "
            f"{_fmt(summary.hit_rate, '.1%')} | {summary.cold_requests} | "
            f"{summary.warm_requests} | "
            f"{_fmt(summary.median_latency_ms, '.1f')} | "
            f"{_fmt(summary.cold_median_latency_ms, '.1f')} | "
            f"{_fmt(summary.warm_median_latency_ms, '.1f')} |")
    lines.append("")
    lines.append(
        f"Hit rate delta {_fmt(comparison.hit_rate_delta, '+.1%')}, "
        f"headline latency delta "
        f"{_fmt(comparison.headline_latency_delta, '+.1%')}, "
        f"cold stratum {_fmt(comparison.cold_latency_delta, '+.1%')}, "
        f"warm stratum {_fmt(comparison.warm_latency_delta, '+.1%')}.")
    lines.append("")
    for reason in comparison.reasons:
        lines.append(f"- {reason}")
    return "\n".join(lines) + "\n"
