"""Cost and latency accounting.

Costs come from three places, in order: a cost the agent reported, a
price table applied to token counts, or nothing (counted as zero and
flagged unpriced, never invented). Latency is reported or measured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class PriceTable:
    """Prices in USD per million tokens."""

    input_per_million: float = 0.0
    output_per_million: float = 0.0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_per_million
            + output_tokens * self.output_per_million
        ) / 1_000_000

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PriceTable | None":
        if not data:
            return None
        return cls(
            input_per_million=float(data.get("input_per_million", 0.0)),
            output_per_million=float(data.get("output_per_million", 0.0)),
        )


def percentile(values: Iterable[float], pct: float) -> float:
    """Nearest-rank percentile. Empty input gives 0.0."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    if pct <= 0:
        return ordered[0]
    if pct >= 100:
        return ordered[-1]
    rank = math.ceil(pct / 100.0 * len(ordered))
    return ordered[max(0, min(rank - 1, len(ordered) - 1))]


def summarise(values: Iterable[float]) -> dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"count": 0, "total": 0.0, "mean": 0.0, "min": 0.0,
                "max": 0.0, "p50": 0.0, "p95": 0.0}
    return {
        "count": len(vals),
        "total": sum(vals),
        "mean": sum(vals) / len(vals),
        "min": min(vals),
        "max": max(vals),
        "p50": percentile(vals, 50),
        "p95": percentile(vals, 95),
    }


@dataclass
class Accounting:
    total_cost_usd: float = 0.0
    unpriced_tasks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency: dict[str, float] | None = None
    cost_per_passed_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cost_usd": round(self.total_cost_usd, 10),
            "unpriced_tasks": self.unpriced_tasks,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency or summarise([]),
            "cost_per_passed_usd": (
                round(self.cost_per_passed_usd, 10)
                if self.cost_per_passed_usd is not None else None
            ),
        }
