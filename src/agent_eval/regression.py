"""Regression gates: compare a candidate run against a baseline.

A gate answers one question for CI: is this run allowed to ship?
Thresholds are explicit and every violation names the numbers, so a
red build explains itself without opening the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .runner import RunReport


@dataclass
class GateConfig:
    """Allowed movement from baseline to candidate.

    ``None`` disables a check. Drops and increases are fractions:
    ``max_pass_rate_drop=0.02`` allows losing two points of pass rate.
    """

    max_pass_rate_drop: float | None = 0.0
    max_score_drop: float | None = 0.0
    max_cost_increase_frac: float | None = None
    max_latency_p95_increase_frac: float | None = None
    allow_new_failures: bool = False
    min_pass_rate: float | None = None


@dataclass
class GateResult:
    passed: bool
    violations: list[str] = field(default_factory=list)
    newly_failing: list[str] = field(default_factory=list)
    fixed: list[str] = field(default_factory=list)
    deltas: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": self.violations,
            "newly_failing": self.newly_failing,
            "fixed": self.fixed,
            "deltas": {k: round(v, 6) for k, v in self.deltas.items()},
        }

    def summary(self) -> str:
        if self.passed:
            return "gate PASSED"
        lines = ["gate FAILED:"]
        lines.extend(f"- {v}" for v in self.violations)
        return "\n".join(lines)


def compare_reports(
    baseline: RunReport,
    candidate: RunReport,
    config: GateConfig | None = None,
) -> GateResult:
    config = config or GateConfig()
    violations: list[str] = []

    if baseline.suite_name != candidate.suite_name:
        violations.append(
            f"suite mismatch: baseline {baseline.suite_name!r} "
            f"vs candidate {candidate.suite_name!r}")
    if baseline.suite_version != candidate.suite_version:
        violations.append(
            f"suite version mismatch: baseline v{baseline.suite_version} "
            f"vs candidate v{candidate.suite_version}")

    base_by_id = {o.task_id: o for o in baseline.outcomes}
    cand_by_id = {o.task_id: o for o in candidate.outcomes}
    newly_failing = sorted(
        tid for tid, base in base_by_id.items()
        if base.passed and tid in cand_by_id and not cand_by_id[tid].passed
    )
    fixed = sorted(
        tid for tid, base in base_by_id.items()
        if not base.passed and tid in cand_by_id and cand_by_id[tid].passed
    )
    missing = sorted(set(base_by_id) - set(cand_by_id))
    if missing:
        violations.append(f"candidate is missing tasks from baseline: {missing}")
    if newly_failing and not config.allow_new_failures:
        violations.append(f"newly failing tasks: {newly_failing}")

    pass_drop = baseline.pass_rate - candidate.pass_rate
    score_drop = baseline.weighted_score - candidate.weighted_score
    base_cost = baseline.accounting().total_cost_usd
    cand_cost = candidate.accounting().total_cost_usd
    cost_frac = (cand_cost - base_cost) / base_cost if base_cost > 0 else 0.0
    base_p95 = baseline.accounting().latency["p95"]
    cand_p95 = candidate.accounting().latency["p95"]
    latency_frac = (cand_p95 - base_p95) / base_p95 if base_p95 > 0 else 0.0

    if config.max_pass_rate_drop is not None and pass_drop > config.max_pass_rate_drop:
        violations.append(
            f"pass rate dropped {pass_drop:.3f} "
            f"({baseline.pass_rate:.3f} to {candidate.pass_rate:.3f}), "
            f"allowed {config.max_pass_rate_drop:.3f}")
    if config.max_score_drop is not None and score_drop > config.max_score_drop:
        violations.append(
            f"weighted score dropped {score_drop:.3f} "
            f"({baseline.weighted_score:.3f} to {candidate.weighted_score:.3f}), "
            f"allowed {config.max_score_drop:.3f}")
    if config.max_cost_increase_frac is not None and cost_frac > config.max_cost_increase_frac:
        violations.append(
            f"cost rose {cost_frac:.1%} (${base_cost:.4f} to ${cand_cost:.4f}), "
            f"allowed {config.max_cost_increase_frac:.1%}")
    if (config.max_latency_p95_increase_frac is not None
            and latency_frac > config.max_latency_p95_increase_frac):
        violations.append(
            f"p95 latency rose {latency_frac:.1%} "
            f"({base_p95:.1f}ms to {cand_p95:.1f}ms), "
            f"allowed {config.max_latency_p95_increase_frac:.1%}")
    if config.min_pass_rate is not None and candidate.pass_rate < config.min_pass_rate:
        violations.append(
            f"pass rate {candidate.pass_rate:.3f} below floor {config.min_pass_rate:.3f}")

    return GateResult(
        passed=not violations,
        violations=violations,
        newly_failing=newly_failing,
        fixed=fixed,
        deltas={
            "pass_rate": candidate.pass_rate - baseline.pass_rate,
            "weighted_score": candidate.weighted_score - baseline.weighted_score,
            "cost_usd": cand_cost - base_cost,
            "cost_frac": cost_frac,
            "latency_p95_ms": cand_p95 - base_p95,
            "latency_p95_frac": latency_frac,
        },
    )
