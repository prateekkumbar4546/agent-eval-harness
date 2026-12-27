"""Quality, cost, and latency frontier over five configurations.

Run from the repo root:

    PYTHONPATH=src python3 examples/pareto.py

The five reports are constructed directly, with round reported
scores, costs, and latencies, so the arithmetic can be checked by
hand. They are illustrative inputs, not measurements of any system.
In real use the inputs are saved run reports from ``run --out``.
"""

from agent_eval import pareto_markdown, summarise_pareto
from agent_eval.runner import RunReport, TaskOutcome


def report(name, score, total_cost, latency_ms, tasks=10):
    return RunReport(
        suite_name="support", suite_version="3", agent_name=name,
        outcomes=[
            TaskOutcome(
                task_id=f"t{i}", passed=score >= 0.5, score=score,
                weight=1.0, grader="exact", reason="",
                cost_usd=total_cost / tasks, latency_ms=latency_ms)
            for i in range(tasks)])


def main() -> None:
    reports = [
        report("budget", 0.70, 0.10, 300.0),
        report("balanced", 0.85, 0.40, 350.0),
        report("swift", 0.80, 0.60, 120.0),
        report("premium", 0.92, 1.60, 500.0),
        report("bloated", 0.88, 2.00, 900.0),
    ]
    summary = summarise_pareto(reports)
    print(summary.summary())
    print()
    # A budget question gets a budget answer: at most $0.50 total
    # and at most 400ms p95, best quality first.
    chosen = summary.select(max_cost_usd=0.50, max_latency_ms=400.0)
    print("under $0.50 and 400ms:", [e.name for e in chosen])
    print()
    print(pareto_markdown(summary), end="")


if __name__ == "__main__":
    main()
