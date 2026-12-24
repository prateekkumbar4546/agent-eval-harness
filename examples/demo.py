"""End to end demo: run three agents, gate one, print a leaderboard.

Run from the repo root:

    PYTHONPATH=src python3 examples/demo.py
"""

from pathlib import Path

from agent_eval import (
    AGENTS, GateConfig, compare_reports, leaderboard_markdown,
    load_suite, run_seeded_faults, run_suite,
)

SUITE = Path(__file__).parent / "suites" / "smoke.json"


def main() -> None:
    suite = load_suite(SUITE)
    reports = []
    for name in ("good", "bad", "expensive"):
        report = run_suite(AGENTS[name], suite, agent_name=name)
        reports.append(report)
        print(report.headline())

    print()
    gate = compare_reports(
        reports[0], reports[2],
        GateConfig(max_cost_increase_frac=0.10,
                   max_latency_p95_increase_frac=0.50))
    print("good vs expensive, cost and latency gated:")
    print(gate.summary())

    print()
    faults = run_seeded_faults()
    print(f"seeded faults caught: {faults['caught']}/{faults['total']}")

    print()
    print(leaderboard_markdown(reports, title="Smoke suite leaderboard"))


if __name__ == "__main__":
    main()
