"""End to end demo: run three agents, gate one, sample one, classify
failures, compare tag slices, leaderboard.

Run from the repo root:

    PYTHONPATH=src python3 examples/demo.py
"""

from pathlib import Path

from agent_eval import (
    AGENTS, AgentResult, GateConfig, calibrate_judges, compare_reports,
    compare_slices, leaderboard_markdown,
    load_suite, run_sampling, run_seeded_faults, run_suite,
    sprt_paired, summarise_failures, summarise_pareto,
    summarise_repeatability,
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
    # Quality, cost, and latency together: good dominates both
    # other runs, so it is the whole frontier.
    frontier = summarise_pareto(reports)
    print("quality, cost, latency frontier:")
    print(f"  frontier: {[e.name for e in frontier.frontier]}")
    for entry in frontier.dominated:
        print(f"  {entry.name} dominated by {entry.dominated_by}")

    print()
    # A deterministic stand-in for a sampled agent that only gets each
    # task right on odd attempts: capable with retries, unreliable
    # without them. pass@k and pass^k say those two things separately.
    attempts_seen = {}

    def sometimes(task):
        attempts_seen[task.task_id] = attempts_seen.get(task.task_id, 0) + 1
        if attempts_seen[task.task_id] % 2 == 0:
            return AgentResult("not sure", latency_ms=100.0)
        return AGENTS["good"](task)

    sampled = run_sampling(sometimes, suite, attempts=5,
                           agent_name="sometimes", ks=[1, 3, 5])
    print(sampled.summary.summary())

    # The same attempts through the repeatability lens: every task
    # flips on alternate attempts, so no single run of this agent
    # should gate anything.
    print()
    print("sometimes agent repeatability across its attempts:")
    repeatability = summarise_repeatability(sampled.reports)
    print(f"  flip rate {repeatability.flip_rate:.3f}, "
          f"Fleiss kappa {repeatability.kappa:.3f}, "
          f"pass rate std {repeatability.pass_rate_std:.3f}, "
          f"verdict {repeatability.verdict}")

    print()
    print("why the bad agent failed, by cause:")
    print(summarise_failures([reports[1]]).summary())

    print()
    print("good vs bad by tag slice (Holm-adjusted verdicts):")
    slices = compare_slices(reports[0], reports[1])
    for item in slices.slices:
        print(f"  {item.tag}: {item.baseline_passed}/{item.tasks} to "
              f"{item.candidate_passed}/{item.tasks} "
              f"(delta {item.pass_rate_delta:+.3f}, "
              f"Holm p = {item.mcnemar_p_holm:.4f}) {item.verdict}")
    print(f"  masked regressions: {slices.masked_regressions}")

    print()
    # A judge that passes everything is only as good as the base
    # rate. Kappa says so; accuracy alone would not.
    gold = ["pass"] * 50 + ["fail"] * 50
    careful = (["pass"] * 46 + ["fail"] * 4
               + ["fail"] * 46 + ["pass"] * 4)
    calibration = calibrate_judges(
        gold, {"careful": careful, "lenient": ["pass"] * 100})
    print("judge calibration against gold labels:")
    for judge in calibration.judges:
        print(f"  {judge.name}: accuracy {judge.accuracy:.3f}, "
              f"kappa {judge.kappa:.3f}, verdict {judge.verdict}")

    print()
    # Sequentially, bad to good is decided before the suite ends:
    # eleven straight fixes cross the boundary, so a live run in
    # this order could stop there with its error rates intact.
    sequential = sprt_paired(reports[1], reports[0])
    print("bad to good, sequential test:")
    print(f"  decision {sequential.decision} after "
          f"{sequential.tasks_examined} of "
          f"{sequential.tasks_total} tasks "
          f"({sequential.tasks_saved} not examined), verdict "
          f"{sequential.verdict}")

    print()
    faults = run_seeded_faults()
    print(f"seeded faults caught: {faults['caught']}/{faults['total']}")

    print()
    print(leaderboard_markdown(reports, title="Smoke suite leaderboard"))


if __name__ == "__main__":
    main()
