"""Sequential testing over a constructed pair of runs.

Run from the repo root:

    PYTHONPATH=src python3 examples/sprt.py

The two reports are constructed directly, in a repeating block of
ten tasks: four both pass, two both fail, three the candidate fixes,
one the candidate breaks. Flips therefore favour the candidate
three to one, and the sequential test is asked, before any outcome
is examined, to detect theta1 = 0.65 (65 percent of flips going the
candidate's way) at alpha 0.05 and beta 0.20. The numbers are
illustrative inputs, not measurements of any system. In real use
the inputs are saved run reports from ``run --out``, examined in
task order, and the same test fed live through ``PairedSPRT`` stops
the run itself instead of replaying it.
"""

from agent_eval import plan_sprt, sprt_paired, theta1_for_delta
from agent_eval.runner import RunReport, TaskOutcome

# (baseline passed, candidate passed) for one block of ten tasks.
BLOCK = ([(True, True)] * 4 + [(False, False)] * 2
         + [(False, True)] * 3 + [(True, False)])


def report(name, pairs, side):
    return RunReport(
        suite_name="support", suite_version="3", agent_name=name,
        outcomes=[
            TaskOutcome(
                task_id=f"t{i}", passed=pair[side],
                score=1.0 if pair[side] else 0.0, weight=1.0,
                grader="exact", reason="")
            for i, pair in enumerate(pairs)])


def main() -> None:
    pairs = BLOCK * 12  # 120 tasks, 48 of them flips
    baseline = report("baseline", pairs, 0)
    candidate = report("candidate", pairs, 1)

    # Planning first: at a 40 percent discordance rate, theta1 0.65
    # is a pass rate delta of 0.12, and the test needs far fewer
    # flipped tasks on average than a fixed-sample test.
    print(plan_sprt(discordance_rate=0.4).summary())
    print(f"theta1 for a 0.12 delta at that discordance: "
          f"{theta1_for_delta(0.12, 0.4):.3f}")
    print()
    result = sprt_paired(baseline, candidate)
    print(result.summary())


if __name__ == "__main__":
    main()
