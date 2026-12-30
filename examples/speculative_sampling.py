"""Speculative sampling audit on constructed distributions.

Three draft and target distribution pairs (peaked, flat, and
tail-heavy over eight tokens) run through a reference rejection
sampler and eight named fault variants, 20,000 seeded steps per
scenario. The correct rule should read equivalent with the
emitted distribution a fraction of a percent from the target.
Each fault should read distorted, including the two bonus-token
faults whose emitted distribution stays exact, because the
distribution is only half of the speculative contract.

The distributions are constructed and the sampler is a reference
implementation over them. Nothing here ran a model, and no
serving stack was measured.

    PYTHONPATH=src python3 examples/speculative_sampling.py
"""

from agent_eval import (
    SAMPLING_FAULTS,
    SamplingScenario,
    audit_sampling_equivalence,
    simulate_speculative_sampling,
    trials_needed_for_tv_tolerance,
)

SCENARIOS = [
    SamplingScenario(
        "peaked",
        (0.40, 0.25, 0.15, 0.08, 0.05, 0.03, 0.02, 0.02),
        (0.30, 0.30, 0.18, 0.10, 0.06, 0.03, 0.02, 0.01)),
    SamplingScenario(
        "flat",
        (0.18, 0.16, 0.15, 0.14, 0.13, 0.10, 0.08, 0.06),
        (0.10, 0.12, 0.14, 0.16, 0.18, 0.14, 0.09, 0.07)),
    SamplingScenario(
        "tail-heavy",
        (0.30, 0.20, 0.12, 0.10, 0.08, 0.08, 0.07, 0.05),
        (0.45, 0.25, 0.12, 0.07, 0.04, 0.03, 0.02, 0.02)),
]

TRIALS = 20000
SEED = 20261230

for scenario in SCENARIOS:
    print(f"{scenario.name}: about "
          f"{trials_needed_for_tv_tolerance(scenario.target)} emitted "
          f"tokens put expected sampling noise under half of a 0.02 "
          f"total variation tolerance")

print()
print(f"{'implementation':<24} {'verdict':<12} {'worst TV':<10} "
      f"acceptance by scenario (theoretical in the audit reasons)")
for fault in SAMPLING_FAULTS:
    observations = [
        simulate_speculative_sampling(
            scenario, TRIALS, seed=SEED + index, fault=fault)
        for index, scenario in enumerate(SCENARIOS)]
    summary = audit_sampling_equivalence(fault, observations)
    acceptance = ", ".join(
        f"{row.acceptance_rate:.3f}" for row in summary.by_scenario)
    print(f"{fault:<24} {summary.verdict:<12} "
          f"{summary.worst_tv_distance:<10.4f} {acceptance}")

print()
print("The correct rule at smaller samples, same scenarios:")
for trials in (500, 2000, 5000, 20000):
    observations = [
        simulate_speculative_sampling(
            scenario, trials, seed=7 + index)
        for index, scenario in enumerate(SCENARIOS)]
    summary = audit_sampling_equivalence("correct", observations)
    print(f"  {trials:>6} tokens per scenario: {summary.verdict}, "
          f"worst TV {summary.worst_tv_distance:.4f}")
