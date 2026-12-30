import unittest

from agent_eval.speculative_sampling import (
    SAMPLING_FAULTS,
    SamplingObservation,
    SamplingScenario,
    SamplingThresholds,
    audit_sampling_equivalence,
    residual_distribution,
    sampling_equivalence_markdown,
    simulate_speculative_sampling,
    tempered_distribution,
    theoretical_acceptance_rate,
    top_p_distribution,
    total_variation_distance,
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


def run(fault, trials=TRIALS, seed=SEED):
    observations = [
        simulate_speculative_sampling(
            scenario, trials, seed=seed + index, fault=fault)
        for index, scenario in enumerate(SCENARIOS)]
    return audit_sampling_equivalence(fault, observations)


class HelperTests(unittest.TestCase):
    def test_total_variation_distance(self):
        self.assertAlmostEqual(
            total_variation_distance((0.5, 0.5), (0.25, 0.75)), 0.25)
        self.assertEqual(
            total_variation_distance((0.5, 0.5), (0.5, 0.5)), 0.0)

    def test_theoretical_acceptance_is_one_minus_tv(self):
        for scenario in SCENARIOS:
            self.assertAlmostEqual(
                theoretical_acceptance_rate(
                    scenario.target, scenario.draft),
                1.0 - total_variation_distance(
                    scenario.target, scenario.draft))

    def test_residual_is_the_underproposed_mass(self):
        residual = residual_distribution((0.5, 0.5), (0.75, 0.25))
        self.assertEqual(residual, (0.0, 1.0))

    def test_residual_of_identical_distributions_is_target(self):
        self.assertEqual(
            residual_distribution((0.3, 0.7), (0.3, 0.7)), (0.3, 0.7))

    def test_tempered_distribution_sharpens_below_one(self):
        sharpened = tempered_distribution((0.6, 0.4), 0.5)
        self.assertGreater(sharpened[0], 0.6)
        flattened = tempered_distribution((0.6, 0.4), 2.0)
        self.assertLess(flattened[0], 0.6)
        self.assertAlmostEqual(sum(sharpened), 1.0)

    def test_top_p_distribution_truncates_and_renormalises(self):
        truncated = top_p_distribution((0.5, 0.3, 0.2), 0.8)
        self.assertAlmostEqual(truncated[0], 0.625)
        self.assertAlmostEqual(truncated[1], 0.375)
        self.assertEqual(truncated[2], 0.0)

    def test_trials_needed_grows_as_tolerance_tightens(self):
        target = SCENARIOS[0].target
        self.assertGreater(
            trials_needed_for_tv_tolerance(target, 0.01),
            trials_needed_for_tv_tolerance(target, 0.02))
        self.assertGreater(
            trials_needed_for_tv_tolerance(target, 0.02), 1000)


class SimulationTests(unittest.TestCase):
    def test_simulation_is_deterministic_for_a_seed(self):
        first = simulate_speculative_sampling(SCENARIOS[0], 5000, seed=9)
        second = simulate_speculative_sampling(SCENARIOS[0], 5000, seed=9)
        self.assertEqual(first, second)

    def test_correct_rule_emits_the_target_distribution(self):
        summary = run("correct")
        self.assertEqual(summary.verdict, "equivalent")
        self.assertLess(summary.worst_tv_distance, 0.02)
        for row in summary.by_scenario:
            self.assertAlmostEqual(
                row.acceptance_rate, row.theoretical_acceptance,
                delta=0.02)
            self.assertEqual(row.bonus_per_all_accepted, 1.0)

    def test_every_fault_family_is_caught(self):
        for fault in SAMPLING_FAULTS:
            if fault == "correct":
                continue
            with self.subTest(fault=fault):
                self.assertEqual(run(fault).verdict, "distorted")

    def test_bonus_faults_keep_the_distribution_exact(self):
        # The point of the bonus check: distance alone clears both.
        for fault in ("missing_bonus", "duplicate_bonus"):
            summary = run(fault)
            self.assertLess(summary.worst_tv_distance, 0.02)
            self.assertEqual(summary.verdict, "distorted")

    def test_attribution_names_the_fault(self):
        expected = {
            "accept_always": "accept_always",
            "wrong_residual_draft": "wrong_residual_draft",
            "wrong_residual_target": "wrong_residual_target",
            "temperature_mismatch": "temperature_mismatch",
            "top_p_mismatch": "top_p_mismatch",
        }
        for fault, fragment in expected.items():
            with self.subTest(fault=fault):
                summary = run(fault)
                named = [row.suspected_fault
                         for row in summary.by_scenario]
                self.assertTrue(
                    all(name and fragment in name for name in named),
                    named)

    def test_small_samples_read_unknown_not_equivalent(self):
        summary = run("correct", trials=2000, seed=7)
        self.assertEqual(summary.verdict, "unknown")

    def test_unknown_fault_is_refused(self):
        with self.assertRaises(ValueError):
            simulate_speculative_sampling(
                SCENARIOS[0], 100, seed=1, fault="mostly_correct")


class AuditTests(unittest.TestCase):
    def test_unreported_bonus_reads_unknown(self):
        observations = []
        for index, scenario in enumerate(SCENARIOS):
            row = simulate_speculative_sampling(
                scenario, TRIALS, seed=SEED + index)
            observations.append(SamplingObservation(
                scenario, row.emitted_counts, row.draft_proposed,
                row.draft_accepted, row.all_accepted_steps, None))
        summary = audit_sampling_equivalence("no-telemetry", observations)
        self.assertEqual(summary.verdict, "unknown")

    def test_single_scenario_cannot_clear_the_rule(self):
        observation = simulate_speculative_sampling(
            SCENARIOS[0], TRIALS, seed=SEED)
        summary = audit_sampling_equivalence("one", [observation])
        self.assertEqual(summary.verdict, "unknown")

    def test_impossible_token_convicts(self):
        scenario = SamplingScenario(
            "support", (0.6, 0.4, 0.0), (0.5, 0.4, 0.1))
        observation = SamplingObservation(
            scenario, (12000, 7900, 100), 20000, 18000, 18000, 18000)
        summary = audit_sampling_equivalence(
            "support", [observation],
            SamplingThresholds(min_scenarios=1))
        self.assertEqual(summary.verdict, "distorted")
        self.assertTrue(any("zero probability" in reason
                            for reason in summary.reasons))

    def test_exact_counts_are_equivalent(self):
        observations = []
        for scenario in SCENARIOS:
            counts = tuple(round(p * 100000) for p in scenario.target)
            theoretical = theoretical_acceptance_rate(
                scenario.target, scenario.draft)
            accepted = round(theoretical * 100000)
            observations.append(SamplingObservation(
                scenario, counts, 100000, accepted, accepted, accepted))
        summary = audit_sampling_equivalence("exact", observations)
        self.assertEqual(summary.verdict, "equivalent")
        self.assertLess(summary.worst_tv_distance, 0.001)

    def test_duplicate_scenario_is_refused(self):
        observation = simulate_speculative_sampling(
            SCENARIOS[0], TRIALS, seed=SEED)
        with self.assertRaises(ValueError):
            audit_sampling_equivalence(
                "dup", [observation, observation])

    def test_markdown_renders_verdict_and_rows(self):
        text = sampling_equivalence_markdown(run("accept_always"))
        self.assertIn("distorted", text)
        self.assertIn("peaked", text)
        self.assertIn("suspected fault", text)

    def test_to_dict_round_trips_the_headline(self):
        payload = run("correct").to_dict()
        self.assertEqual(payload["verdict"], "equivalent")
        self.assertEqual(len(payload["by_scenario"]), 3)


class ValidationTests(unittest.TestCase):
    def test_unnormalised_distribution_is_refused(self):
        with self.assertRaises(ValueError):
            SamplingScenario("bad", (0.5, 0.4), (0.5, 0.5))

    def test_mismatched_token_lists_are_refused(self):
        with self.assertRaises(ValueError):
            SamplingScenario("bad", (0.5, 0.5), (0.4, 0.3, 0.3))

    def test_counts_must_cover_the_scenario_tokens(self):
        with self.assertRaises(ValueError):
            SamplingObservation(SCENARIOS[0], (10, 10), 100, 90)

    def test_accepted_cannot_exceed_proposed(self):
        counts = tuple([100] * len(SCENARIOS[0].target))
        with self.assertRaises(ValueError):
            SamplingObservation(SCENARIOS[0], counts, 100, 101)

    def test_thresholds_are_checked(self):
        with self.assertRaises(ValueError):
            SamplingThresholds(max_tv=1.5)
        with self.assertRaises(ValueError):
            SamplingThresholds(min_emitted=0)


if __name__ == "__main__":
    unittest.main()
