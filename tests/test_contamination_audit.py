import unittest

from agent_eval.contamination_audit import (
    ContaminationThresholds,
    PerturbedProbe,
    audit_contamination,
    contamination_markdown,
    pairs_needed_for_gap_tolerance,
)


def rows(both_pass=0, original_only=0, perturbed_only=0, both_fail=0,
         types=("paraphrase", "entity_swap")):
    out = []
    i = 0
    for count, original, perturbed in (
            (both_pass, True, True), (original_only, True, False),
            (perturbed_only, False, True), (both_fail, False, False)):
        for _ in range(count):
            out.append(PerturbedProbe(f"i{i}", original, perturbed,
                                      types[i % len(types)]))
            i += 1
    return out


class SignalTests(unittest.TestCase):
    def test_one_directional_losses_raise_signal(self):
        summary = audit_contamination(
            "m", rows(both_pass=120, original_only=60,
                      perturbed_only=5, both_fail=15))
        self.assertEqual(summary.verdict, "memorization_signal")
        self.assertAlmostEqual(summary.gap, 0.275)
        self.assertGreater(summary.gap_interval[0], 0.05)
        self.assertLess(summary.discordant_p, 0.001)

    def test_signal_does_not_need_min_pairs(self):
        summary = audit_contamination(
            "m", rows(both_pass=10, original_only=30, perturbed_only=0,
                      both_fail=0))
        self.assertEqual(summary.verdict, "memorization_signal")

    def test_small_gap_below_tolerance_is_not_signal(self):
        summary = audit_contamination(
            "m", rows(both_pass=160, original_only=14,
                      perturbed_only=6, both_fail=20))
        self.assertNotEqual(summary.verdict, "memorization_signal")
        self.assertLess(summary.gap_interval[0], 0.05)


class CleanTests(unittest.TestCase):
    def test_symmetric_discordance_is_clean(self):
        summary = audit_contamination(
            "m", rows(both_pass=150, original_only=10,
                      perturbed_only=10, both_fail=30))
        self.assertEqual(summary.verdict, "no_signal_detected")
        self.assertAlmostEqual(summary.gap, 0.0)
        self.assertLessEqual(summary.gap_interval[1], 0.05)

    def test_thirty_concordant_items_prove_nothing(self):
        summary = audit_contamination("m", rows(both_pass=30))
        self.assertEqual(summary.verdict, "unknown")
        self.assertGreater(summary.gap_interval[1], 0.05)

    def test_one_perturbation_type_cannot_clear(self):
        summary = audit_contamination(
            "m", rows(both_pass=180, original_only=5, perturbed_only=5,
                      both_fail=10, types=("paraphrase",)))
        self.assertEqual(summary.verdict, "unknown")
        self.assertTrue(any("perturbation type" in r
                            for r in summary.reasons))

    def test_heavy_churn_with_zero_gap_is_unknown(self):
        # Equal losses both ways net to zero, but the interval is
        # wide: the items are unstable, not proven clean.
        summary = audit_contamination(
            "m", rows(both_pass=80, original_only=50,
                      perturbed_only=50, both_fail=20))
        self.assertEqual(summary.verdict, "unknown")
        self.assertAlmostEqual(summary.gap, 0.0)

    def test_perturbed_easier_is_not_a_signal(self):
        summary = audit_contamination(
            "m", rows(both_pass=100, original_only=2,
                      perturbed_only=40, both_fail=58))
        self.assertEqual(summary.verdict, "no_signal_detected")
        self.assertTrue(any("perturbation set" in r
                            for r in summary.reasons))

    def test_min_pairs_gates_clean_verdict(self):
        summary = audit_contamination(
            "m", rows(both_pass=78, original_only=1, perturbed_only=1),
            ContaminationThresholds(min_pairs=100))
        self.assertEqual(summary.verdict, "unknown")


class BreakdownTests(unittest.TestCase):
    def test_per_type_gaps_reported(self):
        probes = (
            [PerturbedProbe(f"p{i}", True, i >= 30, "paraphrase")
             for i in range(100)]
            + [PerturbedProbe(f"e{i}", True, True, "entity_swap")
               for i in range(100)])
        summary = audit_contamination("m", probes)
        by_type = {row.perturbation: row
                   for row in summary.by_perturbation}
        self.assertAlmostEqual(by_type["paraphrase"].gap, 0.30)
        self.assertAlmostEqual(by_type["entity_swap"].gap, 0.0)
        self.assertTrue(any("paraphrase" in r for r in summary.reasons))

    def test_counts_add_up(self):
        summary = audit_contamination(
            "m", rows(both_pass=7, original_only=3, perturbed_only=2,
                      both_fail=8))
        self.assertEqual(summary.pairs, 20)
        self.assertEqual(
            summary.both_pass + summary.original_only
            + summary.perturbed_only + summary.both_fail, 20)
        self.assertAlmostEqual(summary.original_pass_rate, 0.5)
        self.assertAlmostEqual(summary.perturbed_pass_rate, 0.45)

    def test_to_dict_and_markdown(self):
        summary = audit_contamination(
            "m", rows(both_pass=150, original_only=10,
                      perturbed_only=10, both_fail=30))
        data = summary.to_dict()
        self.assertEqual(data["verdict"], "no_signal_detected")
        self.assertEqual(len(data["by_perturbation"]), 2)
        text = contamination_markdown(summary)
        self.assertIn("no_signal_detected", text)
        self.assertIn("paraphrase", text)


class ValidationTests(unittest.TestCase):
    def test_duplicate_item_rejected(self):
        probes = [PerturbedProbe("a", True, True, "paraphrase"),
                  PerturbedProbe("a", True, False, "entity_swap")]
        with self.assertRaises(ValueError):
            audit_contamination("m", probes)

    def test_empty_probes_rejected(self):
        with self.assertRaises(ValueError):
            audit_contamination("m", [])

    def test_probe_fields_validated(self):
        with self.assertRaises(ValueError):
            PerturbedProbe("", True, True, "paraphrase")
        with self.assertRaises(ValueError):
            PerturbedProbe("a", 1, True, "paraphrase")
        with self.assertRaises(ValueError):
            PerturbedProbe("a", True, True, "")

    def test_thresholds_validated(self):
        with self.assertRaises(ValueError):
            ContaminationThresholds(max_gap=0)
        with self.assertRaises(ValueError):
            ContaminationThresholds(max_gap=1.5)
        with self.assertRaises(ValueError):
            ContaminationThresholds(min_pairs=0)
        with self.assertRaises(ValueError):
            ContaminationThresholds(confidence=1.0)

    def test_pairs_needed_floor(self):
        self.assertEqual(pairs_needed_for_gap_tolerance(0.05), 73)
        self.assertGreater(pairs_needed_for_gap_tolerance(0.02),
                           pairs_needed_for_gap_tolerance(0.05))
        with self.assertRaises(ValueError):
            pairs_needed_for_gap_tolerance(0)


if __name__ == "__main__":
    unittest.main()
