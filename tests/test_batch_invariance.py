import unittest

from agent_eval.batch_invariance import (
    BatchInvarianceThresholds,
    BatchProbe,
    audit_batch_claim,
    batch_invariance_markdown,
    pairs_needed_for_tolerance,
    summarise_batch_invariance,
)


def probes(n=240, sizes=(1, 8), flip_down=None, flip_up=None,
           rewrite=None, hashed=True, temperature=0.0, drop=None):
    """Reference passes the first 80 percent of tasks.

    flip_down, flip_up, and rewrite map batch size to a count of
    tasks changed against the reference. drop maps batch size to a
    count of reference tasks missing at that size.
    """
    flip_down = flip_down or {}
    flip_up = flip_up or {}
    rewrite = rewrite or {}
    drop = drop or {}
    out = []
    for size in sizes:
        for i in range(n - drop.get(size, 0)):
            passed = i < int(0.8 * n)
            if size != sizes[0]:
                if passed and i < flip_down.get(size, 0):
                    passed = False
                elif not passed and (
                        i - int(0.8 * n) < flip_up.get(size, 0)):
                    passed = True
            digest = f"h{i}"
            if size != sizes[0] and i < rewrite.get(size, 0):
                digest = f"changed{i}"
            out.append(BatchProbe(
                f"t{i}", size, passed,
                output_hash=digest if hashed else None,
                temperature=temperature,
                score=1.0 if passed else 0.0))
    return out


class TestValidation(unittest.TestCase):
    def test_probe_validation(self):
        with self.assertRaises(ValueError):
            BatchProbe("", 1, True)
        with self.assertRaises(ValueError):
            BatchProbe("t", 0, True)
        with self.assertRaises(ValueError):
            BatchProbe("t", 1.5, True)
        with self.assertRaises(ValueError):
            BatchProbe("t", 1, "yes")
        with self.assertRaises(ValueError):
            BatchProbe("t", 1, True, output_hash="")
        with self.assertRaises(ValueError):
            BatchProbe("t", 1, True, temperature=-0.1)
        with self.assertRaises(ValueError):
            BatchProbe("t", 1, True, score=1.5)

    def test_threshold_validation(self):
        with self.assertRaises(ValueError):
            BatchInvarianceThresholds(max_flip_rate=0.0)
        with self.assertRaises(ValueError):
            BatchInvarianceThresholds(max_output_divergence=1.5)
        with self.assertRaises(ValueError):
            BatchInvarianceThresholds(min_pairs=0)
        with self.assertRaises(ValueError):
            BatchInvarianceThresholds(min_coverage=0.0)
        with self.assertRaises(ValueError):
            BatchInvarianceThresholds(confidence=1.0)

    def test_pairs_needed_for_tolerance(self):
        self.assertEqual(pairs_needed_for_tolerance(0.02), 189)
        self.assertEqual(pairs_needed_for_tolerance(0.05), 73)
        self.assertEqual(pairs_needed_for_tolerance(0.01), 381)
        with self.assertRaises(ValueError):
            pairs_needed_for_tolerance(0.0)
        with self.assertRaises(ValueError):
            pairs_needed_for_tolerance(1.0)

    def test_duplicate_probe_rejected(self):
        with self.assertRaises(ValueError):
            summarise_batch_invariance(
                "x", [BatchProbe("t", 1, True), BatchProbe("t", 1, False),
                      BatchProbe("t", 8, True)])

    def test_empty_and_bad_name_rejected(self):
        with self.assertRaises(ValueError):
            summarise_batch_invariance("x", [])
        with self.assertRaises(ValueError):
            summarise_batch_invariance("", probes())
        with self.assertRaises(ValueError):
            audit_batch_claim("x", probes(), 0)


class TestStatuses(unittest.TestCase):
    def test_identical_batch_reads_invariant(self):
        summary = summarise_batch_invariance("cand", probes())
        entry = summary.size(8)
        self.assertEqual(entry.status, "invariant")
        self.assertEqual(entry.basis, "output and outcome")
        self.assertEqual(entry.flips, 0)
        self.assertEqual(entry.diverged, 0)
        self.assertEqual(summary.invariant_up_to, 8)
        self.assertTrue(summary.greedy)

    def test_one_directional_flips_read_variant(self):
        summary = summarise_batch_invariance(
            "cand", probes(sizes=(1, 32), flip_down={32: 30}))
        entry = summary.size(32)
        self.assertEqual(entry.status, "variant")
        self.assertEqual(entry.pass_to_fail, 30)
        self.assertEqual(entry.fail_to_pass, 0)
        self.assertLess(entry.mcnemar_p, 0.001)
        self.assertIsNone(summary.invariant_up_to)

    def test_flat_pass_rate_with_rewritten_outputs_reads_variant(self):
        summary = summarise_batch_invariance(
            "cand", probes(sizes=(1, 32), rewrite={32: 48}))
        entry = summary.size(32)
        self.assertEqual(entry.flips, 0)
        self.assertEqual(entry.reference_pass_rate, entry.pass_rate)
        self.assertEqual(entry.diverged, 48)
        self.assertEqual(entry.status, "variant")

    def test_symmetric_flips_have_mcnemar_p_one(self):
        summary = summarise_batch_invariance(
            "cand", probes(sizes=(1, 32), flip_down={32: 6},
                           flip_up={32: 6}))
        entry = summary.size(32)
        self.assertEqual(entry.flips, 12)
        self.assertEqual(entry.mcnemar_p, 1.0)
        self.assertEqual(entry.reference_pass_rate, entry.pass_rate)

    def test_thin_zero_flip_pairing_reads_unknown(self):
        summary = summarise_batch_invariance("cand", probes(n=30))
        entry = summary.size(8)
        self.assertEqual(entry.flips, 0)
        self.assertEqual(entry.status, "unknown")
        self.assertGreater(entry.flip_ci_hi, 0.10)

    def test_sampled_decoding_reads_unknown_not_variant(self):
        summary = summarise_batch_invariance(
            "cand", probes(sizes=(1, 32), flip_down={32: 40},
                           temperature=0.7))
        entry = summary.size(32)
        self.assertFalse(summary.greedy)
        self.assertEqual(entry.status, "unknown")
        self.assertTrue(any("sampling" in r for r in entry.reasons))

    def test_low_coverage_blocks_invariance(self):
        thresholds = BatchInvarianceThresholds(max_flip_rate=0.05,
                                               max_output_divergence=0.10)
        summary = summarise_batch_invariance(
            "cand", probes(drop={8: 140}), thresholds)
        entry = summary.size(8)
        self.assertEqual(entry.pairs, 100)
        self.assertEqual(entry.status, "unknown")
        self.assertTrue(any("covers" in r for r in entry.reasons))

    def test_partial_hashes_block_invariance(self):
        mixed = []
        for probe in probes():
            if probe.batch_size == 8 and int(probe.task_id[1:]) >= 100:
                probe = BatchProbe(probe.task_id, 8, probe.passed)
            mixed.append(probe)
        entry = summarise_batch_invariance("cand", mixed).size(8)
        self.assertEqual(entry.hashed_pairs, 100)
        self.assertEqual(entry.status, "unknown")
        self.assertTrue(any("selected subset" in r
                            for r in entry.reasons))

    def test_no_hashes_invariant_is_outcome_only(self):
        entry = summarise_batch_invariance(
            "cand", probes(hashed=False)).size(8)
        self.assertEqual(entry.status, "invariant")
        self.assertEqual(entry.basis, "outcome only")
        self.assertTrue(any("outcomes only" in r for r in entry.reasons))

    def test_definitive_variant_stands_below_minimums(self):
        summary = summarise_batch_invariance(
            "cand", probes(n=40, sizes=(1, 32), flip_down={32: 20},
                           drop={32: 20}))
        self.assertEqual(summary.size(32).status, "variant")

    def test_score_delta_reported_not_gated(self):
        entry = summarise_batch_invariance(
            "cand", probes(sizes=(1, 32), flip_down={32: 30})).size(32)
        self.assertAlmostEqual(entry.mean_score_delta, -30 / 240)

    def test_non_monotonic_grid_keeps_prefix_ceiling(self):
        summary = summarise_batch_invariance(
            "cand", probes(sizes=(1, 8, 32), flip_down={8: 30}))
        self.assertEqual(summary.size(8).status, "variant")
        self.assertEqual(summary.size(32).status, "invariant")
        self.assertIsNone(summary.invariant_up_to)
        self.assertTrue(any("non-monotonic" in r
                            for r in summary.reasons))

    def test_only_reference_tested_establishes_nothing(self):
        summary = summarise_batch_invariance("cand", probes(sizes=(1,)))
        self.assertEqual(summary.sizes, ())
        self.assertIsNone(summary.invariant_up_to)

    def test_reference_above_one_is_called_out(self):
        summary = summarise_batch_invariance(
            "cand", probes(sizes=(4, 32)))
        self.assertEqual(summary.reference_batch_size, 4)
        self.assertTrue(any("already batched" in r
                            for r in summary.reasons))


class TestClaims(unittest.TestCase):
    def test_supported_claim(self):
        audit = audit_batch_claim("cand", probes(sizes=(1, 8, 32)), 32)
        self.assertEqual(audit.verdict, "supported")
        self.assertEqual(audit.invariant_up_to, 32)

    def test_overstated_claim(self):
        audit = audit_batch_claim(
            "cand", probes(sizes=(1, 8, 32), flip_down={32: 30}), 32)
        self.assertEqual(audit.verdict, "overstated")
        self.assertEqual(audit.invariant_up_to, 8)

    def test_claim_past_largest_tested_is_unknown(self):
        audit = audit_batch_claim("cand", probes(), 64)
        self.assertEqual(audit.verdict, "unknown")
        self.assertTrue(any("past the largest tested" in r
                            for r in audit.reasons))

    def test_claim_at_reference_is_unknown(self):
        audit = audit_batch_claim("cand", probes(), 1)
        self.assertEqual(audit.verdict, "unknown")

    def test_claim_between_invariant_sizes_supported(self):
        audit = audit_batch_claim("cand", probes(sizes=(1, 8, 32)), 16)
        self.assertEqual(audit.verdict, "supported")

    def test_claim_before_variant_size_is_unknown(self):
        audit = audit_batch_claim(
            "cand", probes(sizes=(1, 32), flip_down={32: 30}), 16)
        self.assertEqual(audit.verdict, "unknown")

    def test_thin_grid_claim_is_unknown(self):
        audit = audit_batch_claim("cand", probes(n=30), 8)
        self.assertEqual(audit.verdict, "unknown")

    def test_markdown_and_dict(self):
        audit = audit_batch_claim(
            "cand", probes(sizes=(1, 8, 32), flip_down={32: 30}), 32)
        text = batch_invariance_markdown(audit)
        self.assertIn("overstated", text)
        self.assertIn("| 32 | 240 |", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)
        payload = audit.to_dict()
        self.assertEqual(payload["verdict"], "overstated")
        self.assertEqual(payload["summary"]["sizes"][1]["flips"], 30)


if __name__ == "__main__":
    unittest.main()
