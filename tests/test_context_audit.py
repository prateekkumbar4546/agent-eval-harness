import unittest

from agent_eval.context_audit import (
    ContextAuditThresholds,
    ContextProbe,
    audit_context_claim,
    context_audit_markdown,
    probes_needed_for_floor,
    summarise_context_probes,
)


def grid(length_passes, per=25, buckets=5):
    """Probes on a length by depth grid; passes listed per bucket."""
    probes = []
    for tokens, passes in length_passes:
        for bucket in range(buckets):
            for i in range(per):
                probes.append(ContextProbe(
                    f"{tokens}-{bucket}-{i}", tokens,
                    (bucket + 0.5) / buckets, i < passes[bucket]))
    return probes


STRONG = [25, 24, 24, 24, 25]
MIDDLE_COLLAPSE = [24, 20, 11, 19, 24]


class ProbeTests(unittest.TestCase):
    def test_depth_bounds(self):
        ContextProbe("a", 8000, 0.0, True)
        ContextProbe("b", 8000, 1.0, False)
        with self.assertRaises(ValueError):
            ContextProbe("c", 8000, 1.01, True)
        with self.assertRaises(ValueError):
            ContextProbe("d", 8000, -0.1, True)

    def test_bool_and_bad_types_rejected(self):
        with self.assertRaises(ValueError):
            ContextProbe("a", True, 0.5, True)
        with self.assertRaises(ValueError):
            ContextProbe("a", 8000, True, True)
        with self.assertRaises(ValueError):
            ContextProbe("a", 8000, 0.5, 1)
        with self.assertRaises(ValueError):
            ContextProbe("", 8000, 0.5, True)
        with self.assertRaises(ValueError):
            ContextProbe("a", 0, 0.5, True)
        with self.assertRaises(ValueError):
            ContextProbe("a", 8000, float("nan"), True)

    def test_thresholds_validated(self):
        with self.assertRaises(ValueError):
            ContextAuditThresholds(min_pass_rate=0.0)
        with self.assertRaises(ValueError):
            ContextAuditThresholds(min_pass_rate=1.5)
        with self.assertRaises(ValueError):
            ContextAuditThresholds(min_probes_per_cell=0)
        with self.assertRaises(ValueError):
            ContextAuditThresholds(depth_buckets=2)
        with self.assertRaises(ValueError):
            ContextAuditThresholds(confidence=1.0)

    def test_duplicate_probe_ids_rejected(self):
        probes = [ContextProbe("a", 8000, 0.1, True),
                  ContextProbe("a", 8000, 0.9, True)]
        with self.assertRaises(ValueError):
            summarise_context_probes("m", probes)

    def test_empty_probes_rejected(self):
        with self.assertRaises(ValueError):
            summarise_context_probes("m", [])


class SummaryTests(unittest.TestCase):
    def test_strong_grid_holds_and_effective_is_longest(self):
        summary = summarise_context_probes(
            "m", grid([(8000, STRONG), (64000, STRONG)]))
        self.assertEqual([e.status for e in summary.lengths],
                         ["holds", "holds"])
        self.assertEqual(summary.effective_context_tokens, 64000)

    def test_middle_collapse_fails_despite_edges(self):
        summary = summarise_context_probes(
            "m", grid([(64000, STRONG), (128000, MIDDLE_COLLAPSE)]))
        self.assertEqual(summary.lengths[1].status, "fails")
        self.assertEqual(summary.effective_context_tokens, 64000)
        worst = summary.lengths[1].worst_cell
        self.assertEqual(worst.bucket, 2)
        self.assertAlmostEqual(worst.pass_rate, 11 / 25)

    def test_edge_heavy_allocation_cannot_hide_middle(self):
        # 300 edge probes all pass and the headline reads 89 percent,
        # but the middle bucket fails on its own evidence.
        probes = []
        for i in range(150):
            probes.append(ContextProbe(f"s{i}", 128000, 0.05, True))
            probes.append(ContextProbe(f"e{i}", 128000, 0.95, True))
        for bucket, depth in ((1, 0.3), (2, 0.5), (3, 0.7)):
            for i in range(25):
                probes.append(ContextProbe(
                    f"m{bucket}-{i}", 128000, depth, i < 11))
        summary = summarise_context_probes("m", probes)
        entry = summary.lengths[0]
        self.assertGreater(entry.pass_rate, 0.85)
        self.assertEqual(entry.status, "fails")
        self.assertIsNone(summary.effective_context_tokens)

    def test_missing_middle_bucket_is_unknown_not_a_pass(self):
        probes = [p for p in grid([(64000, STRONG)])
                  if not 0.4 <= p.depth < 0.6]
        summary = summarise_context_probes("m", probes)
        self.assertEqual(summary.lengths[0].status, "unknown")
        self.assertTrue(any("never probed" in r
                            for r in summary.lengths[0].reasons))
        self.assertIsNone(summary.effective_context_tokens)

    def test_thin_perfect_middle_cell_is_unknown(self):
        probes = [p for p in grid([(64000, STRONG)])
                  if not 0.4 <= p.depth < 0.6]
        probes += [ContextProbe(f"t{i}", 64000, 0.5, True)
                   for i in range(3)]
        summary = summarise_context_probes("m", probes)
        self.assertEqual(summary.lengths[0].status, "unknown")
        self.assertTrue(any("under the 10 minimum" in r
                            for r in summary.lengths[0].reasons))

    def test_interval_straddling_floor_is_unknown(self):
        # 23 of 25 in every bucket: point rate 0.92, lower bound
        # about 0.75, so the floor is neither cleared nor failed.
        summary = summarise_context_probes(
            "m", grid([(64000, [23, 23, 23, 23, 23])]))
        self.assertEqual(summary.lengths[0].status, "unknown")
        self.assertTrue(any("straddles" in r
                            for r in summary.lengths[0].reasons))

    def test_definitive_fail_beats_missing_bucket(self):
        probes = [p for p in grid([(128000, MIDDLE_COLLAPSE)])
                  if not 0.2 <= p.depth < 0.4]
        summary = summarise_context_probes("m", probes)
        self.assertEqual(summary.lengths[0].status, "fails")

    def test_non_monotonic_grid_keeps_prefix_effective(self):
        summary = summarise_context_probes(
            "m", grid([(8000, STRONG), (32000, MIDDLE_COLLAPSE),
                       (64000, STRONG)]))
        self.assertEqual(summary.effective_context_tokens, 8000)
        self.assertTrue(any("non-monotonic" in r
                            for r in summary.reasons))

    def test_depth_one_lands_in_last_bucket(self):
        probes = grid([(8000, STRONG)])
        probes.append(ContextProbe("end", 8000, 1.0, True))
        summary = summarise_context_probes("m", probes)
        self.assertEqual(summary.lengths[0].cells[-1].probes, 26)

    def test_middle_penalty_averages_judged_lengths(self):
        summary = summarise_context_probes(
            "m", grid([(64000, STRONG), (128000, MIDDLE_COLLAPSE)]))
        self.assertEqual(summary.middle_penalty_lengths, 2)
        # 64k: edges 50/50, interior 72/75. 128k: edges 48/50,
        # interior 50/75.
        expected = ((1.0 - 72 / 75) + (48 / 50 - 50 / 75)) / 2
        self.assertAlmostEqual(summary.middle_penalty, expected)

    def test_middle_penalty_none_when_a_bucket_is_thin(self):
        probes = [p for p in grid([(64000, STRONG)])
                  if not 0.4 <= p.depth < 0.6]
        summary = summarise_context_probes("m", probes)
        self.assertIsNone(summary.middle_penalty)
        self.assertEqual(summary.middle_penalty_lengths, 0)

    def test_custom_floor_and_buckets(self):
        thresholds = ContextAuditThresholds(
            min_pass_rate=0.5, depth_buckets=3, min_probes_per_cell=5)
        probes = grid([(8000, [18, 17, 18])], per=20, buckets=3)
        summary = summarise_context_probes("m", probes, thresholds)
        self.assertEqual(summary.lengths[0].status, "holds")
        self.assertEqual(len(summary.lengths[0].cells), 3)

    def test_to_dict_round_trips_numbers(self):
        summary = summarise_context_probes("m", grid([(8000, STRONG)]))
        data = summary.to_dict()
        self.assertEqual(data["effective_context_tokens"], 8000)
        self.assertEqual(data["lengths"][0]["cells"][2]["passes"], 24)


class ClaimTests(unittest.TestCase):
    def test_supported_at_tested_length(self):
        audit = audit_context_claim(
            "m", grid([(8000, STRONG), (64000, STRONG)]), 64000)
        self.assertEqual(audit.verdict, "supported")
        self.assertEqual(audit.effective_context_tokens, 64000)

    def test_overstated_when_middle_collapses_at_claim(self):
        audit = audit_context_claim(
            "m", grid([(64000, STRONG), (128000, MIDDLE_COLLAPSE)]),
            128000)
        self.assertEqual(audit.verdict, "overstated")
        self.assertEqual(audit.effective_context_tokens, 64000)

    def test_claim_past_longest_tested_is_unknown(self):
        audit = audit_context_claim(
            "m", grid([(8000, STRONG), (64000, STRONG)]), 128000)
        self.assertEqual(audit.verdict, "unknown")
        self.assertTrue(any("runs past the longest tested" in r
                            for r in audit.reasons))

    def test_failure_below_claim_is_overstated(self):
        audit = audit_context_claim(
            "m", grid([(32000, MIDDLE_COLLAPSE), (64000, STRONG)]),
            64000)
        self.assertEqual(audit.verdict, "overstated")

    def test_unjudged_length_below_claim_is_unknown(self):
        probes = grid([(64000, STRONG)])
        probes += [p for p in grid([(32000, STRONG)])
                   if not 0.4 <= p.depth < 0.6]
        audit = audit_context_claim("m", probes, 64000)
        self.assertEqual(audit.verdict, "unknown")

    def test_untested_claim_with_failing_next_length_is_unknown(self):
        audit = audit_context_claim(
            "m", grid([(64000, STRONG), (128000, MIDDLE_COLLAPSE)]),
            96000)
        self.assertEqual(audit.verdict, "unknown")

    def test_claim_between_holding_lengths_is_supported(self):
        audit = audit_context_claim(
            "m", grid([(64000, STRONG), (128000, STRONG)]), 96000)
        self.assertEqual(audit.verdict, "supported")

    def test_claim_validated(self):
        with self.assertRaises(ValueError):
            audit_context_claim("m", grid([(8000, STRONG)]), 0)
        with self.assertRaises(ValueError):
            audit_context_claim("m", grid([(8000, STRONG)]), True)

    def test_markdown_names_verdict_and_worst_bucket(self):
        audit = audit_context_claim(
            "candidate",
            grid([(64000, STRONG), (128000, MIDDLE_COLLAPSE)]), 128000)
        text = context_audit_markdown(audit)
        self.assertIn("**overstated**", text)
        self.assertIn("64000 tokens", text)
        self.assertIn("0.40 to 0.60: 11/25", text)
        self.assertIn("Middle penalty", text)


class PlanningTests(unittest.TestCase):
    def test_perfect_cell_size_for_default_floor(self):
        self.assertEqual(probes_needed_for_floor(), 16)
        self.assertEqual(probes_needed_for_floor(0.9), 35)

    def test_floor_of_one_is_unreachable(self):
        with self.assertRaises(ValueError):
            probes_needed_for_floor(1.0)

    def test_sixteen_perfect_probes_hold_fifteen_do_not(self):
        for per, status in ((16, "holds"), (15, "unknown")):
            probes = grid([(8000, [per] * 5)], per=per)
            summary = summarise_context_probes("m", probes)
            self.assertEqual(summary.lengths[0].status, status)


if __name__ == "__main__":
    unittest.main()
