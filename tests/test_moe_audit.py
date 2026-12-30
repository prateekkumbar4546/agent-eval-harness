import unittest

from agent_eval.moe_audit import (
    MoeRoutingThresholds,
    RoutingWindow,
    audit_moe_routing,
    effective_experts,
    load_balance_loss,
    moe_routing_markdown,
    tokens_needed_for_share_tolerance,
)

EXPERTS = 8


def window(counts, layer="layer-4", slice_name="all", dropped=0,
           top_k=1, **kwargs):
    tokens = (sum(counts) + (dropped or 0)) // top_k
    return RoutingWindow(
        layer=layer, tokens=tokens, assignments=tuple(counts),
        top_k=top_k, dropped=dropped, slice=slice_name, **kwargs)


def uniform(per_expert=1000, **kwargs):
    return window([per_expert] * EXPERTS, **kwargs)


class HelperTests(unittest.TestCase):
    def test_effective_experts_uniform_is_roster(self):
        self.assertAlmostEqual(effective_experts([100] * 8), 8.0)

    def test_effective_experts_collapsed_is_one(self):
        self.assertAlmostEqual(
            effective_experts([800, 0, 0, 0, 0, 0, 0, 0]), 1.0)

    def test_effective_experts_rejects_empty(self):
        with self.assertRaises(ValueError):
            effective_experts([0, 0])

    def test_load_balance_loss_uniform_is_one(self):
        shares = [1 / 8] * 8
        self.assertAlmostEqual(load_balance_loss(shares, shares), 1.0)

    def test_load_balance_loss_collapsed_is_roster(self):
        fractions = [1.0] + [0.0] * 7
        self.assertAlmostEqual(
            load_balance_loss(fractions, fractions), 8.0)

    def test_load_balance_loss_rejects_unnormalised(self):
        with self.assertRaises(ValueError):
            load_balance_loss([0.5, 0.4], [0.5, 0.5])

    def test_tokens_needed_grows_with_experts(self):
        self.assertGreater(tokens_needed_for_share_tolerance(64),
                           tokens_needed_for_share_tolerance(8))

    def test_tokens_needed_shrinks_with_looser_tolerance(self):
        self.assertGreater(
            tokens_needed_for_share_tolerance(8, tolerance=0.1),
            tokens_needed_for_share_tolerance(8, tolerance=0.5))


class ValidationTests(unittest.TestCase):
    def test_window_rejects_negative_assignment(self):
        with self.assertRaises(ValueError):
            RoutingWindow("l", 10, (11, -1))

    def test_window_rejects_top_k_past_roster(self):
        with self.assertRaises(ValueError):
            RoutingWindow("l", 10, (5, 5), top_k=3)

    def test_window_rejects_gate_mass_wrong_length(self):
        with self.assertRaises(ValueError):
            RoutingWindow("l", 10, (5, 5), gate_mass=(1.0,))

    def test_thresholds_reject_expected_shares_not_summing(self):
        with self.assertRaises(ValueError):
            MoeRoutingThresholds(expected_shares=(0.5, 0.4))

    def test_empty_windows_rejected(self):
        with self.assertRaises(ValueError):
            audit_moe_routing("run", [])

    def test_mixed_roster_in_one_layer_rejected(self):
        with self.assertRaises(ValueError):
            audit_moe_routing("run", [uniform(),
                                      window([500] * 4)])

    def test_duplicate_window_id_rejected(self):
        row = uniform(window_id="w1")
        with self.assertRaises(ValueError):
            audit_moe_routing("run", [row, row])

    def test_expected_shares_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            audit_moe_routing(
                "run", [uniform()],
                MoeRoutingThresholds(expected_shares=(0.5, 0.5)))


class VerdictTests(unittest.TestCase):
    def test_uniform_routing_is_balanced(self):
        summary = audit_moe_routing("run", [uniform()])
        self.assertEqual(summary.verdict, "balanced")
        self.assertEqual(summary.flagged, ())
        self.assertEqual(summary.dropped_rate, 0.0)

    def test_collapsed_router_is_imbalanced(self):
        counts = [6400, 400, 400, 200, 200, 200, 100, 100]
        summary = audit_moe_routing("run", [window(counts)])
        self.assertEqual(summary.verdict, "imbalanced")
        self.assertTrue(summary.flagged)

    def test_dead_expert_is_imbalanced(self):
        counts = [1143] * 7 + [0]
        counts[0] -= 1
        summary = audit_moe_routing("run", [window(counts)])
        self.assertEqual(summary.verdict, "imbalanced")
        self.assertIn("no selections", " ".join(summary.reasons))

    def test_dead_expert_within_allowance_can_pass(self):
        counts = [1143] * 7 + [0]
        counts[0] -= 1
        summary = audit_moe_routing(
            "run", [window(counts)],
            MoeRoutingThresholds(max_dead_experts=1,
                                 min_share_ratio=0.01,
                                 min_effective_fraction=0.8))
        self.assertEqual(summary.verdict, "balanced")

    def test_thin_evidence_is_unknown_not_balanced(self):
        summary = audit_moe_routing("run", [uniform(per_expert=50)])
        self.assertEqual(summary.verdict, "unknown")

    def test_slice_collapse_hidden_by_balanced_aggregate(self):
        # Each slice sends everything to a different expert; the
        # aggregate is perfectly uniform and must not certify it.
        rows = []
        for expert in range(EXPERTS):
            counts = [0] * EXPERTS
            counts[expert] = 2000
            rows.append(window(counts, slice_name=f"domain-{expert}"))
        summary = audit_moe_routing("run", rows)
        self.assertEqual(summary.verdict, "imbalanced")
        self.assertAlmostEqual(
            summary.layers[0].effective_experts, 8.0)

    def test_one_collapsed_layer_among_healthy_layers(self):
        rows = [uniform(layer="layer-1"),
                window([8000] + [0] * 7, layer="layer-2"),
                uniform(layer="layer-3")]
        summary = audit_moe_routing("run", rows)
        self.assertEqual(summary.verdict, "imbalanced")

    def test_dropped_selections_over_bound_fail(self):
        counts = [1000] * EXPERTS
        summary = audit_moe_routing(
            "run", [window(counts, dropped=200)])
        self.assertEqual(summary.verdict, "imbalanced")
        self.assertIn("dropped", " ".join(summary.reasons))

    def test_capacity_overflow_fails(self):
        counts = [2000] + [857] * 7
        counts[1] += 1
        summary = audit_moe_routing(
            "run", [window(counts, capacity_per_expert=1500)])
        self.assertEqual(summary.verdict, "imbalanced")
        self.assertIn("capacity", " ".join(summary.reasons))

    def test_capacity_without_dropped_telemetry_is_unknown(self):
        row = RoutingWindow("layer-4", 8000, tuple([1000] * 8),
                            dropped=None, capacity_per_expert=1500)
        summary = audit_moe_routing("run", [row])
        self.assertEqual(summary.verdict, "unknown")

    def test_accounting_that_does_not_close_is_unknown(self):
        row = RoutingWindow("layer-4", 9000, tuple([1000] * 8),
                            dropped=0)
        summary = audit_moe_routing("run", [row])
        self.assertEqual(summary.verdict, "unknown")
        self.assertIn("do not equal", " ".join(summary.reasons))

    def test_gate_mass_concentration_fails_on_loss(self):
        # Dispatch and router probability mass pile onto the same
        # expert, so the balancing objective itself is breached.
        counts = [2400] + [800] * 7
        gate = tuple(float(c) for c in counts)
        summary = audit_moe_routing(
            "run", [window(counts, gate_mass=gate)])
        self.assertEqual(summary.verdict, "imbalanced")
        self.assertIn("load balancing loss",
                      " ".join(summary.reasons))

    def test_estimated_loss_is_reported_not_gated(self):
        summary = audit_moe_routing("run", [uniform()])
        self.assertTrue(summary.layers[0].load_balance_estimated)
        self.assertAlmostEqual(
            summary.layers[0].load_balance_loss, 1.0)

    def test_top_k_accounting(self):
        counts = [2000] * EXPERTS
        summary = audit_moe_routing(
            "run", [window(counts, top_k=2)])
        self.assertEqual(summary.verdict, "balanced")
        self.assertEqual(summary.total_tokens, 8000)
        self.assertEqual(summary.total_selections, 16000)

    def test_expected_shares_replace_uniform(self):
        counts = [4000, 2000, 1000, 500, 200, 100, 100, 100]
        shares = tuple(c / 8000 for c in counts)
        summary = audit_moe_routing(
            "run", [window(counts)],
            MoeRoutingThresholds(expected_shares=shares,
                                 min_effective_fraction=0.3))
        self.assertEqual(summary.verdict, "balanced")

    def test_small_wobble_at_huge_n_is_not_flagged(self):
        # Ratio 1.05 at a million tokens is statistically certain
        # and practically nothing; effect size gates the verdict.
        counts = [131250] + [124107] * 7
        counts[1] += 1000000 - sum(counts)
        summary = audit_moe_routing("run", [window(counts)])
        self.assertEqual(summary.verdict, "balanced")

    def test_mild_skew_on_thin_slice_is_not_convicted(self):
        rows = [uniform(slice_name="chat"),
                window([240, 80, 80, 80, 80, 80, 80, 80],
                       slice_name="code")]
        summary = audit_moe_routing("run", rows)
        self.assertNotEqual(summary.verdict, "imbalanced")

    def test_breach_convicts_even_with_thin_layer_present(self):
        rows = [window([8000] + [0] * 7, layer="layer-1"),
                uniform(per_expert=50, layer="layer-2")]
        summary = audit_moe_routing("run", rows)
        self.assertEqual(summary.verdict, "imbalanced")

    def test_share_rows_carry_intervals(self):
        summary = audit_moe_routing("run", [uniform()])
        row = summary.expert_shares[0]
        self.assertLess(row.ci_lo, row.share)
        self.assertGreater(row.ci_hi, row.share)
        self.assertAlmostEqual(row.ratio, 1.0)

    def test_to_dict_round_trips_verdict(self):
        data = audit_moe_routing("run", [uniform()]).to_dict()
        self.assertEqual(data["verdict"], "balanced")
        self.assertEqual(len(data["expert_shares"]), EXPERTS)

    def test_markdown_names_verdict_and_slices(self):
        text = moe_routing_markdown(
            audit_moe_routing("run", [uniform()]))
        self.assertIn("balanced", text)
        self.assertIn("layer-4", text)


if __name__ == "__main__":
    unittest.main()
