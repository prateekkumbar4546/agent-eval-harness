import unittest

from agent_eval.speculative_audit import (
    SpeculativeProbe,
    SpeculativeThresholds,
    audit_speculative,
    best_draft_length,
    expected_tokens_per_step,
    implied_acceptance_probability,
    pairs_needed_for_divergence_tolerance,
    speculative_markdown,
)


def rows(spec, target_ms=100.0, spec_ms=55.0, proposed=40, accepted=30,
         steps=10, output=36, output_match=True):
    """spec: list of (slice, both_pass, target_only, spec_only, both_fail)."""
    out = []
    i = 0
    for slice_name, both_pass, target_only, spec_only, both_fail in spec:
        for count, target, spec_passed in (
                (both_pass, True, True), (target_only, True, False),
                (spec_only, False, True), (both_fail, False, False)):
            for _ in range(count):
                out.append(SpeculativeProbe(
                    f"i{i}", slice_name, target, spec_passed,
                    target_ms, spec_ms, proposed, accepted, steps,
                    output, output_match))
                i += 1
    return out


# 600 items: ruling out a 0.01 divergence rate takes 381 all-matching
# items, so a lossless verdict needs a sample of this size.
STEADY = [("chat", 270, 6, 6, 18), ("code", 270, 6, 6, 18)]


class SpeculativeAuditTests(unittest.TestCase):
    def test_steady_lossless_faster_setup(self):
        summary = audit_speculative("target", "draft-4", rows(STEADY))
        self.assertEqual(summary.verdict, "lossless_and_faster")
        self.assertEqual(summary.pairs, 600)
        self.assertEqual(summary.divergence_rate, 0.0)
        self.assertAlmostEqual(summary.drop, 0.0)
        self.assertAlmostEqual(summary.acceptance_rate, 0.75)
        self.assertAlmostEqual(summary.mean_draft_length, 4.0)
        self.assertAlmostEqual(summary.mean_tokens_per_step, 3.6)
        self.assertAlmostEqual(summary.median_speedup, 100.0 / 55.0)
        # Accepted per step is 3.0 at draft length 4, which implies
        # a per-token probability near 0.888, above the raw rate.
        self.assertAlmostEqual(
            summary.implied_acceptance_probability, 0.888, places=3)
        self.assertAlmostEqual(
            summary.wasted_draft_tokens_per_output_token,
            10.0 / 36.0)

    def test_diverged_outputs_with_steady_pass_rate(self):
        # Pass rates identical, speedup real, but 8 percent of
        # greedy outputs differ from target-only. The lossless
        # claim is broken and the pass rate cannot see it.
        probes = rows(STEADY)
        probes = [
            SpeculativeProbe(
                p.item_id, p.slice, p.target_passed,
                p.speculative_passed, p.target_latency_ms,
                p.speculative_latency_ms, p.draft_tokens_proposed,
                p.draft_tokens_accepted, p.verification_steps,
                p.output_tokens, i >= 48)
            for i, p in enumerate(probes)]
        summary = audit_speculative("target", "draft-4", probes)
        self.assertEqual(summary.verdict, "diverged")
        self.assertAlmostEqual(summary.divergence_rate, 0.08)
        self.assertAlmostEqual(summary.drop, 0.0)
        self.assertTrue(any("lossless claim" in r
                            for r in summary.reasons))

    def test_quality_collapse_is_diverged(self):
        summary = audit_speculative(
            "target", "draft-4",
            rows([("chat", 60, 35, 2, 3), ("code", 60, 35, 2, 3)]))
        self.assertEqual(summary.verdict, "diverged")
        self.assertGreater(summary.drop_interval[0], 0.02)

    def test_slice_collapse_hidden_by_headline(self):
        summary = audit_speculative(
            "target", "draft-4",
            rows([("code", 65, 30, 0, 5),
                  ("chat", 200, 0, 0, 0),
                  ("math", 95, 0, 5, 0)]))
        self.assertEqual(summary.verdict, "diverged")
        self.assertTrue(any("code" in r for r in summary.reasons))

    def test_no_speedup_is_no_benefit_despite_acceptance(self):
        summary = audit_speculative(
            "target", "draft-4", rows(STEADY, spec_ms=100.0))
        self.assertEqual(summary.verdict, "no_benefit")
        self.assertAlmostEqual(summary.acceptance_rate, 0.75)

    def test_slower_slice_hidden_by_mix_is_mixed(self):
        chat = rows([("chat", 400, 0, 0, 0)], spec_ms=50.0)
        code = [
            SpeculativeProbe(
                f"c{i}", "code", True, True, 100.0, 120.0,
                40, 8, 10, 16, True)
            for i in range(200)]
        summary = audit_speculative("target", "draft-4", chat + code)
        self.assertEqual(summary.verdict, "mixed")
        self.assertGreater(summary.median_speedup, 1.10)
        code_row = [r for r in summary.by_slice
                    if r.slice == "code"][0]
        self.assertAlmostEqual(code_row.acceptance_rate, 0.2)
        self.assertLess(code_row.median_speedup, 1.0)
        self.assertTrue(any("route it" in r for r in summary.reasons))

    def test_thirty_clean_items_prove_nothing(self):
        summary = audit_speculative(
            "target", "draft-4",
            rows([("chat", 15, 0, 0, 0), ("code", 15, 0, 0, 0)]))
        self.assertEqual(summary.verdict, "unknown")

    def test_unmeasured_divergence_cannot_be_lossless(self):
        summary = audit_speculative(
            "target", "draft-4", rows(STEADY, output_match=None))
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.divergence_rate)
        self.assertTrue(any("not measured" in r
                            for r in summary.reasons))

    def test_partially_measured_divergence_is_unknown(self):
        probes = rows(STEADY)
        probes = [
            SpeculativeProbe(
                p.item_id, p.slice, p.target_passed,
                p.speculative_passed, p.target_latency_ms,
                p.speculative_latency_ms, p.draft_tokens_proposed,
                p.draft_tokens_accepted, p.verification_steps,
                p.output_tokens, True if i < 300 else None)
            for i, p in enumerate(probes)]
        summary = audit_speculative("target", "draft-4", probes)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.divergence_measured, 300)

    def test_single_slice_cannot_clear_a_draft(self):
        summary = audit_speculative(
            "target", "draft-4", rows([("chat", 540, 12, 12, 36)]))
        self.assertEqual(summary.verdict, "unknown")
        self.assertTrue(any("slice" in r for r in summary.reasons))

    def test_thin_slice_blocks_lossless_verdict(self):
        probes = rows([("chat", 540, 12, 12, 36),
                       ("code", 10, 0, 0, 0)])
        summary = audit_speculative("target", "draft-4", probes)
        self.assertEqual(summary.verdict, "unknown")
        self.assertTrue(any("thin" in r or "only 10" in r
                            for r in summary.reasons))

    def test_custom_thresholds_can_clear_a_smaller_sample(self):
        limits = SpeculativeThresholds(
            max_divergence_rate=0.05, max_quality_drop=0.05,
            min_pairs=50, min_slice_pairs=20)
        summary = audit_speculative(
            "target", "draft-4",
            rows([("chat", 100, 0, 0, 0), ("code", 100, 0, 0, 0)]),
            thresholds=limits)
        self.assertEqual(summary.verdict, "lossless_and_faster")

    def test_to_dict_and_markdown(self):
        summary = audit_speculative("target", "draft-4", rows(STEADY))
        data = summary.to_dict()
        self.assertEqual(data["verdict"], "lossless_and_faster")
        self.assertEqual(len(data["by_slice"]), 2)
        self.assertEqual(data["divergence_interval"][0], 0.0)
        text = speculative_markdown(summary)
        self.assertIn("lossless_and_faster", text)
        self.assertIn("draft acceptance", text)
        self.assertIn("chat", text)

    def test_duplicate_and_empty_probes_refused(self):
        probes = rows([("chat", 2, 0, 0, 0)])
        with self.assertRaises(ValueError):
            audit_speculative("target", "draft-4", probes + probes[:1])
        with self.assertRaises(ValueError):
            audit_speculative("target", "draft-4", [])


class ProbeValidationTests(unittest.TestCase):
    def probe(self, **overrides):
        values = dict(
            item_id="i0", slice="chat", target_passed=True,
            speculative_passed=True, target_latency_ms=100.0,
            speculative_latency_ms=55.0, draft_tokens_proposed=40,
            draft_tokens_accepted=30, verification_steps=10,
            output_tokens=36, output_match=True)
        values.update(overrides)
        return SpeculativeProbe(**values)

    def test_accepted_cannot_exceed_proposed(self):
        with self.assertRaises(ValueError):
            self.probe(draft_tokens_accepted=41)

    def test_output_cannot_exceed_accepted_plus_steps(self):
        # Each step emits at most the accepted tokens plus one
        # bonus or correction token: 30 + 10 = 40 here.
        with self.assertRaises(ValueError):
            self.probe(output_tokens=41)
        self.probe(output_tokens=40)

    def test_bad_counts_and_latencies_refused(self):
        for overrides in (
                {"draft_tokens_proposed": 0},
                {"verification_steps": 0},
                {"output_tokens": 0},
                {"draft_tokens_accepted": -1},
                {"target_latency_ms": 0.0},
                {"speculative_latency_ms": -5.0},
                {"target_passed": 1},
                {"output_match": "yes"},
                {"slice": ""}):
            with self.assertRaises(ValueError, msg=str(overrides)):
                self.probe(**overrides)

    def test_bad_thresholds_refused(self):
        for overrides in (
                {"max_divergence_rate": 0.0},
                {"max_quality_drop": 1.0},
                {"min_pairs": 0},
                {"min_median_speedup": 0.0},
                {"confidence": 1.0}):
            with self.assertRaises(ValueError, msg=str(overrides)):
                SpeculativeThresholds(**overrides)


class PlanningHelperTests(unittest.TestCase):
    def test_expected_tokens_per_step(self):
        self.assertAlmostEqual(
            expected_tokens_per_step(0.75, 4), 3.05078125)
        self.assertEqual(expected_tokens_per_step(0.0, 4), 1.0)
        self.assertEqual(expected_tokens_per_step(1.0, 4), 5.0)
        self.assertEqual(expected_tokens_per_step(0.5, 0), 1.0)
        with self.assertRaises(ValueError):
            expected_tokens_per_step(1.5, 4)
        with self.assertRaises(ValueError):
            expected_tokens_per_step(0.5, -1)

    def test_implied_probability_inverts_accepted_per_step(self):
        # Alpha 0.75 at draft length 4 accepts about 2.05 tokens
        # per step, so accepted over proposed reads about 0.51,
        # not 0.75. The inversion recovers alpha.
        accepted_per_step = sum(0.75 ** i for i in range(1, 5))
        self.assertAlmostEqual(accepted_per_step / 4, 0.513, places=3)
        self.assertAlmostEqual(
            implied_acceptance_probability(accepted_per_step, 4),
            0.75, places=6)
        self.assertEqual(implied_acceptance_probability(0.0, 4), 0.0)
        self.assertEqual(implied_acceptance_probability(4.0, 4), 1.0)
        with self.assertRaises(ValueError):
            implied_acceptance_probability(-1.0, 4)
        with self.assertRaises(ValueError):
            implied_acceptance_probability(1.0, 0)

    def test_best_draft_length_prices_the_draft(self):
        # No acceptance: do not speculate.
        self.assertEqual(best_draft_length(0.0, 0.05), (0, 1.0))
        # Cheap draft, strong acceptance: a long draft pays.
        length, speedup = best_draft_length(0.75, 0.05)
        self.assertEqual(length, 7)
        self.assertAlmostEqual(speedup, 2.666, places=3)
        # Expensive draft: only the shortest draft pays.
        length, speedup = best_draft_length(0.75, 0.5)
        self.assertEqual(length, 1)
        self.assertGreater(speedup, 1.0)
        # Draft as expensive as the target never pays.
        self.assertEqual(best_draft_length(0.75, 1.0), (0, 1.0))
        with self.assertRaises(ValueError):
            best_draft_length(0.75, -0.1)

    def test_pairs_needed_for_divergence_tolerance(self):
        self.assertEqual(pairs_needed_for_divergence_tolerance(), 381)
        self.assertLess(
            pairs_needed_for_divergence_tolerance(0.05), 381)
        with self.assertRaises(ValueError):
            pairs_needed_for_divergence_tolerance(0.0)


if __name__ == "__main__":
    unittest.main()
