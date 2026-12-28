import unittest

from agent_eval.quantization_audit import (
    QuantizationThresholds,
    QuantizedProbe,
    audit_quantization,
    pairs_needed_for_drop_tolerance,
    quantization_markdown,
)


def rows(spec, ref_ms=100.0, quant_ms=50.0, output_match=True):
    """spec: list of (slice, both_pass, ref_only, quant_only, both_fail)."""
    out = []
    i = 0
    for slice_name, both_pass, ref_only, quant_only, both_fail in spec:
        for count, ref, quant in (
                (both_pass, True, True), (ref_only, True, False),
                (quant_only, False, True), (both_fail, False, False)):
            for _ in range(count):
                out.append(QuantizedProbe(
                    f"i{i}", slice_name, ref, quant, ref_ms, quant_ms,
                    output_match))
                i += 1
    return out


# 600 items: ruling out a 0.02 drop takes 189 all-concordant items,
# so a steady checkpoint needs a sample of this size to clear.
STEADY = [("arithmetic", 270, 6, 6, 18), ("code", 270, 6, 6, 18)]


class QuantizationAuditTests(unittest.TestCase):
    def test_steady_fast_checkpoint_is_acceptable(self):
        summary = audit_quantization(
            "fp16", "int8", rows(STEADY),
            reference_bytes=16_000, quantized_bytes=8_000)
        self.assertEqual(summary.verdict, "acceptable")
        self.assertEqual(summary.pairs, 600)
        self.assertAlmostEqual(summary.drop, 0.0)
        self.assertAlmostEqual(summary.median_speedup, 2.0)
        self.assertAlmostEqual(summary.memory_saving, 0.5)
        self.assertEqual(summary.output_flip_rate, 0.0)

    def test_headline_collapse_is_degraded(self):
        summary = audit_quantization(
            "fp16", "int4",
            rows([("arithmetic", 60, 35, 2, 3), ("code", 60, 35, 2, 3)]))
        self.assertEqual(summary.verdict, "degraded")
        self.assertGreater(summary.drop_interval[0], 0.02)

    def test_slice_collapse_hidden_by_headline_is_degraded(self):
        # Headline drop is 30/400 = 0.075 net of gains elsewhere;
        # arithmetic alone drops 0.30. The slice verdict must fire.
        summary = audit_quantization(
            "fp16", "int4",
            rows([("arithmetic", 65, 30, 0, 5),
                  ("code", 200, 0, 0, 0),
                  ("chat", 95, 0, 5, 0)]))
        self.assertEqual(summary.verdict, "degraded")
        self.assertTrue(any("arithmetic" in r for r in summary.reasons))
        arith = [r for r in summary.by_slice if r.slice == "arithmetic"][0]
        self.assertAlmostEqual(arith.drop, 0.30)

    def test_no_speedup_and_no_size_saving_is_no_benefit(self):
        summary = audit_quantization(
            "fp16", "int8", rows(STEADY, quant_ms=100.0),
            reference_bytes=16_000, quantized_bytes=15_000)
        self.assertEqual(summary.verdict, "no_benefit")

    def test_slower_but_much_smaller_can_be_acceptable(self):
        summary = audit_quantization(
            "fp16", "int4", rows(STEADY, quant_ms=120.0),
            reference_bytes=16_000, quantized_bytes=4_000)
        self.assertEqual(summary.verdict, "acceptable")
        self.assertAlmostEqual(summary.memory_saving, 0.75)

    def test_fast_but_unmeasured_size_still_counts_as_benefit(self):
        summary = audit_quantization("fp16", "int8", rows(STEADY))
        self.assertEqual(summary.verdict, "acceptable")
        self.assertIsNone(summary.memory_saving)

    def test_median_speedup_without_majority_is_not_benefit(self):
        # Half the items 4x faster, half slower: median ratio is
        # pulled up but the quantized side is not faster on a clear
        # majority, so no benefit is proven.
        probes = rows(STEADY)
        mixed = []
        for idx, probe in enumerate(probes):
            quant_ms = 25.0 if idx % 2 == 0 else 110.0
            mixed.append(QuantizedProbe(
                probe.item_id, probe.slice, probe.reference_passed,
                probe.quantized_passed, 100.0, quant_ms, True))
        summary = audit_quantization("fp16", "int8", mixed)
        self.assertEqual(summary.faster_share, 0.5)
        self.assertEqual(summary.verdict, "no_benefit")

    def test_small_clean_sample_is_unknown_not_acceptable(self):
        summary = audit_quantization(
            "fp16", "int8",
            rows([("arithmetic", 15, 0, 0, 0), ("code", 15, 0, 0, 0)]))
        self.assertEqual(summary.verdict, "unknown")

    def test_single_slice_cannot_clear_a_checkpoint(self):
        summary = audit_quantization(
            "fp16", "int8", rows([("chat", 190, 2, 2, 6)]))
        self.assertEqual(summary.verdict, "unknown")
        self.assertTrue(any("slice" in r for r in summary.reasons))

    def test_thin_slice_blocks_acceptable(self):
        summary = audit_quantization(
            "fp16", "int8",
            rows([("arithmetic", 10, 0, 0, 0),
                  ("code", 180, 2, 2, 6)]))
        self.assertEqual(summary.verdict, "unknown")
        self.assertTrue(any("arithmetic" in r for r in summary.reasons))

    def test_output_churn_with_held_pass_rate_is_degraded(self):
        probes = rows(STEADY, output_match=False)
        summary = audit_quantization("fp16", "int8", probes)
        self.assertEqual(summary.verdict, "degraded")
        self.assertEqual(summary.output_flip_rate, 1.0)

    def test_partial_output_measurement_blocks_acceptable(self):
        probes = rows(STEADY)
        partial = [
            QuantizedProbe(p.item_id, p.slice, p.reference_passed,
                           p.quantized_passed, 100.0, 50.0,
                           True if idx < 50 else None)
            for idx, p in enumerate(probes)]
        summary = audit_quantization("fp16", "int8", partial)
        self.assertEqual(summary.verdict, "unknown")

    def test_unmeasured_output_is_noted_not_blocking(self):
        probes = rows(STEADY, output_match=None)
        summary = audit_quantization("fp16", "int8", probes)
        self.assertEqual(summary.verdict, "acceptable")
        self.assertIsNone(summary.output_flip_rate)
        self.assertTrue(any("not measured" in r for r in summary.reasons))

    def test_heavy_two_way_churn_is_unknown(self):
        summary = audit_quantization(
            "fp16", "int8",
            rows([("arithmetic", 50, 25, 25, 0),
                  ("code", 50, 25, 25, 0)]))
        self.assertEqual(summary.verdict, "unknown")
        self.assertAlmostEqual(summary.drop, 0.0)

    def test_quantized_better_than_reference_is_not_degraded(self):
        summary = audit_quantization(
            "fp16", "int8",
            rows([("arithmetic", 80, 0, 15, 5),
                  ("code", 80, 0, 15, 5)]))
        self.assertNotEqual(summary.verdict, "degraded")
        self.assertLess(summary.drop, 0)

    def test_degraded_outranks_no_benefit(self):
        summary = audit_quantization(
            "fp16", "int4",
            rows([("arithmetic", 60, 35, 2, 3),
                  ("code", 60, 35, 2, 3)], quant_ms=100.0))
        self.assertEqual(summary.verdict, "degraded")

    def test_custom_thresholds_are_respected(self):
        strict = QuantizationThresholds(min_median_speedup=3.0)
        summary = audit_quantization(
            "fp16", "int8", rows(STEADY), thresholds=strict)
        self.assertEqual(summary.verdict, "no_benefit")

    def test_pairs_needed_floor(self):
        needed = pairs_needed_for_drop_tolerance(0.02)
        self.assertGreater(needed, 100)
        self.assertLess(pairs_needed_for_drop_tolerance(0.05), needed)
        with self.assertRaises(ValueError):
            pairs_needed_for_drop_tolerance(0.0)
        with self.assertRaises(ValueError):
            pairs_needed_for_drop_tolerance(1.5)

    def test_validation(self):
        with self.assertRaises(ValueError):
            QuantizedProbe("", "code", True, True, 100.0, 50.0)
        with self.assertRaises(ValueError):
            QuantizedProbe("i1", "", True, True, 100.0, 50.0)
        with self.assertRaises(ValueError):
            QuantizedProbe("i1", "code", True, True, 0.0, 50.0)
        with self.assertRaises(ValueError):
            QuantizedProbe("i1", "code", True, True, 100.0, -1.0)
        with self.assertRaises(ValueError):
            QuantizedProbe("i1", "code", True, True, 100.0, 50.0, "yes")
        with self.assertRaises(ValueError):
            QuantizationThresholds(max_quality_drop=0.0)
        with self.assertRaises(ValueError):
            QuantizationThresholds(min_pairs=0)
        with self.assertRaises(ValueError):
            QuantizationThresholds(min_memory_saving=1.0)
        with self.assertRaises(ValueError):
            audit_quantization("fp16", "int8", [])
        dup = rows([("code", 2, 0, 0, 0)])
        dup[1] = QuantizedProbe(dup[0].item_id, "code", True, True,
                                 100.0, 50.0)
        with self.assertRaises(ValueError):
            audit_quantization("fp16", "int8", dup)
        with self.assertRaises(ValueError):
            audit_quantization("fp16", "int8", rows(STEADY),
                               reference_bytes=16_000)
        with self.assertRaises(ValueError):
            audit_quantization("fp16", "int8", rows(STEADY),
                               reference_bytes=16_000, quantized_bytes=0)

    def test_markdown_and_dict(self):
        summary = audit_quantization(
            "fp16", "int8", rows(STEADY),
            reference_bytes=16_000, quantized_bytes=8_000)
        text = quantization_markdown(summary)
        self.assertIn("acceptable", text)
        self.assertIn("arithmetic", text)
        data = summary.to_dict()
        self.assertEqual(data["verdict"], "acceptable")
        self.assertEqual(len(data["by_slice"]), 2)
        self.assertEqual(len(data["drop_interval"]), 2)


if __name__ == "__main__":
    unittest.main()
