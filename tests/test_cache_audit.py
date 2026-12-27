import json
import unittest

from agent_eval.cache_audit import (
    CacheAuditThresholds,
    RequestCacheRecord,
    cache_audit_markdown,
    compare_cache_runs,
    summarise_cache_run,
)


def record(request_id="r1", prompt=1000, cached=0, latency=500.0, **kwargs):
    return RequestCacheRecord(
        request_id=request_id, prompt_tokens=prompt,
        cached_tokens=cached, latency_ms=latency, **kwargs)


def run(prefix, count, cached, latency, prompt=1000):
    return [record(f"{prefix}{i}", prompt=prompt, cached=cached,
                   latency=latency) for i in range(count)]


class RecordTests(unittest.TestCase):
    def test_hit_fraction_and_uncached(self):
        rec = record(prompt=1000, cached=750)
        self.assertEqual(rec.hit_fraction, 0.75)
        self.assertEqual(rec.uncached_tokens, 250)

    def test_unknown_cache_state_is_none_not_zero(self):
        rec = record(cached=None)
        self.assertIsNone(rec.hit_fraction)
        self.assertIsNone(rec.uncached_tokens)

    def test_zero_token_prompt_hit_fraction_is_zero(self):
        self.assertEqual(record(prompt=0, cached=0).hit_fraction, 0.0)

    def test_cached_cannot_exceed_prompt(self):
        with self.assertRaises(ValueError):
            record(prompt=100, cached=101)

    def test_negative_and_bool_inputs_rejected(self):
        with self.assertRaises(ValueError):
            record(prompt=-1)
        with self.assertRaises(ValueError):
            record(latency=True)
        with self.assertRaises(ValueError):
            record(latency=float("nan"))

    def test_ttft_cannot_exceed_latency(self):
        with self.assertRaises(ValueError):
            record(latency=100.0, ttft_ms=101.0)

    def test_thresholds_validated(self):
        with self.assertRaises(ValueError):
            CacheAuditThresholds(max_hit_rate_delta=1.5)
        with self.assertRaises(ValueError):
            CacheAuditThresholds(min_stratum_requests=0)


class SummaryTests(unittest.TestCase):
    def test_token_weighted_hit_rate(self):
        summary = summarise_cache_run("a", [
            record("r1", prompt=1000, cached=900),
            record("r2", prompt=100, cached=0),
        ])
        # 900 of 1100 tokens, not the 45 percent request average.
        self.assertAlmostEqual(summary.hit_rate, 900 / 1100)
        self.assertEqual(summary.cached_tokens, 900)
        self.assertEqual(summary.uncached_tokens, 200)
        self.assertEqual(summary.warm_requests, 1)
        self.assertEqual(summary.cold_requests, 1)

    def test_unknown_requests_do_not_dilute_hit_rate(self):
        summary = summarise_cache_run("a", [
            record("r1", prompt=1000, cached=500),
            record("r2", prompt=1000, cached=None),
        ])
        self.assertEqual(summary.hit_rate, 0.5)
        self.assertEqual(summary.unknown_fraction, 0.5)
        self.assertEqual(summary.prompt_tokens, 1000)

    def test_no_telemetry_hit_rate_is_none(self):
        summary = summarise_cache_run("a", run("r", 3, None, 500.0))
        self.assertIsNone(summary.hit_rate)
        self.assertEqual(summary.unknown_fraction, 1.0)

    def test_latency_split_by_stratum(self):
        summary = summarise_cache_run("a", [
            *run("c", 3, 0, 800.0),
            *run("w", 3, 900, 300.0),
        ])
        self.assertEqual(summary.cold_median_latency_ms, 800.0)
        self.assertEqual(summary.warm_median_latency_ms, 300.0)
        self.assertIsNotNone(summary.median_latency_ms)
        self.assertIsNotNone(summary.p95_latency_ms)

    def test_ttft_split_and_missing_ttft(self):
        summary = summarise_cache_run("a", [
            record("c1", cached=0, latency=800.0, ttft_ms=600.0),
            record("w1", cached=900, latency=300.0, ttft_ms=80.0),
        ])
        self.assertEqual(summary.cold_median_ttft_ms, 600.0)
        self.assertEqual(summary.warm_median_ttft_ms, 80.0)
        bare = summarise_cache_run("b", run("r", 2, 0, 500.0))
        self.assertIsNone(bare.cold_median_ttft_ms)

    def test_billed_versus_cold_equivalent_cost(self):
        summary = summarise_cache_run(
            "a", run("r", 10, 800, 300.0),
            uncached_input_per_million=3.0,
            cached_input_per_million=0.3)
        # 10k prompt tokens: 2k uncached at $3/M, 8k cached at $0.3/M.
        self.assertAlmostEqual(summary.billed_input_cost_usd, 0.0084)
        self.assertAlmostEqual(
            summary.cold_equivalent_input_cost_usd, 0.03)
        self.assertAlmostEqual(summary.cache_saving_fraction, 0.72)

    def test_cost_is_none_without_prices(self):
        summary = summarise_cache_run("a", run("r", 2, 500, 300.0))
        self.assertIsNone(summary.billed_input_cost_usd)
        self.assertIsNone(summary.cold_equivalent_input_cost_usd)
        self.assertIsNone(summary.cache_saving_fraction)

    def test_half_a_price_table_is_an_error(self):
        with self.assertRaises(ValueError):
            summarise_cache_run("a", run("r", 1, 0, 1.0),
                                uncached_input_per_million=3.0)

    def test_duplicate_request_ids_rejected(self):
        with self.assertRaises(ValueError):
            summarise_cache_run("a", [record("r1"), record("r1")])

    def test_empty_run_rejected(self):
        with self.assertRaises(ValueError):
            summarise_cache_run("a", [])

    def test_summary_serialises(self):
        summary = summarise_cache_run("a", run("r", 2, 500, 300.0))
        payload = json.loads(json.dumps(summary.to_dict()))
        self.assertEqual(payload["hit_rate"], 0.5)


class ComparisonTests(unittest.TestCase):
    def test_warm_candidate_latency_win_is_contaminated(self):
        result = compare_cache_runs(
            "base", run("b", 10, 0, 800.0),
            "cand", run("c", 10, 900, 300.0))
        self.assertEqual(result.verdict, "contaminated")
        self.assertAlmostEqual(result.hit_rate_delta, 0.9)
        self.assertAlmostEqual(result.headline_latency_delta, -0.625)

    def test_cold_candidate_buried_by_warm_baseline(self):
        result = compare_cache_runs(
            "base", run("b", 10, 900, 300.0),
            "cand", run("c", 10, 0, 800.0))
        self.assertEqual(result.verdict, "contaminated")

    def test_matched_hit_rates_genuine_win_is_comparable(self):
        result = compare_cache_runs(
            "base", run("b", 10, 500, 800.0),
            "cand", run("c", 10, 520, 600.0))
        self.assertEqual(result.verdict, "comparable")
        self.assertAlmostEqual(result.headline_latency_delta, -0.25)

    def test_missing_telemetry_is_unknown_not_comparable(self):
        result = compare_cache_runs(
            "base", run("b", 10, None, 800.0),
            "cand", run("c", 10, 900, 300.0))
        self.assertEqual(result.verdict, "unknown")
        self.assertTrue(any("unknown, not zero" in r
                            for r in result.reasons))

    def test_partly_missing_telemetry_over_limit_is_unknown(self):
        candidate = run("c", 9, 900, 300.0) + [record("cx", cached=None)]
        result = compare_cache_runs(
            "base", run("b", 10, 0, 800.0), "cand", candidate)
        self.assertEqual(result.verdict, "unknown")

    def test_small_unknown_fraction_within_limit_still_judged(self):
        candidate = run("c", 20, 900, 300.0) + [record("cx", cached=None)]
        result = compare_cache_runs(
            "base", run("b", 20, 0, 800.0), "cand", candidate)
        self.assertEqual(result.verdict, "contaminated")

    def test_mix_shift_reversal_is_contaminated(self):
        # Candidate slower inside both strata, faster overall,
        # because most of its requests landed warm.
        baseline = [*run("bc", 8, 0, 800.0), *run("bw", 4, 900, 300.0)]
        candidate = [*run("cc", 4, 0, 900.0), *run("cw", 8, 900, 350.0)]
        result = compare_cache_runs("base", baseline, "cand", candidate)
        self.assertEqual(result.verdict, "contaminated")
        self.assertLess(result.headline_latency_delta, 0)
        self.assertGreater(result.cold_latency_delta, 0)
        self.assertGreater(result.warm_latency_delta, 0)
        self.assertTrue(any("reverses" in r for r in result.reasons))

    def test_cold_stratum_confirmation_rescues_shifted_run(self):
        # Hit rate shifted a lot, but cold requests, where neither
        # side got cache help, are faster by a similar size.
        baseline = [*run("bc", 5, 0, 800.0), *run("bw", 5, 900, 300.0)]
        candidate = [*run("cc", 5, 0, 500.0), *run("cw", 15, 900, 200.0)]
        result = compare_cache_runs("base", baseline, "cand", candidate)
        self.assertEqual(result.verdict, "comparable")
        self.assertTrue(any("cold stratum confirms" in r
                            for r in result.reasons))

    def test_shift_against_headline_is_comparable(self):
        # Candidate ran colder and still won, so cache state did
        # not produce the headline.
        result = compare_cache_runs(
            "base", run("b", 10, 900, 800.0),
            "cand", run("c", 10, 0, 600.0))
        self.assertEqual(result.verdict, "comparable")

    def test_small_strata_reported_not_invented(self):
        result = compare_cache_runs(
            "base", run("b", 2, 0, 800.0),
            "cand", run("c", 2, 900, 300.0))
        self.assertEqual(result.verdict, "contaminated")
        self.assertIsNone(result.cold_latency_delta)
        self.assertTrue(any("too small" in r for r in result.reasons))

    def test_thresholds_are_caller_set(self):
        strict = CacheAuditThresholds(max_hit_rate_delta=0.01)
        result = compare_cache_runs(
            "base", run("b", 10, 500, 800.0),
            "cand", run("c", 10, 560, 600.0),
            thresholds=strict)
        self.assertEqual(result.verdict, "contaminated")

    def test_prices_flow_into_summaries(self):
        result = compare_cache_runs(
            "base", run("b", 10, 0, 800.0),
            "cand", run("c", 10, 900, 300.0),
            uncached_input_per_million=3.0,
            cached_input_per_million=0.3)
        self.assertIsNotNone(result.candidate.billed_input_cost_usd)
        self.assertGreater(
            result.candidate.cache_saving_fraction, 0.5)

    def test_comparison_serialises_and_renders(self):
        result = compare_cache_runs(
            "base", run("b", 10, 0, 800.0),
            "cand", run("c", 10, 900, 300.0))
        payload = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(payload["verdict"], "contaminated")
        markdown = cache_audit_markdown(result)
        self.assertIn("contaminated", markdown)
        self.assertIn("| base |", markdown)
        self.assertNotIn(chr(0x2014), markdown)


if __name__ == "__main__":
    unittest.main()
