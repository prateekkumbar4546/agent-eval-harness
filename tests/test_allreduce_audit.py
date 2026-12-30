"""Tests for the gradient all-reduce and sharding audits."""

import math
import unittest

from agent_eval.allreduce_audit import (
    AllReduceThresholds,
    RankGradient,
    ShardAssignment,
    allreduce_markdown,
    audit_allreduce,
    audit_sharding,
    compute_reduction,
    sharding_markdown,
    weight_distortion,
)


def _rows(reduced, samples=(100, 50), locals_=((1.0, 2.0), (3.0, -1.0))):
    return [
        RankGradient(rank=i, samples=samples[i],
                     local_gradient=locals_[i],
                     reduced_gradient=reduced)
        for i in range(len(samples))
    ]


# Sample weighted mean of the default rows:
# ((100*1 + 50*3) / 150, (100*2 + 50*-1) / 150) = (5/3, 1).
WEIGHTED = (5.0 / 3.0, 1.0)
# Rank mean: ((1+3)/2, (2-1)/2) = (2, 0.5).
RANK_MEAN = (2.0, 0.5)


class ComputeReductionTests(unittest.TestCase):
    def test_sample_weighted_mean(self):
        rows = _rows(WEIGHTED)
        result = compute_reduction(rows, "sample_weighted_mean")
        for got, want in zip(result, WEIGHTED):
            self.assertAlmostEqual(got, want)

    def test_rank_mean(self):
        self.assertEqual(
            compute_reduction(_rows(RANK_MEAN), "rank_mean"),
            RANK_MEAN)

    def test_sum_of_rank_means(self):
        self.assertEqual(
            compute_reduction(_rows(None), "sum_of_rank_means"),
            (4.0, 1.0))

    def test_equal_shards_modes_agree(self):
        rows = _rows(None, samples=(64, 64))
        self.assertEqual(
            compute_reduction(rows, "sample_weighted_mean"),
            compute_reduction(rows, "rank_mean"))

    def test_unknown_mode_refused(self):
        with self.assertRaises(ValueError):
            compute_reduction(_rows(None), "median")

    def test_empty_refused(self):
        with self.assertRaises(ValueError):
            compute_reduction([], "rank_mean")

    def test_weighted_needs_samples(self):
        rows = _rows(None, samples=(0, 0))
        with self.assertRaises(ValueError):
            compute_reduction(rows, "sample_weighted_mean")

    def test_weight_distortion_rank_mean(self):
        self.assertEqual(
            weight_distortion(_rows(None), "rank_mean"), 2.0)

    def test_weight_distortion_weighted_is_one(self):
        self.assertEqual(
            weight_distortion(_rows(None), "sample_weighted_mean"),
            1.0)

    def test_weight_distortion_no_samples(self):
        self.assertIsNone(
            weight_distortion(_rows(None, samples=(0, 0)),
                              "rank_mean"))


class AuditAllReduceTests(unittest.TestCase):
    def test_clean_weighted_step_equivalent(self):
        summary = audit_allreduce("run", _rows(WEIGHTED),
                                  world_size=2)
        self.assertEqual(summary.verdict, "equivalent")
        self.assertEqual(summary.failed_checks, 0)
        self.assertEqual(summary.total_samples, 150)
        self.assertAlmostEqual(summary.max_rel_error, 0.0)
        self.assertIsNone(summary.suspected_fault)

    def test_rank_mean_over_uneven_shards_attributed(self):
        summary = audit_allreduce("run", _rows(RANK_MEAN),
                                  world_size=2)
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertEqual(summary.suspected_fault, "rank_mean")
        self.assertEqual(
            summary.check("reduction_match").status, "fail")

    def test_declared_rank_mean_still_not_equivalent(self):
        summary = audit_allreduce("run", _rows(RANK_MEAN),
                                  mode="rank_mean", world_size=2)
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertEqual(
            summary.check("reduction_match").status, "pass")
        self.assertEqual(
            summary.check("sample_weighting").status, "fail")
        self.assertEqual(summary.distortion, 2.0)

    def test_declared_rank_mean_equal_shards_equivalent(self):
        rows = _rows(RANK_MEAN, samples=(64, 64))
        summary = audit_allreduce("run", rows, mode="rank_mean",
                                  world_size=2)
        self.assertEqual(summary.verdict, "equivalent")

    def test_sum_attributed(self):
        summary = audit_allreduce("run", _rows((4.0, 1.0)),
                                  world_size=2)
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertEqual(summary.suspected_fault,
                         "sum_of_rank_means")

    def test_dropped_rank_attributed(self):
        # Only rank 0 entered: reduced equals its local mean.
        summary = audit_allreduce("run", _rows((1.0, 2.0)),
                                  world_size=2)
        self.assertEqual(summary.suspected_fault,
                         "rank 1 dropped from the collective")

    def test_zeroed_rank_attributed(self):
        # Rank 1 zeroed but denominator kept: (100/150, 200/150).
        summary = audit_allreduce(
            "run", _rows((2.0 / 3.0, 4.0 / 3.0)), world_size=2)
        self.assertIn("zeroed", summary.suspected_fault)

    def test_doubled_rank_attributed(self):
        # Rank 0 counted twice: total 250 samples.
        doubled = ((200 * 1.0 + 50 * 3.0) / 250,
                   (200 * 2.0 + 50 * -1.0) / 250)
        summary = audit_allreduce("run", _rows(doubled),
                                  world_size=2)
        self.assertEqual(summary.suspected_fault,
                         "rank 0 counted twice")

    def test_unexplained_mismatch_has_no_suspect(self):
        summary = audit_allreduce("run", _rows((9.0, 9.0)),
                                  world_size=2)
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertIsNone(summary.suspected_fault)
        self.assertIn("no standard counterfactual",
                      summary.check("reduction_match").detail)

    def test_disagreeing_ranks_fail_consensus(self):
        rows = _rows(WEIGHTED)
        rows[1] = RankGradient(1, 50, (3.0, -1.0), (1.0, 2.0))
        summary = audit_allreduce("run", rows, world_size=2)
        self.assertEqual(
            summary.check("rank_consensus").status, "fail")
        self.assertEqual(summary.verdict, "not_equivalent")

    def test_missing_reduced_is_unknown(self):
        summary = audit_allreduce("run", _rows(None), world_size=2)
        self.assertEqual(summary.verdict, "unknown")
        self.assertGreater(summary.unknown_checks, 0)

    def test_partial_reduced_is_unknown(self):
        rows = _rows(WEIGHTED)
        rows[1] = RankGradient(1, 50, (3.0, -1.0), None)
        summary = audit_allreduce("run", rows, world_size=2)
        self.assertEqual(summary.verdict, "unknown")

    def test_missing_rank_fails_coverage(self):
        summary = audit_allreduce("run", _rows(WEIGHTED),
                                  world_size=4)
        self.assertEqual(
            summary.check("rank_coverage").status, "fail")
        self.assertIn("2, 3",
                      summary.check("rank_coverage").detail)

    def test_duplicate_rank_fails_coverage(self):
        rows = _rows(WEIGHTED) + [
            RankGradient(1, 50, (3.0, -1.0), WEIGHTED)]
        summary = audit_allreduce("run", rows, world_size=2)
        self.assertEqual(
            summary.check("rank_coverage").status, "fail")

    def test_rank_outside_world_fails_coverage(self):
        rows = _rows(WEIGHTED) + [
            RankGradient(5, 10, (0.5, 0.5), WEIGHTED)]
        summary = audit_allreduce("run", rows, world_size=2)
        self.assertEqual(
            summary.check("rank_coverage").status, "fail")

    def test_inferred_world_catches_interior_gap(self):
        rows = [RankGradient(0, 100, (1.0, 2.0), WEIGHTED),
                RankGradient(2, 50, (3.0, -1.0), WEIGHTED)]
        summary = audit_allreduce("run", rows)
        self.assertEqual(summary.world_size, 3)
        self.assertEqual(
            summary.check("rank_coverage").status, "fail")

    def test_nonfinite_local_fails(self):
        rows = _rows(WEIGHTED,
                     locals_=((1.0, 2.0), (math.nan, -1.0)))
        summary = audit_allreduce("run", rows, world_size=2)
        self.assertEqual(
            summary.check("finite_local").status, "fail")
        self.assertEqual(summary.verdict, "not_equivalent")

    def test_nonfinite_reduced_fails(self):
        rows = _rows((math.inf, 1.0))
        summary = audit_allreduce("run", rows, world_size=2)
        self.assertEqual(
            summary.check("reduction_match").status, "fail")

    def test_silent_zero_rank_fails(self):
        rows = _rows((2.0 / 3.0, 4.0 / 3.0),
                     locals_=((1.0, 2.0), (0.0, 0.0)))
        summary = audit_allreduce("run", rows, world_size=2)
        self.assertEqual(
            summary.check("silent_zero_rank").status, "fail")

    def test_declared_zero_rank_passes(self):
        rows = _rows((2.0 / 3.0, 4.0 / 3.0),
                     locals_=((1.0, 2.0), (0.0, 0.0)))
        summary = audit_allreduce(
            "run", rows, world_size=2,
            thresholds=AllReduceThresholds(allow_zero_ranks=True))
        self.assertEqual(summary.verdict, "equivalent")

    def test_phantom_contribution_fails(self):
        rows = _rows(WEIGHTED, samples=(100, 0))
        # Weighted mean is rank 0 alone; report that so only the
        # contribution check can fail.
        rows = [RankGradient(0, 100, (1.0, 2.0), (1.0, 2.0)),
                RankGradient(1, 0, (3.0, -1.0), (1.0, 2.0))]
        summary = audit_allreduce("run", rows, world_size=2)
        self.assertEqual(
            summary.check("contribution").status, "fail")

    def test_idle_rank_with_zero_gradient_passes(self):
        rows = [RankGradient(0, 100, (1.0, 2.0), (1.0, 2.0)),
                RankGradient(1, 0, (0.0, 0.0), (1.0, 2.0))]
        summary = audit_allreduce("run", rows, world_size=2)
        self.assertEqual(summary.verdict, "equivalent")

    def test_no_samples_anywhere_fails(self):
        rows = _rows((0.0, 0.0), samples=(0, 0),
                     locals_=((0.0, 0.0), (0.0, 0.0)))
        summary = audit_allreduce("run", rows, world_size=2)
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertEqual(
            summary.check("contribution").status, "fail")

    def test_small_float_noise_within_tolerance(self):
        noisy = (WEIGHTED[0] * (1 + 1e-6), WEIGHTED[1])
        summary = audit_allreduce("run", _rows(noisy),
                                  world_size=2)
        self.assertEqual(summary.verdict, "equivalent")

    def test_single_rank_equivalent(self):
        rows = [RankGradient(0, 32, (0.5, -0.25), (0.5, -0.25))]
        summary = audit_allreduce("run", rows, world_size=1)
        self.assertEqual(summary.verdict, "equivalent")

    def test_distortion_bound_configurable(self):
        summary = audit_allreduce(
            "run", _rows(RANK_MEAN), mode="rank_mean",
            world_size=2,
            thresholds=AllReduceThresholds(max_distortion=2.5))
        self.assertEqual(summary.verdict, "equivalent")

    def test_to_dict_round_trip_fields(self):
        summary = audit_allreduce("run", _rows(RANK_MEAN),
                                  world_size=2)
        data = summary.to_dict()
        self.assertEqual(data["suspected_fault"], "rank_mean")
        self.assertEqual(data["world_size"], 2)
        self.assertTrue(data["checks"])

    def test_markdown_renders(self):
        text = allreduce_markdown(
            audit_allreduce("run", _rows(RANK_MEAN), world_size=2))
        self.assertIn("not_equivalent", text)
        self.assertIn("Suspected fault: rank_mean", text)
        self.assertNotIn("\u2014", text)


class ValidationTests(unittest.TestCase):
    def test_rank_gradient_validation(self):
        with self.assertRaises(ValueError):
            RankGradient(-1, 10, (1.0,))
        with self.assertRaises(ValueError):
            RankGradient(0, -1, (1.0,))
        with self.assertRaises(ValueError):
            RankGradient(0, 10, ())
        with self.assertRaises(ValueError):
            RankGradient(0, 10, ("a",))
        with self.assertRaises(ValueError):
            RankGradient(0, 10, (1.0,), (1.0, 2.0))
        with self.assertRaises(ValueError):
            RankGradient(True, 10, (1.0,))

    def test_threshold_validation(self):
        with self.assertRaises(ValueError):
            AllReduceThresholds(rel_tol=0.5)
        with self.assertRaises(ValueError):
            AllReduceThresholds(max_distortion=0.5)
        with self.assertRaises(ValueError):
            AllReduceThresholds(max_shard_ratio=0.5)

    def test_audit_input_validation(self):
        with self.assertRaises(ValueError):
            audit_allreduce("", _rows(WEIGHTED))
        with self.assertRaises(ValueError):
            audit_allreduce("run", [])
        with self.assertRaises(ValueError):
            audit_allreduce("run", _rows(WEIGHTED), mode="median")
        with self.assertRaises(ValueError):
            audit_allreduce("run", _rows(WEIGHTED), world_size=0)
        rows = [RankGradient(0, 10, (1.0, 2.0), WEIGHTED),
                RankGradient(1, 10, (1.0,), (1.0,))]
        with self.assertRaises(ValueError):
            audit_allreduce("run", rows, world_size=2)


def _shards():
    return [
        ShardAssignment("embed", 1000, 0),
        ShardAssignment("layer0", 900, 1),
        ShardAssignment("layer1", 950, 0),
        ShardAssignment("head", 1000, 1),
    ]


class ShardingTests(unittest.TestCase):
    def test_balanced_partition(self):
        summary = audit_sharding(
            "run", _shards(), world_size=2,
            expected_tensors=["embed", "layer0", "layer1", "head"])
        self.assertEqual(summary.verdict, "balanced")
        self.assertEqual(summary.total_parameters, 3850)
        self.assertAlmostEqual(summary.shard_ratio, 1950 / 1900)

    def test_missing_tensor_fails_coverage(self):
        summary = audit_sharding(
            "run", _shards()[:3], world_size=2,
            expected_tensors=["embed", "layer0", "layer1", "head"])
        self.assertEqual(summary.verdict, "unbalanced")
        self.assertEqual(
            summary.check("tensor_coverage").status, "fail")
        self.assertIn("head",
                      summary.check("tensor_coverage").detail)

    def test_no_expected_list_is_unknown(self):
        summary = audit_sharding("run", _shards(), world_size=2)
        self.assertEqual(summary.verdict, "unknown")

    def test_duplicate_assignment_fails(self):
        rows = _shards() + [ShardAssignment("embed", 1000, 1)]
        summary = audit_sharding(
            "run", rows, world_size=2,
            expected_tensors=["embed", "layer0", "layer1", "head"])
        self.assertEqual(
            summary.check("single_owner").status, "fail")

    def test_owner_outside_world_fails(self):
        rows = _shards() + [ShardAssignment("extra", 10, 7)]
        summary = audit_sharding("run", rows, world_size=2)
        self.assertEqual(
            summary.check("owner_range").status, "fail")

    def test_imbalanced_partition_fails(self):
        rows = [ShardAssignment("big", 10000, 0),
                ShardAssignment("small", 100, 1)]
        summary = audit_sharding(
            "run", rows, world_size=2,
            expected_tensors=["big", "small"])
        self.assertEqual(
            summary.check("shard_balance").status, "fail")
        self.assertEqual(summary.shard_ratio, 100.0)

    def test_empty_rank_fails_balance(self):
        summary = audit_sharding(
            "run", _shards(), world_size=3,
            expected_tensors=["embed", "layer0", "layer1", "head"])
        self.assertEqual(
            summary.check("shard_balance").status, "fail")
        self.assertIsNone(summary.shard_ratio)

    def test_shard_ratio_bound_configurable(self):
        rows = [ShardAssignment("a", 130, 0),
                ShardAssignment("b", 100, 1)]
        summary = audit_sharding(
            "run", rows, world_size=2, expected_tensors=["a", "b"],
            thresholds=AllReduceThresholds(max_shard_ratio=1.5))
        self.assertEqual(summary.verdict, "balanced")

    def test_sharding_validation(self):
        with self.assertRaises(ValueError):
            ShardAssignment("", 10, 0)
        with self.assertRaises(ValueError):
            ShardAssignment("a", 0, 0)
        with self.assertRaises(ValueError):
            audit_sharding("run", [], world_size=2)
        with self.assertRaises(ValueError):
            audit_sharding("run", _shards(), world_size=0)

    def test_sharding_markdown_and_dict(self):
        summary = audit_sharding(
            "run", _shards(), world_size=2,
            expected_tensors=["embed", "layer0", "layer1", "head"])
        text = sharding_markdown(summary)
        self.assertIn("balanced", text)
        self.assertNotIn("\u2014", text)
        self.assertEqual(summary.to_dict()["world_size"], 2)


if __name__ == "__main__":
    unittest.main()
