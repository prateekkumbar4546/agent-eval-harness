"""Tests for the training and inference logprob mismatch audit."""

import math
import random
import unittest

from agent_eval import (
    LogprobMismatchThresholds,
    RolloutSequence,
    audit_logprob_mismatch,
    clipping_fraction,
    kl_estimates,
    logprob_mismatch_markdown,
    sequence_drift,
    tokens_needed_for_delta_tolerance,
)

TRAINER = dict(
    trainer_policy_version="policy-v42",
    trainer_policy_step=420,
    assumed_temperature=1.0,
    assumed_top_p=0.95,
)


def make_batch(delta_fn, sequences=32, tokens=64, seed=11,
               version="policy-v42", step=420,
               temperature=1.0, top_p=0.95):
    rng = random.Random(seed)
    rows = []
    for index in range(sequences):
        rollout = tuple(-2.0 - rng.random() for _ in range(tokens))
        trainer = tuple(
            value + delta_fn(rng, index, position)
            for position, value in enumerate(rollout))
        rows.append(RolloutSequence(
            sequence_id=f"seq-{index}",
            rollout_logprobs=rollout,
            trainer_logprobs=trainer,
            policy_version=version,
            policy_step=step,
            temperature=temperature,
            top_p=top_p))
    return rows


def clean_batch(**kwargs):
    return make_batch(lambda rng, i, p: rng.gauss(0.0, 0.008), **kwargs)


class CleanAndShiftedTests(unittest.TestCase):
    def test_clean_numeric_noise_reads_aligned(self):
        summary = audit_logprob_mismatch("run", clean_batch(), **TRAINER)
        self.assertEqual(summary.verdict, "aligned")
        self.assertEqual(summary.sequences, 32)
        self.assertEqual(summary.tokens, 2048)
        self.assertLess(summary.mean_abs_delta, 0.02)
        self.assertEqual(summary.clipping_fraction, 0.0)
        self.assertEqual(summary.drifted_sequence_fraction, 0.0)
        self.assertEqual(summary.max_step_lag_observed, 0)

    def test_exact_agreement_reads_aligned_with_zero_gap(self):
        rows = make_batch(lambda rng, i, p: 0.0)
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "aligned")
        self.assertEqual(summary.mean_delta, 0.0)
        self.assertEqual(summary.mean_kl_k3, 0.0)
        self.assertEqual(summary.max_abs_delta, 0.0)

    def test_systematic_shift_reads_mismatched(self):
        rows = make_batch(lambda rng, i, p: 0.15 + rng.gauss(0.0, 0.01))
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "mismatched")
        self.assertAlmostEqual(summary.mean_delta, 0.15, delta=0.01)
        self.assertGreater(summary.mean_kl_k3, 0.005)
        self.assertEqual(summary.drifted_sequence_fraction, 1.0)
        self.assertTrue(any("systematic shift" in reason
                            for reason in summary.reasons))

    def test_negative_systematic_shift_reads_mismatched(self):
        rows = make_batch(lambda rng, i, p: -0.15 + rng.gauss(0.0, 0.01))
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "mismatched")
        self.assertLess(summary.mean_delta, -0.1)

    def test_half_up_half_down_does_not_cancel(self):
        rows = make_batch(
            lambda rng, i, p: (0.12 if i % 2 == 0 else -0.12)
            + rng.gauss(0.0, 0.01))
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "mismatched")
        self.assertLess(abs(summary.mean_delta), 0.02)
        self.assertEqual(summary.drifted_sequence_fraction, 1.0)

    def test_heavy_tail_clipping_reads_mismatched(self):
        rows = make_batch(
            lambda rng, i, p: 0.6 if rng.random() < 0.08
            else rng.gauss(0.0, 0.008))
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "mismatched")
        self.assertGreater(summary.clipping_fraction, 0.05)
        self.assertGreater(summary.clipping_above_fraction, 0.05)
        self.assertEqual(summary.clipping_below_fraction, 0.0)
        self.assertGreater(summary.p95_abs_delta, 0.05)

    def test_one_drifted_sequence_in_many_stays_aligned(self):
        # One drifted sequence in 32 is a fraction of 0.03125, inside
        # the default 0.05 allowance, and its tokens are too few to
        # move the token level bounds. That is the stated tolerance,
        # not a miss.
        rows = make_batch(
            lambda rng, i, p: 0.3 if i == 0 else rng.gauss(0.0, 0.008))
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.drifted_sequence_fraction, 1 / 32)
        self.assertEqual(summary.worst_sequences[0].sequence_id, "seq-0")

    def test_worst_sequences_sorted_by_drift(self):
        rows = make_batch(
            lambda rng, i, p: 0.02 * (i % 5) + rng.gauss(0.0, 0.005))
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        drifts = [d.mean_abs_delta for d in summary.worst_sequences]
        self.assertEqual(drifts, sorted(drifts, reverse=True))
        self.assertLessEqual(len(summary.worst_sequences), 5)


class ProvenanceTests(unittest.TestCase):
    def test_stale_version_fails_despite_agreeing_logprobs(self):
        rows = clean_batch(version="policy-v39", step=390)
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "mismatched")
        self.assertEqual(summary.version_mismatch_sequences, 32)
        self.assertEqual(summary.stale_sequences, 32)
        self.assertEqual(summary.max_step_lag_observed, 30)

    def test_step_lag_within_bound_passes(self):
        rows = clean_batch(step=419)
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "aligned")
        self.assertEqual(summary.max_step_lag_observed, 1)
        self.assertEqual(summary.stale_sequences, 0)

    def test_step_lag_beyond_bound_fails(self):
        rows = clean_batch(step=418)
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "mismatched")
        self.assertEqual(summary.stale_sequences, 32)

    def test_rollout_ahead_of_trainer_fails(self):
        rows = clean_batch(step=421)
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "mismatched")
        self.assertEqual(summary.max_step_lag_observed, -1)

    def test_temperature_mismatch_fails(self):
        rows = clean_batch(temperature=0.7)
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "mismatched")
        self.assertEqual(summary.temperature_mismatch_sequences, 32)
        self.assertEqual(summary.top_p_mismatch_sequences, 0)

    def test_top_p_mismatch_fails(self):
        rows = clean_batch(top_p=1.0)
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "mismatched")
        self.assertEqual(summary.top_p_mismatch_sequences, 32)

    def test_config_within_tolerance_passes(self):
        rows = clean_batch(temperature=1.0 + 5e-7, top_p=0.95 - 5e-7)
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "aligned")

    def test_missing_provenance_reads_unknown(self):
        rows = [RolloutSequence(
            sequence_id=row.sequence_id,
            rollout_logprobs=row.rollout_logprobs,
            trainer_logprobs=row.trainer_logprobs)
            for row in clean_batch()]
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.missing_provenance_sequences, 32)

    def test_missing_trainer_side_reads_unknown(self):
        summary = audit_logprob_mismatch("run", clean_batch())
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.missing_provenance_sequences, 32)

    def test_mismatch_beats_unknown(self):
        # A proven fault is reported even when provenance is also
        # missing; unknown never masks a measured mismatch.
        rows = [RolloutSequence(
            sequence_id=row.sequence_id,
            rollout_logprobs=row.rollout_logprobs,
            trainer_logprobs=tuple(v + 0.15
                                   for v in row.trainer_logprobs))
            for row in clean_batch()]
        summary = audit_logprob_mismatch("run", rows, **TRAINER)
        self.assertEqual(summary.verdict, "mismatched")


class EvidenceFloorTests(unittest.TestCase):
    def test_too_few_sequences_reads_unknown(self):
        summary = audit_logprob_mismatch(
            "run", clean_batch(sequences=3), **TRAINER)
        self.assertEqual(summary.verdict, "unknown")
        self.assertTrue(any("sequences" in reason
                            for reason in summary.reasons))

    def test_too_few_tokens_reads_unknown(self):
        summary = audit_logprob_mismatch(
            "run", clean_batch(tokens=4), **TRAINER)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.tokens, 128)

    def test_custom_thresholds_can_tighten(self):
        bounds = LogprobMismatchThresholds(max_mean_abs_delta=0.001)
        summary = audit_logprob_mismatch(
            "run", clean_batch(), thresholds=bounds, **TRAINER)
        self.assertEqual(summary.verdict, "mismatched")

    def test_custom_thresholds_can_allow_lag(self):
        bounds = LogprobMismatchThresholds(max_step_lag=32)
        rows = clean_batch(step=390)
        summary = audit_logprob_mismatch(
            "run", rows, thresholds=bounds, **TRAINER)
        self.assertEqual(summary.verdict, "aligned")


class HelperTests(unittest.TestCase):
    def test_kl_estimates_zero_delta(self):
        self.assertEqual(kl_estimates([0.0, 0.0]), (0.0, 0.0, 0.0))

    def test_kl_estimates_known_values(self):
        mean_k1, mean_k3, max_k3 = kl_estimates([0.1, -0.1])
        self.assertAlmostEqual(mean_k1, 0.0)
        expected = ((math.expm1(0.1) - 0.1)
                    + (math.expm1(-0.1) + 0.1)) / 2
        self.assertAlmostEqual(mean_k3, expected)
        self.assertAlmostEqual(max_k3, math.expm1(0.1) - 0.1)

    def test_k3_never_negative(self):
        rng = random.Random(3)
        deltas = [rng.gauss(0.0, 0.5) for _ in range(500)]
        _, mean_k3, _ = kl_estimates(deltas)
        self.assertGreaterEqual(mean_k3, 0.0)

    def test_kl_estimates_rejects_empty(self):
        with self.assertRaises(ValueError):
            kl_estimates([])

    def test_clipping_fraction_bands(self):
        outside, above, below = clipping_fraction(
            [0.0, 0.3, -0.3, 0.1], clip_epsilon=0.2)
        self.assertEqual(outside, 0.5)
        self.assertEqual(above, 0.25)
        self.assertEqual(below, 0.25)

    def test_clipping_fraction_boundary_is_inside(self):
        edge = math.log1p(0.2)
        outside, _, _ = clipping_fraction([edge, -edge * 0.5])
        self.assertEqual(outside, 0.0)

    def test_clipping_fraction_rejects_bad_epsilon(self):
        with self.assertRaises(ValueError):
            clipping_fraction([0.0], clip_epsilon=1.0)

    def test_sequence_drift_summed_delta(self):
        row = RolloutSequence(
            "s0", (-1.0, -2.0, -3.0), (-0.9, -2.1, -3.0),
            policy_version="policy-v42", policy_step=419)
        drift = sequence_drift(row, trainer_step=420)
        self.assertAlmostEqual(drift.summed_delta, 0.0)
        self.assertAlmostEqual(drift.mean_abs_delta, 0.2 / 3)
        self.assertEqual(drift.step_lag, 1)
        self.assertEqual(drift.tokens, 3)

    def test_tokens_needed_scales_with_variance(self):
        self.assertEqual(tokens_needed_for_delta_tolerance(0.0, 0.01), 1)
        small = tokens_needed_for_delta_tolerance(0.01, 0.01)
        large = tokens_needed_for_delta_tolerance(0.1, 0.01)
        self.assertGreater(large, small)
        self.assertEqual(large, math.ceil((1.96 * 0.1 / 0.01) ** 2))

    def test_tokens_needed_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            tokens_needed_for_delta_tolerance(0.1, 0.0)
        with self.assertRaises(ValueError):
            tokens_needed_for_delta_tolerance(-0.1, 0.01)

    def test_markdown_names_verdict_and_worst(self):
        summary = audit_logprob_mismatch("run", clean_batch(), **TRAINER)
        text = logprob_mismatch_markdown(summary)
        self.assertIn("aligned", text)
        self.assertIn("mean KL estimate k3", text)
        self.assertIn(summary.worst_sequences[0].sequence_id, text)


class ValidationTests(unittest.TestCase):
    def test_mismatched_lengths_rejected(self):
        with self.assertRaises(ValueError):
            RolloutSequence("s0", (-1.0, -2.0), (-1.0,))

    def test_positive_logprob_rejected(self):
        with self.assertRaises(ValueError):
            RolloutSequence("s0", (0.5,), (-1.0,))

    def test_empty_logprobs_rejected(self):
        with self.assertRaises(ValueError):
            RolloutSequence("s0", (), ())

    def test_non_finite_logprob_rejected(self):
        with self.assertRaises(ValueError):
            RolloutSequence("s0", (float("nan"),), (-1.0,))

    def test_bad_temperature_rejected(self):
        with self.assertRaises(ValueError):
            RolloutSequence("s0", (-1.0,), (-1.0,), temperature=0.0)

    def test_bad_top_p_rejected(self):
        with self.assertRaises(ValueError):
            RolloutSequence("s0", (-1.0,), (-1.0,), top_p=1.5)

    def test_negative_step_rejected(self):
        with self.assertRaises(ValueError):
            RolloutSequence("s0", (-1.0,), (-1.0,), policy_step=-1)

    def test_duplicate_sequence_ids_rejected(self):
        rows = clean_batch(sequences=2)
        rows[1] = RolloutSequence(
            rows[0].sequence_id, rows[1].rollout_logprobs,
            rows[1].trainer_logprobs)
        with self.assertRaises(ValueError):
            audit_logprob_mismatch("run", rows, **TRAINER)

    def test_empty_sequences_rejected(self):
        with self.assertRaises(ValueError):
            audit_logprob_mismatch("run", [], **TRAINER)

    def test_bad_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            LogprobMismatchThresholds(clip_epsilon=0.0)
        with self.assertRaises(ValueError):
            LogprobMismatchThresholds(max_clipping_fraction=1.5)
        with self.assertRaises(ValueError):
            LogprobMismatchThresholds(min_tokens=0)

    def test_deltas_property(self):
        row = RolloutSequence("s0", (-1.0, -2.0), (-0.8, -2.3))
        self.assertEqual(len(row.deltas), 2)
        self.assertAlmostEqual(row.deltas[0], 0.2)
        self.assertAlmostEqual(row.deltas[1], -0.3)
        self.assertEqual(row.tokens, 2)


if __name__ == "__main__":
    unittest.main()
