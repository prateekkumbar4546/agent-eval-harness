import unittest
from fractions import Fraction

from agent_eval.loss_reduction_audit import (
    POLICIES,
    LossBatch,
    LossReductionThresholds,
    LossSequence,
    audit_loss_reduction,
    expected_reduced_loss,
    loss_reduction_markdown,
    policy_weights,
    weight_skew,
)


def batches(lengths, batch_size=8, pad_to=None, mean_loss=2.0):
    sequences = [
        LossSequence(
            sequence_id=f"s{index}",
            supervised_tokens=length,
            token_loss_sum=length * mean_loss,
            padded_tokens=pad_to,
            slice="short" if length <= 16 else "long")
        for index, length in enumerate(lengths)]
    return tuple(
        LossBatch(batch_id=f"micro-{start // batch_size}",
                  sequences=tuple(sequences[start:start + batch_size]))
        for start in range(0, len(sequences), batch_size))


MIXED = batches([8, 12, 16, 128, 192, 256] * 4 + [8, 256] * 4)


class ValidationTests(unittest.TestCase):
    def test_sequence_rejects_zero_tokens(self):
        with self.assertRaises(ValueError):
            LossSequence("s", 0, 1.0)

    def test_sequence_rejects_negative_loss(self):
        with self.assertRaises(ValueError):
            LossSequence("s", 4, -1.0)

    def test_sequence_rejects_bool_tokens(self):
        with self.assertRaises(ValueError):
            LossSequence("s", True, 1.0)

    def test_sequence_rejects_padding_below_supervised(self):
        with self.assertRaises(ValueError):
            LossSequence("s", 16, 1.0, padded_tokens=8)

    def test_sequence_loss_accepts_fraction_and_string(self):
        row = LossSequence("s", 4, "3/2")
        self.assertEqual(row.token_loss_sum, Fraction(3, 2))
        row = LossSequence("s", 4, Fraction(5, 4))
        self.assertEqual(row.token_loss_sum, Fraction(5, 4))

    def test_batch_rejects_empty_and_duplicate_ids(self):
        with self.assertRaises(ValueError):
            LossBatch("b", ())
        row = LossSequence("s", 4, 1.0)
        with self.assertRaises(ValueError):
            LossBatch("b", (row, row))

    def test_thresholds_reject_bad_values(self):
        with self.assertRaises(ValueError):
            LossReductionThresholds(max_weight_tv=-0.1)
        with self.assertRaises(ValueError):
            LossReductionThresholds(max_token_weight_ratio=0.5)
        with self.assertRaises(ValueError):
            LossReductionThresholds(min_sequences=0)

    def test_audit_rejects_bad_objective_and_policy(self):
        with self.assertRaises(ValueError):
            audit_loss_reduction("run", MIXED, objective="example")
        with self.assertRaises(ValueError):
            audit_loss_reduction("run", MIXED, policy="mean")
        with self.assertRaises(ValueError):
            audit_loss_reduction("run", ())

    def test_policies_are_the_five_known_reductions(self):
        self.assertEqual(len(POLICIES), 5)
        self.assertIn("microbatch_mean", POLICIES)


class WeightTests(unittest.TestCase):
    def test_token_mean_weights_are_exact_and_uniform_per_token(self):
        weights = policy_weights(MIXED, "token_mean", "token")
        total = sum(w.supervised_tokens for w in weights)
        for weight in weights:
            self.assertEqual(weight.token_weight, Fraction(1, total))
            self.assertEqual(weight.token_weight_ratio, Fraction(1))
        self.assertEqual(
            sum((w.sequence_weight for w in weights), Fraction(0)),
            Fraction(1))

    def test_sequence_mean_gives_each_sequence_equal_weight(self):
        weights = policy_weights(MIXED, "sequence_mean", "sequence")
        for weight in weights:
            self.assertEqual(
                weight.sequence_weight, Fraction(1, len(weights)))

    def test_short_token_outweighs_long_under_sequence_mean(self):
        weights = policy_weights(MIXED, "sequence_mean", "token")
        by_length = {w.supervised_tokens: w.token_weight
                     for w in weights}
        self.assertEqual(by_length[8] / by_length[256], Fraction(32))

    def test_weight_skew_is_zero_for_matching_policy(self):
        weights = policy_weights(MIXED, "token_mean", "token")
        self.assertEqual(weight_skew(weights), Fraction(0))

    def test_weight_skew_ignores_pure_scale(self):
        weights = policy_weights(MIXED, "sequence_sum_mean", "token")
        self.assertEqual(weight_skew(weights), Fraction(0))

    def test_expected_loss_exact_for_constant_mean(self):
        # Every token loses 2.0, so normalised reductions return 2.
        self.assertEqual(
            expected_reduced_loss(MIXED, "token_mean"), Fraction(2))
        self.assertEqual(
            expected_reduced_loss(MIXED, "sequence_mean"), Fraction(2))
        self.assertEqual(
            expected_reduced_loss(MIXED, "microbatch_mean"), Fraction(2))

    def test_expected_loss_sequence_sum_scales_by_mean_length(self):
        lengths = [w.supervised_tokens
                   for w in policy_weights(MIXED, "token_mean")]
        mean_length = Fraction(sum(lengths), len(lengths))
        self.assertEqual(
            expected_reduced_loss(MIXED, "sequence_sum_mean"),
            2 * mean_length)

    def test_padded_weights_need_padded_counts(self):
        with self.assertRaises(ValueError):
            policy_weights(MIXED, "padded_token_mean")
        self.assertIsNone(expected_reduced_loss(MIXED,
                                                "padded_token_mean"))


class AuditTests(unittest.TestCase):
    def test_token_mean_unbiased_for_token_objective(self):
        summary = audit_loss_reduction("run", MIXED)
        self.assertEqual(summary.verdict, "unbiased")
        self.assertEqual(summary.weight_tv, 0.0)
        self.assertEqual(summary.gradient_scale, 1.0)

    def test_sequence_mean_biased_for_token_objective(self):
        summary = audit_loss_reduction(
            "run", MIXED, policy="sequence_mean")
        self.assertEqual(summary.verdict, "biased")
        self.assertGreater(summary.weight_tv, 0.4)
        self.assertEqual(summary.token_weight_ratio, 32.0)
        short = next(s for s in summary.slices if s.slice == "short")
        self.assertGreater(short.share_ratio, 5.0)

    def test_sequence_mean_unbiased_when_declared(self):
        summary = audit_loss_reduction(
            "run", MIXED, objective="sequence",
            policy="sequence_mean")
        self.assertEqual(summary.verdict, "unbiased")

    def test_token_mean_biased_for_sequence_objective(self):
        summary = audit_loss_reduction(
            "run", MIXED, objective="sequence", policy="token_mean")
        self.assertEqual(summary.verdict, "biased")

    def test_microbatch_mean_biased_over_uneven_microbatches(self):
        rows = batches([256] * 8 + [12] * 24)
        summary = audit_loss_reduction(
            "run", rows, policy="microbatch_mean")
        self.assertEqual(summary.verdict, "biased")
        self.assertGreater(summary.weight_tv, 0.6)

    def test_microbatch_mean_matches_token_mean_when_even(self):
        # Same supervised total in every microbatch: no skew.
        rows = batches([8, 256] * 16, batch_size=2)
        summary = audit_loss_reduction(
            "run", rows, policy="microbatch_mean")
        self.assertEqual(summary.verdict, "unbiased")

    def test_padded_mean_biased_on_scale_alone(self):
        rows = batches([8, 256] * 16, pad_to=256)
        summary = audit_loss_reduction(
            "run", rows, policy="padded_token_mean")
        self.assertEqual(summary.verdict, "biased")
        self.assertEqual(summary.weight_tv, 0.0)
        self.assertLess(summary.gradient_scale, 0.6)

    def test_padded_without_counts_reads_unknown(self):
        summary = audit_loss_reduction(
            "run", MIXED, policy="padded_token_mean")
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.weights, ())

    def test_sequence_sum_mean_biased_on_scale(self):
        summary = audit_loss_reduction(
            "run", MIXED, policy="sequence_sum_mean")
        self.assertEqual(summary.verdict, "biased")
        self.assertGreater(summary.gradient_scale, 50.0)

    def test_reported_loss_matching_claimed_policy(self):
        rows = batches([8, 256] * 16)
        # Vary the mean loss by length so policies separate.
        varied = tuple(
            LossBatch(batch.batch_id, tuple(
                LossSequence(
                    s.sequence_id, s.supervised_tokens,
                    s.supervised_tokens
                    * (1.0 if s.supervised_tokens <= 16 else 3.0),
                    slice=s.slice)
                for s in batch.sequences))
            for batch in rows)
        reported = float(expected_reduced_loss(varied, "token_mean"))
        summary = audit_loss_reduction(
            "run", varied, reported_loss=reported)
        self.assertEqual(summary.verdict, "unbiased")
        self.assertIn("token_mean", summary.matching_policies)

    def test_reported_loss_matching_other_policy_is_biased(self):
        rows = batches([8, 256] * 16)
        varied = tuple(
            LossBatch(batch.batch_id, tuple(
                LossSequence(
                    s.sequence_id, s.supervised_tokens,
                    s.supervised_tokens
                    * (1.0 if s.supervised_tokens <= 16 else 3.0),
                    slice=s.slice)
                for s in batch.sequences))
            for batch in rows)
        reported = float(expected_reduced_loss(varied, "sequence_mean"))
        summary = audit_loss_reduction(
            "run", varied, policy="token_mean", reported_loss=reported)
        self.assertEqual(summary.verdict, "biased")
        self.assertEqual(summary.matching_policies, ("sequence_mean",))

    def test_reported_loss_matching_nothing_reads_unknown(self):
        summary = audit_loss_reduction(
            "run", MIXED, reported_loss=99.0)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.matching_policies, ())

    def test_thin_evidence_reads_unknown(self):
        summary = audit_loss_reduction("run", batches([8, 256, 12]))
        self.assertEqual(summary.verdict, "unknown")

    def test_equal_lengths_read_unknown(self):
        summary = audit_loss_reduction(
            "run", batches([64] * 16),
            reported_loss=float(
                expected_reduced_loss(batches([64] * 16), "token_mean")))
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.distinct_lengths, 1)

    def test_looser_thresholds_can_pass_mild_skew(self):
        rows = batches([100, 110] * 16)
        strict = audit_loss_reduction(
            "run", rows, policy="sequence_mean")
        loose = audit_loss_reduction(
            "run", rows, policy="sequence_mean",
            thresholds=LossReductionThresholds(
                max_weight_tv=0.05, max_token_weight_ratio=1.2))
        self.assertEqual(strict.verdict, "biased")
        self.assertEqual(loose.verdict, "unbiased")

    def test_markdown_names_verdict_and_slices(self):
        summary = audit_loss_reduction(
            "run", MIXED, policy="sequence_mean")
        text = loss_reduction_markdown(summary)
        self.assertIn("biased", text)
        self.assertIn("short", text)
        self.assertNotIn("\u2014", text)


if __name__ == "__main__":
    unittest.main()
