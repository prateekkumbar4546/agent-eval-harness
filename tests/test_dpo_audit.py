import math
import unittest
from dataclasses import replace

from agent_eval import (
    DPOThresholds,
    PreferencePair,
    audit_dpo,
    dpo_markdown,
    implicit_rewards,
    pair_margin,
    preference_loss,
    preference_pairs_needed_for_fault_tolerance,
)

BETA = 0.1


def make_pairs(count=40, beta=BETA, loss_type="sigmoid", gamma=0.0,
               label_smoothing=0.0):
    pairs = []
    for index in range(count):
        chosen_length = 40 + (index * 7) % 30
        rejected_length = 40 + (index * 11) % 30
        pair = PreferencePair(
            f"pair-{index}", f"prompt-{index}",
            chosen_policy_logp=-0.50 * chosen_length + (index % 5),
            rejected_policy_logp=-0.62 * rejected_length,
            chosen_reference_logp=-0.55 * chosen_length,
            rejected_reference_logp=-0.58 * rejected_length,
            chosen_length_tokens=chosen_length,
            rejected_length_tokens=rejected_length,
            chosen_hash=f"chosen-{index}",
            rejected_hash=f"rejected-{index}")
        margin = pair_margin(pair, beta, loss_type, gamma)
        updates = {
            "recorded_margin": margin,
            "recorded_loss": preference_loss(margin, label_smoothing),
        }
        if loss_type == "sigmoid":
            chosen_reward, rejected_reward = implicit_rewards(pair, beta)
            updates["recorded_chosen_reward"] = chosen_reward
            updates["recorded_rejected_reward"] = rejected_reward
        pairs.append(replace(pair, **updates))
    return pairs


class TestDPOAudit(unittest.TestCase):
    def test_clean_sigmoid_pairs_read_sound(self):
        summary = audit_dpo("run", make_pairs(), beta=BETA)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.informative_pairs, 40)
        self.assertEqual(summary.margin_accuracy, 1.0)
        self.assertEqual(summary.margin_mismatches, 0)

    def test_clean_simpo_pairs_read_sound(self):
        pairs = make_pairs(loss_type="simpo", beta=2.0, gamma=0.5)
        summary = audit_dpo(
            "run", pairs, beta=2.0, loss_type="simpo", gamma=0.5)
        self.assertEqual(summary.verdict, "sound")
        self.assertIsNone(summary.chosen_reward_negative_fraction)

    def test_label_smoothing_loss_recomputed(self):
        pairs = make_pairs(label_smoothing=0.1)
        summary = audit_dpo(
            "run", pairs, beta=BETA, label_smoothing=0.1)
        self.assertEqual(summary.verdict, "sound")
        unsmoothed = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(unsmoothed.verdict, "unsound")
        self.assertEqual(unsmoothed.loss_mismatches, 40)

    def test_wrong_beta_margins_read_unsound(self):
        pairs = make_pairs(beta=0.3)
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.margin_mismatches, 40)
        self.assertGreater(summary.max_margin_error, 0.1)

    def test_sum_logps_under_simpo_claim_read_unsound(self):
        # Margins recorded from sum log probabilities, with no length
        # normalisation, under a declared simpo recipe.
        pairs = []
        for pair in make_pairs(loss_type="simpo", beta=2.0, gamma=0.5):
            raw = 2.0 * (pair.chosen_policy_logp
                         - pair.rejected_policy_logp) - 0.5
            pairs.append(replace(pair, recorded_margin=raw))
        summary = audit_dpo(
            "run", pairs, beta=2.0, loss_type="simpo", gamma=0.5)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.margin_mismatches, 40)

    def test_swapped_columns_keep_stale_margin(self):
        pairs = make_pairs()
        first = pairs[0]
        pairs[0] = replace(
            first,
            chosen_policy_logp=first.rejected_policy_logp,
            rejected_policy_logp=first.chosen_policy_logp,
            chosen_reference_logp=first.rejected_reference_logp,
            rejected_reference_logp=first.chosen_reference_logp)
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.margin_mismatches, 1)
        self.assertEqual(summary.worst_pairs[0].pair_id, "pair-0")

    def test_stale_loss_reads_unsound(self):
        pairs = make_pairs()
        pairs[3] = replace(pairs[3], recorded_loss=0.01)
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.loss_mismatches, 1)

    def test_stale_reward_reads_unsound(self):
        pairs = make_pairs()
        pairs[3] = replace(
            pairs[3],
            recorded_chosen_reward=pairs[3].recorded_chosen_reward + 1.0)
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.reward_mismatches, 1)

    def test_positive_logp_is_a_fault(self):
        pairs = make_pairs()
        pairs[0] = replace(pairs[0], chosen_policy_logp=2.0)
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.invalid_logps, 1)

    def test_identical_pair_with_differing_logps_is_a_fault(self):
        pairs = make_pairs()
        pairs[0] = replace(pairs[0], rejected_hash=pairs[0].chosen_hash)
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.identical_pairs, 1)
        self.assertEqual(summary.identical_logp_conflicts, 1)
        self.assertEqual(summary.informative_pairs, 39)

    def test_identical_pair_with_equal_logps_is_not_a_fault(self):
        pairs = make_pairs()
        first = pairs[0]
        pairs[0] = replace(
            first, rejected_hash=first.chosen_hash,
            rejected_policy_logp=first.chosen_policy_logp,
            rejected_reference_logp=first.chosen_reference_logp,
            recorded_margin=0.0,
            recorded_loss=preference_loss(0.0),
            recorded_rejected_reward=first.recorded_chosen_reward)
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.identical_pairs, 1)

    def test_reversed_duplicate_is_a_label_conflict(self):
        pairs = make_pairs()
        first = pairs[0]
        pairs.append(replace(
            first, pair_id="pair-reversed",
            chosen_hash=first.rejected_hash,
            rejected_hash=first.chosen_hash))
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.label_conflicts, 1)

    def test_exact_duplicate_reported_not_gated(self):
        pairs = make_pairs()
        pairs.append(replace(pairs[0], pair_id="pair-duplicate"))
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.duplicate_pairs, 1)

    def test_no_beta_reads_unknown(self):
        summary = audit_dpo("run", make_pairs())
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.margin_accuracy)

    def test_missing_reference_logps_read_unknown(self):
        pairs = [replace(pair, chosen_reference_logp=None,
                         rejected_reference_logp=None)
                 for pair in make_pairs()]
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.missing_reference_logps, 40)
        self.assertEqual(summary.informative_pairs, 0)

    def test_missing_lengths_under_simpo_read_unknown(self):
        pairs = [replace(pair, chosen_length_tokens=None,
                         rejected_length_tokens=None)
                 for pair in make_pairs(loss_type="simpo", beta=2.0)]
        summary = audit_dpo(
            "run", pairs, beta=2.0, loss_type="simpo")
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.missing_lengths, 40)

    def test_missing_recorded_reads_unknown_unless_scoped_out(self):
        pairs = [replace(pair, recorded_margin=None, recorded_loss=None)
                 for pair in make_pairs()]
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "unknown")
        scoped = audit_dpo(
            "run", pairs, beta=BETA, require_recorded=False)
        self.assertEqual(scoped.verdict, "sound")

    def test_thin_evidence_reads_unknown(self):
        summary = audit_dpo("run", make_pairs(8), beta=BETA)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.informative_pairs, 8)

    def test_proven_fault_reads_unsound_below_the_floor(self):
        pairs = make_pairs(4)
        pairs[0] = replace(pairs[0], recorded_margin=99.0)
        summary = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(summary.verdict, "unsound")

    def test_margin_accuracy_gated_only_when_claimed(self):
        pairs = make_pairs()
        for index in range(20):
            pair = pairs[index]
            swapped = replace(
                pair,
                chosen_policy_logp=pair.rejected_policy_logp,
                rejected_policy_logp=pair.chosen_policy_logp,
                chosen_reference_logp=pair.rejected_reference_logp,
                rejected_reference_logp=pair.chosen_reference_logp,
                chosen_hash=pair.rejected_hash,
                rejected_hash=pair.chosen_hash)
            margin = pair_margin(swapped, BETA)
            chosen_reward, rejected_reward = implicit_rewards(
                swapped, BETA)
            pairs[index] = replace(
                swapped, recorded_margin=margin,
                recorded_loss=preference_loss(margin),
                recorded_chosen_reward=chosen_reward,
                recorded_rejected_reward=rejected_reward)
        unclaimed = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(unclaimed.verdict, "sound")
        self.assertEqual(unclaimed.margin_accuracy, 0.5)
        claimed = audit_dpo(
            "run", pairs, beta=BETA,
            thresholds=DPOThresholds(min_margin_accuracy=0.8))
        self.assertEqual(claimed.verdict, "unsound")

    def test_chosen_reward_negative_fraction_gated_when_claimed(self):
        pairs = []
        for index in range(40):
            pair = PreferencePair(
                f"pair-{index}", f"prompt-{index}",
                chosen_policy_logp=-30.0, rejected_policy_logp=-40.0,
                chosen_reference_logp=-25.0,
                rejected_reference_logp=-25.0,
                chosen_length_tokens=50, rejected_length_tokens=50,
                chosen_hash=f"chosen-{index}",
                rejected_hash=f"rejected-{index}")
            margin = pair_margin(pair, BETA)
            chosen_reward, rejected_reward = implicit_rewards(pair, BETA)
            pairs.append(replace(
                pair, recorded_margin=margin,
                recorded_loss=preference_loss(margin),
                recorded_chosen_reward=chosen_reward,
                recorded_rejected_reward=rejected_reward))
        unclaimed = audit_dpo("run", pairs, beta=BETA)
        self.assertEqual(unclaimed.verdict, "sound")
        self.assertEqual(
            unclaimed.chosen_reward_negative_fraction, 1.0)
        claimed = audit_dpo(
            "run", pairs, beta=BETA,
            thresholds=DPOThresholds(
                max_chosen_reward_negative_fraction=0.5))
        self.assertEqual(claimed.verdict, "unsound")

    def test_length_correlation_reported(self):
        summary = audit_dpo("run", make_pairs(), beta=BETA)
        self.assertIsNotNone(summary.length_margin_correlation)
        self.assertIsNotNone(summary.chosen_longer_fraction)

    def test_preference_loss_values(self):
        self.assertAlmostEqual(preference_loss(0.0), math.log(2))
        self.assertAlmostEqual(
            preference_loss(0.0, label_smoothing=0.1), math.log(2))
        self.assertLess(preference_loss(5.0), 0.01)
        self.assertGreater(
            preference_loss(50.0, label_smoothing=0.1), 4.0)
        self.assertAlmostEqual(preference_loss(-50.0), 50.0, places=6)

    def test_margin_helpers(self):
        pair = make_pairs(1)[0]
        chosen, rejected = implicit_rewards(pair, BETA)
        self.assertAlmostEqual(
            pair_margin(pair, BETA), chosen - rejected)
        with self.assertRaises(ValueError):
            pair_margin(replace(pair, chosen_reference_logp=None), BETA)
        with self.assertRaises(ValueError):
            pair_margin(pair, BETA, loss_type="simpo", gamma=-1.0)

    def test_pairs_needed_helper(self):
        self.assertEqual(
            preference_pairs_needed_for_fault_tolerance(0.05), 59)
        with self.assertRaises(ValueError):
            preference_pairs_needed_for_fault_tolerance(1.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            PreferencePair("", "prompt", -1.0, -2.0)
        with self.assertRaises(ValueError):
            PreferencePair("pair", "prompt", float("nan"), -2.0)
        with self.assertRaises(ValueError):
            PreferencePair(
                "pair", "prompt", -1.0, -2.0, chosen_length_tokens=0)
        with self.assertRaises(ValueError):
            DPOThresholds(min_margin_accuracy=1.5)
        with self.assertRaises(ValueError):
            audit_dpo("run", [], beta=BETA)
        with self.assertRaises(ValueError):
            audit_dpo("run", make_pairs(2), beta=0.0)
        with self.assertRaises(ValueError):
            audit_dpo("run", make_pairs(2), beta=BETA, gamma=0.5)
        with self.assertRaises(ValueError):
            audit_dpo(
                "run", make_pairs(2), beta=BETA, label_smoothing=0.5)
        pairs = make_pairs(2)
        pairs[1] = replace(pairs[1], pair_id=pairs[0].pair_id)
        with self.assertRaises(ValueError):
            audit_dpo("run", pairs, beta=BETA)

    def test_markdown(self):
        text = dpo_markdown(audit_dpo("run", make_pairs(), beta=BETA))
        self.assertIn("## DPO audit: run", text)
        self.assertIn("**sound**", text)
        self.assertIn("| margin accuracy | 1.0000 |", text)


if __name__ == "__main__":
    unittest.main()
