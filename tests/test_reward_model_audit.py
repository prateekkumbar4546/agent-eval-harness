import math
import random
import unittest
from dataclasses import replace

from agent_eval import (
    RewardModelThresholds,
    RewardPair,
    audit_reward_model,
    calibration_error,
    shown_margin,
    reward_markdown,
    reward_pair_loss,
    reward_pairs_needed_for_fault_tolerance,
    win_probability,
    winner_margin,
)

TEMPERATURE = 1.0


def recorded(pair, temperature=TEMPERATURE, loss_type="bradley_terry"):
    return replace(
        pair,
        recorded_margin=shown_margin(pair),
        recorded_probability=win_probability(pair, temperature),
        recorded_loss=reward_pair_loss(pair, temperature, loss_type),
        recorded_correct=winner_margin(pair) > 0)


def clean_pairs(count=40, seed=0):
    rng = random.Random(seed)
    pairs = []
    for i in range(count):
        first_score = rng.gauss(0.0, 1.0)
        second_score = rng.gauss(0.0, 1.0)
        probability = 1.0 / (1.0 + math.exp(
            -(first_score - second_score)))
        winner = "first" if rng.random() < probability else "second"
        pairs.append(recorded(RewardPair(
            f"pair-{i}", f"prompt-{i}", f"c-{i}-a", f"c-{i}-b",
            first_score=first_score, second_score=second_score,
            winner=winner,
            first_length_tokens=rng.randint(40, 200),
            second_length_tokens=rng.randint(40, 200))))
    # Keep both shown sides labelled so the clean verdict does not
    # hinge on the draw.
    if all(pair.winner == "first" for pair in pairs):
        pairs[0] = recorded(replace(pairs[0], winner="second"))
    if all(pair.winner == "second" for pair in pairs):
        pairs[0] = recorded(replace(pairs[0], winner="first"))
    return pairs


def audit(pairs, **overrides):
    recipe = {"temperature": TEMPERATURE}
    recipe.update(overrides)
    return audit_reward_model("run", pairs, **recipe)


class HelperTest(unittest.TestCase):
    def test_margin_and_winner_margin(self):
        pair = RewardPair("p", "q", "a", "b", 1.5, 0.5, "second")
        self.assertEqual(shown_margin(pair), 1.0)
        self.assertEqual(winner_margin(pair), -1.0)

    def test_win_probability_at_zero_margin(self):
        pair = RewardPair("p", "q", "a", "b", 2.0, 2.0, "first")
        self.assertEqual(win_probability(pair), 0.5)

    def test_win_probability_temperature_scales_margin(self):
        pair = RewardPair("p", "q", "a", "b", 2.0, 0.0, "first")
        self.assertAlmostEqual(
            win_probability(pair, 2.0), 1.0 / (1.0 + math.exp(-1.0)))

    def test_bradley_terry_loss_at_zero_margin(self):
        pair = RewardPair("p", "q", "a", "b", 1.0, 1.0, "first")
        self.assertAlmostEqual(reward_pair_loss(pair), math.log(2.0))

    def test_hinge_loss(self):
        pair = RewardPair("p", "q", "a", "b", 0.25, 0.0, "first")
        self.assertEqual(
            reward_pair_loss(pair, loss_type="hinge", hinge_margin=1.0),
            0.75)
        pair = RewardPair("p", "q", "a", "b", 3.0, 0.0, "first")
        self.assertEqual(
            reward_pair_loss(pair, loss_type="hinge", hinge_margin=1.0),
            0.0)

    def test_extreme_margin_loss_stays_finite(self):
        pair = RewardPair("p", "q", "a", "b", -500.0, 500.0, "first")
        self.assertAlmostEqual(reward_pair_loss(pair), 1000.0)
        pair = RewardPair("p", "q", "a", "b", 500.0, -500.0, "first")
        self.assertAlmostEqual(reward_pair_loss(pair), 0.0)

    def test_calibration_error_perfect_and_wrong(self):
        pairs = [
            RewardPair(f"p{i}", "q", f"a{i}", f"b{i}",
                       10.0, -10.0, "first")
            for i in range(10)]
        self.assertLess(calibration_error(pairs), 0.001)
        pairs = [replace(pair, winner="second") for pair in pairs]
        self.assertGreater(calibration_error(pairs), 0.999)

    def test_pairs_needed_for_fault_tolerance(self):
        self.assertEqual(
            reward_pairs_needed_for_fault_tolerance(0.05), 59)
        with self.assertRaises(ValueError):
            reward_pairs_needed_for_fault_tolerance(1.0)

    def test_bad_recipe_raises(self):
        pair = RewardPair("p", "q", "a", "b", 1.0, 0.0, "first")
        with self.assertRaises(ValueError):
            win_probability(pair, 0.0)
        with self.assertRaises(ValueError):
            reward_pair_loss(pair, loss_type="squared")
        with self.assertRaises(ValueError):
            calibration_error([], 1.0)


class AuditRewardModelTest(unittest.TestCase):
    def test_clean_pairs_sound(self):
        summary = audit(clean_pairs())
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.pairs, 40)
        self.assertEqual(summary.loss_mismatches, 0)
        self.assertEqual(summary.probability_mismatches, 0)
        self.assertGreater(summary.first_wins, 0)
        self.assertGreater(summary.second_wins, 0)

    def test_hinge_recipe_sound(self):
        pairs = [recorded(pair, loss_type="hinge")
                 for pair in clean_pairs()]
        summary = audit(pairs, loss_type="hinge")
        self.assertEqual(summary.verdict, "sound")

    def test_wrong_temperature_unsound(self):
        pairs = [recorded(pair, temperature=0.5)
                 for pair in clean_pairs()]
        summary = audit(pairs)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.loss_mismatches, 40)
        self.assertEqual(summary.probability_mismatches, 40)

    def test_swapped_score_columns_unsound(self):
        pairs = [
            replace(pair, first_score=pair.second_score,
                    second_score=pair.first_score)
            for pair in clean_pairs()]
        summary = audit(pairs)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.margin_mismatches, 40)

    def test_winner_probability_under_first_shown_claim_unsound(self):
        pairs = [
            replace(pair, recorded_probability=1.0 / (
                1.0 + math.exp(-winner_margin(pair))))
            for pair in clean_pairs()]
        summary = audit(pairs)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.probability_mismatches, 0)
        self.assertEqual(summary.loss_mismatches, 0)

    def test_margin_sign_flip_unsound(self):
        pairs = clean_pairs()
        pairs[0] = replace(
            pairs[0], recorded_margin=-pairs[0].recorded_margin)
        summary = audit(pairs)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.margin_mismatches, 1)
        self.assertEqual(summary.worst_pairs[0].pair_id, "pair-0")

    def test_correct_flag_flip_unsound(self):
        pairs = clean_pairs()
        pairs[0] = replace(
            pairs[0], recorded_correct=not pairs[0].recorded_correct)
        summary = audit(pairs)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.correct_mismatches, 1)

    def test_near_miss_within_tolerance_passes(self):
        pairs = clean_pairs()
        pairs[0] = replace(
            pairs[0],
            recorded_loss=pairs[0].recorded_loss + 0.0005)
        self.assertEqual(audit(pairs).verdict, "sound")
        pairs[0] = replace(
            pairs[0],
            recorded_loss=pairs[0].recorded_loss + 0.01)
        self.assertEqual(audit(pairs).verdict, "unsound")

    def test_reused_completion_same_score_sound(self):
        pairs = clean_pairs()
        extra = recorded(RewardPair(
            "pair-extra", "prompt-0", "c-0-a", "c-0-c",
            first_score=pairs[0].first_score, second_score=0.0,
            winner="first",
            first_length_tokens=pairs[0].first_length_tokens,
            second_length_tokens=100))
        summary = audit(pairs + [extra])
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.completions, 81)

    def test_reused_completion_different_score_unsound(self):
        pairs = clean_pairs()
        extra = recorded(RewardPair(
            "pair-extra", "prompt-0", "c-0-a", "c-0-c",
            first_score=pairs[0].first_score + 1.5, second_score=0.0,
            winner="first",
            first_length_tokens=pairs[0].first_length_tokens,
            second_length_tokens=100))
        summary = audit(pairs + [extra])
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.score_inconsistencies, 1)

    def test_completion_under_two_prompts_unsound(self):
        pairs = clean_pairs()
        extra = recorded(RewardPair(
            "pair-extra", "prompt-other", "c-0-a", "c-0-c",
            first_score=pairs[0].first_score, second_score=0.0,
            winner="first",
            first_length_tokens=pairs[0].first_length_tokens,
            second_length_tokens=100))
        summary = audit(pairs + [extra])
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.score_inconsistencies, 1)

    def test_label_conflict_unsound(self):
        pairs = clean_pairs()
        flipped = recorded(replace(
            pairs[0], pair_id="pair-flipped",
            winner="second" if pairs[0].winner == "first" else "first"))
        summary = audit(pairs + [flipped])
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.label_conflicts, 1)

    def test_duplicate_pair_same_label_counted_not_fault(self):
        pairs = clean_pairs()
        duplicate = replace(pairs[0], pair_id="pair-duplicate")
        summary = audit(pairs + [duplicate])
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.duplicate_pairs, 1)

    def test_identical_completion_both_sides_unsound(self):
        pairs = clean_pairs()
        identical = recorded(RewardPair(
            "pair-identical", "prompt-x", "c-x", "c-x",
            first_score=1.0, second_score=1.0, winner="first"))
        summary = audit(pairs + [identical])
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.identical_pairs, 1)

    def test_invalid_recorded_probability_unsound(self):
        pairs = clean_pairs()
        pairs[0] = replace(pairs[0], recorded_probability=1.5)
        summary = audit(pairs)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.invalid_values, 1)

    def test_negative_recorded_loss_unsound(self):
        pairs = clean_pairs()
        pairs[0] = replace(pairs[0], recorded_loss=-0.5)
        summary = audit(pairs)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreaterEqual(summary.invalid_values, 1)

    def test_thin_pairs_unknown(self):
        summary = audit(clean_pairs()[:8])
        self.assertEqual(summary.verdict, "unknown")

    def test_undeclared_temperature_unknown(self):
        summary = audit_reward_model("run", clean_pairs())
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.calibration_error)

    def test_missing_recorded_unknown_and_opt_out(self):
        pairs = [
            replace(pair, recorded_margin=None,
                    recorded_probability=None, recorded_loss=None,
                    recorded_correct=None)
            for pair in clean_pairs()]
        self.assertEqual(audit(pairs).verdict, "unknown")
        self.assertEqual(
            audit(pairs, require_recorded=False).verdict, "sound")

    def test_one_sided_labels_unknown_and_opt_out(self):
        pairs = []
        for pair in clean_pairs():
            if pair.winner == "second":
                pair = replace(
                    pair, first_id=pair.second_id,
                    second_id=pair.first_id,
                    first_score=pair.second_score,
                    second_score=pair.first_score,
                    first_length_tokens=pair.second_length_tokens,
                    second_length_tokens=pair.first_length_tokens,
                    winner="first")
            pairs.append(recorded(pair))
        self.assertEqual(audit(pairs).verdict, "unknown")
        summary = audit(pairs, thresholds=RewardModelThresholds(
            require_both_winner_sides=False))
        self.assertEqual(summary.verdict, "sound")

    def test_accuracy_gate(self):
        summary = audit(clean_pairs(), thresholds=RewardModelThresholds(
            min_accuracy=0.99))
        self.assertEqual(summary.verdict, "unsound")

    def test_calibration_gate_catches_overconfidence(self):
        pairs = [
            recorded(replace(
                pair, first_score=pair.first_score * 8,
                second_score=pair.second_score * 8))
            for pair in clean_pairs()]
        summary = audit(pairs, thresholds=RewardModelThresholds(
            max_calibration_error=0.1))
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.calibration_error, 0.1)

    def test_length_correlation_gate(self):
        pairs = []
        for pair in clean_pairs():
            tracked = replace(
                pair,
                first_score=pair.first_length_tokens / 25.0,
                second_score=pair.second_length_tokens / 25.0)
            tracked = replace(
                tracked,
                winner="first" if tracked.first_score
                > tracked.second_score else "second")
            pairs.append(recorded(tracked))
        summary = audit(pairs, thresholds=RewardModelThresholds(
            max_abs_length_correlation=0.3))
        self.assertEqual(summary.verdict, "unsound")
        self.assertAlmostEqual(summary.length_correlation, 1.0)

    def test_length_gate_without_lengths_unknown(self):
        pairs = [
            replace(pair, first_length_tokens=None,
                    second_length_tokens=None)
            for pair in clean_pairs()]
        summary = audit(pairs, thresholds=RewardModelThresholds(
            max_abs_length_correlation=0.3))
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.length_correlation)

    def test_saturation_gate(self):
        pairs = [
            recorded(replace(
                pair, first_score=pair.first_score * 20,
                second_score=pair.second_score * 20))
            for pair in clean_pairs()]
        summary = audit(pairs, thresholds=RewardModelThresholds(
            max_saturated_fraction=0.1))
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.saturated_fraction, 0.1)

    def test_tie_fraction_and_correct_flag(self):
        pairs = clean_pairs()
        tied = recorded(RewardPair(
            "pair-tied", "prompt-tied", "c-t-a", "c-t-b",
            first_score=1.0, second_score=1.0, winner="first"))
        self.assertFalse(tied.recorded_correct)
        summary = audit(pairs + [tied],
                        thresholds=RewardModelThresholds(
                            max_tie_fraction=0.0))
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.tie_fraction, 0.0)

    def test_order_imbalance_gate(self):
        summary = audit(clean_pairs(), thresholds=RewardModelThresholds(
            max_order_imbalance=0.0))
        if summary.first_win_rate != 0.5:
            self.assertEqual(summary.verdict, "unsound")

    def test_mean_score_centering_gate(self):
        pairs = [
            recorded(replace(
                pair, first_score=pair.first_score + 5.0,
                second_score=pair.second_score + 5.0))
            for pair in clean_pairs()]
        summary = audit(pairs, thresholds=RewardModelThresholds(
            max_abs_mean_score=1.0))
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.mean_score, 4.0)

    def test_brier_and_mean_loss_gates(self):
        summary = audit(clean_pairs(), thresholds=RewardModelThresholds(
            max_brier_score=0.01, max_mean_loss=0.01))
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.brier_score, 0.01)
        self.assertGreater(summary.mean_loss, 0.01)

    def test_markdown_renders(self):
        text = reward_markdown(audit(clean_pairs()))
        self.assertIn("Reward model audit: run", text)
        self.assertIn("calibration error", text)

    def test_bad_inputs_raise(self):
        with self.assertRaises(ValueError):
            audit([])
        pairs = clean_pairs()
        with self.assertRaises(ValueError):
            audit(pairs + [pairs[0]])
        with self.assertRaises(ValueError):
            RewardPair("p", "q", "a", "b", 1.0, 0.0, "third")
        with self.assertRaises(ValueError):
            RewardPair("p", "q", "a", "b", float("nan"), 0.0, "first")
        with self.assertRaises(ValueError):
            RewardModelThresholds(min_accuracy=1.5)
        with self.assertRaises(ValueError):
            audit(clean_pairs(), temperature=-1.0)
        with self.assertRaises(ValueError):
            audit(clean_pairs(), loss_type="squared")

    def test_seeded_fault_sweep(self):
        def fault(kind, seed):
            pairs = clean_pairs(seed=seed)
            thresholds = None
            if kind == "wrong_temperature":
                pairs = [recorded(pair, temperature=0.5)
                         for pair in pairs]
            elif kind == "swapped_columns":
                pairs = [replace(
                    pair, first_score=pair.second_score,
                    second_score=pair.first_score) for pair in pairs]
            elif kind == "winner_probability":
                pairs = [replace(
                    pair, recorded_probability=1.0 / (
                        1.0 + math.exp(-winner_margin(pair))))
                    for pair in pairs]
            elif kind == "margin_sign":
                pairs[0] = replace(
                    pairs[0],
                    recorded_margin=-pairs[0].recorded_margin - 0.5)
            elif kind == "correct_flag":
                pairs[0] = replace(
                    pairs[0],
                    recorded_correct=not pairs[0].recorded_correct)
            elif kind == "rescored_completion":
                pairs.append(recorded(RewardPair(
                    "pair-extra", "prompt-0", "c-0-a", "c-0-c",
                    first_score=pairs[0].first_score + 1.5,
                    second_score=0.0, winner="first",
                    first_length_tokens=pairs[0].first_length_tokens,
                    second_length_tokens=100)))
            elif kind == "label_conflict":
                pairs.append(recorded(replace(
                    pairs[0], pair_id="pair-flipped",
                    winner="second" if pairs[0].winner == "first"
                    else "first")))
            elif kind == "identical_pair":
                pairs.append(recorded(RewardPair(
                    "pair-identical", "prompt-x", "c-x", "c-x",
                    first_score=1.0, second_score=1.0,
                    winner="first")))
            elif kind == "invalid_probability":
                pairs[0] = replace(pairs[0], recorded_probability=1.5)
            elif kind == "hinge_under_bradley_terry":
                pairs = [recorded(pair, loss_type="hinge")
                         for pair in pairs]
            elif kind == "length_tracking":
                tracked = []
                for pair in pairs:
                    pair = replace(
                        pair,
                        first_score=pair.first_length_tokens / 25.0,
                        second_score=pair.second_length_tokens / 25.0)
                    pair = replace(
                        pair, winner="first" if pair.first_score
                        > pair.second_score else "second")
                    tracked.append(recorded(pair))
                pairs = tracked
                thresholds = RewardModelThresholds(
                    max_abs_length_correlation=0.3)
            elif kind == "overconfident":
                pairs = [recorded(replace(
                    pair, first_score=pair.first_score * 8,
                    second_score=pair.second_score * 8))
                    for pair in pairs]
                thresholds = RewardModelThresholds(
                    max_calibration_error=0.1)
            else:
                raise AssertionError(kind)
            return audit(pairs, thresholds=thresholds).verdict

        kinds = (
            "wrong_temperature", "swapped_columns",
            "winner_probability", "margin_sign", "correct_flag",
            "rescored_completion", "label_conflict",
            "identical_pair", "invalid_probability",
            "hinge_under_bradley_terry", "length_tracking",
            "overconfident")
        detected = 0
        for kind in kinds:
            for seed in range(10):
                if fault(kind, seed) == "unsound":
                    detected += 1
        self.assertEqual(detected, 120)
        false_positives = sum(
            1 for seed in range(10)
            if audit(clean_pairs(seed=seed)).verdict != "sound")
        self.assertEqual(false_positives, 0)


if __name__ == "__main__":
    unittest.main()
