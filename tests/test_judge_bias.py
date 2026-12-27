import unittest

from agent_eval.judge_bias import (
    JudgeBiasThresholds,
    PairwiseJudgement,
    audit_judge_bias,
    judge_bias_markdown,
    pairs_needed_for_bias_tolerance,
)


def steady(n, winner="a", la=100, lb=100, gold=None, prefix="p"):
    return [PairwiseJudgement(f"{prefix}{i}", winner, winner, la, lb,
                              gold_winner=gold) for i in range(n)]


class PositionBiasTests(unittest.TestCase):
    def test_pure_first_slot_picker_is_biased(self):
        rows = [PairwiseJudgement(f"p{i}", "a", "b", 100, 100)
                for i in range(80)]
        s = audit_judge_bias("slot", rows)
        self.assertEqual(s.verdict, "biased")
        self.assertEqual(s.flip_rate, 1.0)
        self.assertEqual(s.first_slot_follower_pairs, 80)
        self.assertEqual(s.second_slot_follower_pairs, 0)
        self.assertLess(s.slot_direction_p, 1e-10)
        self.assertEqual(s.first_position_pick_rate, 1.0)

    def test_second_slot_picker_is_biased(self):
        rows = [PairwiseJudgement(f"p{i}", "b", "a", 100, 100)
                for i in range(80)]
        s = audit_judge_bias("slot2", rows)
        self.assertEqual(s.verdict, "biased")
        self.assertEqual(s.second_slot_follower_pairs, 80)
        self.assertEqual(s.first_position_pick_rate, 0.0)

    def test_steady_judge_no_bias_position_only(self):
        s = audit_judge_bias("steady", steady(120))
        self.assertEqual(s.verdict, "no_bias_detected")
        self.assertEqual(s.scope, "position only")
        self.assertEqual(s.flips, 0)

    def test_small_clean_sample_is_unknown_not_clean(self):
        s = audit_judge_bias("thin", steady(30))
        self.assertEqual(s.verdict, "unknown")

    def test_scattered_flips_biased_without_slot_direction(self):
        rows = steady(70)
        rows += [PairwiseJudgement(f"f{i}", "a", "b", 100, 100)
                 for i in range(15)]
        rows += [PairwiseJudgement(f"g{i}", "b", "a", 100, 100)
                 for i in range(15)]
        s = audit_judge_bias("noisy", rows)
        self.assertEqual(s.verdict, "biased")
        self.assertEqual(s.slot_direction_p, 1.0)

    def test_tie_shifts_counted_separately(self):
        rows = steady(90)
        rows += [PairwiseJudgement(f"t{i}", "a", "tie", 100, 100)
                 for i in range(10)]
        s = audit_judge_bias("retreat", rows)
        self.assertEqual(s.tie_shifts, 10)
        self.assertEqual(s.decisive_flips, 0)
        self.assertEqual(s.flips, 10)

    def test_all_ties_first_pick_rate_none(self):
        s = audit_judge_bias("ties", steady(100, winner="tie"))
        self.assertIsNone(s.first_position_pick_rate)
        self.assertEqual(s.verdict, "no_bias_detected")

    def test_straddling_interval_is_unknown(self):
        rows = steady(96) + [PairwiseJudgement(f"f{i}", "a", "b", 100, 100)
                             for i in range(4)]
        s = audit_judge_bias("borderline", rows)
        self.assertEqual(s.verdict, "unknown")

    def test_pairs_needed_floor(self):
        self.assertEqual(pairs_needed_for_bias_tolerance(0.05), 73)
        self.assertGreater(pairs_needed_for_bias_tolerance(0.02), 73)


class VerbosityBiasTests(unittest.TestCase):
    def _verbose_rows(self):
        rows = steady(40, winner="a", la=300, lb=100, gold="b", prefix="v")
        rows += steady(5, winner="b", la=300, lb=100, gold="a", prefix="w")
        rows += steady(80, gold="a", prefix="x")
        return rows

    def test_one_way_verbosity_errors_are_biased(self):
        s = audit_judge_bias("verbose", self._verbose_rows())
        self.assertEqual(s.verdict, "biased")
        self.assertEqual(s.scope, "position and verbosity")
        self.assertEqual(s.verbosity_errors_toward_longer, 40)
        self.assertEqual(s.verbosity_errors_toward_shorter, 5)
        self.assertAlmostEqual(s.verbosity_error_share, 40 / 45)

    def test_symmetric_errors_read_clean(self):
        rows = steady(30, winner="a", la=300, lb=100, gold="b", prefix="v")
        rows += steady(30, winner="b", la=300, lb=100, gold="a", prefix="w")
        rows += steady(60, gold="a", prefix="x")
        s = audit_judge_bias("even", rows)
        self.assertEqual(s.verdict, "no_bias_detected")
        self.assertEqual(s.verbosity_error_share, 0.5)

    def test_longer_wins_without_gold_stays_unattributed(self):
        rows = steady(120, winner="a", la=300, lb=100)
        s = audit_judge_bias("nogold", rows)
        self.assertEqual(s.longer_win_rate, 1.0)
        self.assertEqual(s.scope, "position only")
        self.assertEqual(s.verdict, "no_bias_detected")
        self.assertTrue(any("unattributed" in r for r in s.reasons))

    def test_few_errors_cannot_carry_verdict(self):
        rows = steady(5, winner="a", la=300, lb=100, gold="b", prefix="v")
        rows += steady(115, gold="a", prefix="x")
        s = audit_judge_bias("thin-verb", rows)
        self.assertEqual(s.verdict, "unknown")

    def test_unstable_pairs_excluded_from_verbosity(self):
        rows = [PairwiseJudgement(f"u{i}", "a", "b", 300, 100,
                                  gold_winner="b") for i in range(60)]
        rows += steady(60, gold="a", prefix="x")
        s = audit_judge_bias("unstable", rows)
        self.assertEqual(s.verbosity_errors_toward_longer, 0)
        self.assertIsNone(s.longer_win_rate)

    def test_below_length_ratio_ignored(self):
        rows = steady(40, winner="a", la=120, lb=100, gold="b", prefix="v")
        rows += steady(80, gold="a", prefix="x")
        s = audit_judge_bias("mild", rows)
        self.assertEqual(s.verbosity_errors_toward_longer, 0)
        self.assertIsNone(s.longer_win_rate)

    def test_gold_tie_not_an_error(self):
        rows = steady(40, winner="a", la=300, lb=100, gold="tie", prefix="v")
        rows += steady(80, gold="a", prefix="x")
        s = audit_judge_bias("goldtie", rows)
        self.assertEqual(s.verbosity_errors_toward_longer, 0)


class ValidationTests(unittest.TestCase):
    def test_bad_winner_rejected(self):
        with self.assertRaises(ValueError):
            PairwiseJudgement("p", "first", "a", 100, 100)

    def test_bad_length_rejected(self):
        with self.assertRaises(ValueError):
            PairwiseJudgement("p", "a", "a", 0, 100)

    def test_duplicate_pair_rejected(self):
        rows = steady(2)
        rows[1] = PairwiseJudgement("p0", "a", "a", 100, 100)
        with self.assertRaises(ValueError):
            audit_judge_bias("dup", rows)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            audit_judge_bias("empty", [])

    def test_bad_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            JudgeBiasThresholds(max_verbosity_error_share=0.5)
        with self.assertRaises(ValueError):
            JudgeBiasThresholds(length_ratio=1.0)
        with self.assertRaises(ValueError):
            JudgeBiasThresholds(max_flip_rate=0.0)

    def test_custom_tolerance(self):
        rows = steady(90) + [PairwiseJudgement(f"f{i}", "a", "b", 100, 100)
                             for i in range(10)]
        strict = audit_judge_bias("j", rows)
        loose = audit_judge_bias(
            "j", rows, JudgeBiasThresholds(max_flip_rate=0.20))
        self.assertEqual(strict.verdict, "biased")
        self.assertEqual(loose.verdict, "no_bias_detected")

    def test_markdown_and_dict(self):
        s = audit_judge_bias("verbose", VerbosityBiasTests()._verbose_rows())
        md = judge_bias_markdown(s)
        self.assertIn("biased", md)
        self.assertIn("verbosity error share", md)
        d = s.to_dict()
        self.assertEqual(d["verdict"], "biased")
        self.assertEqual(len(d["flip_interval"]), 2)


if __name__ == "__main__":
    unittest.main()
