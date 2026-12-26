import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval.judge import (
    JudgeGateThresholds,
    calibrate_judge,
    calibrate_judges,
    cohens_kappa,
    expected_calibration_error,
    judge_markdown,
)

ROOT = Path(__file__).resolve().parents[1]


def balanced_gold(per_class=50):
    return ["pass"] * per_class + ["fail"] * per_class


def symmetric_judge(per_class=50, correct=46):
    wrong = per_class - correct
    return (["pass"] * correct + ["fail"] * wrong
            + ["fail"] * correct + ["pass"] * wrong)


class TestKappaHandComputed(unittest.TestCase):
    def test_kappa_matches_hand_computation(self):
        # Gold AAAA BBBB CC, judge AAAB BBCC CC. Observed agreement
        # 7/10. Gold marginals 0.4/0.4/0.2, judge marginals
        # 0.3/0.3/0.4, so chance agreement is
        # 0.12 + 0.12 + 0.08 = 0.32 and kappa is
        # (0.70 - 0.32) / (1 - 0.32) = 0.5588...
        gold = list("AAAABBBBCC")
        judge = list("AAABBBCCCC")
        self.assertAlmostEqual(cohens_kappa(gold, judge),
                               0.38 / 0.68, places=12)
        result = calibrate_judge(gold, judge)
        self.assertAlmostEqual(result.accuracy, 0.7)
        self.assertAlmostEqual(result.expected_agreement, 0.32)
        self.assertAlmostEqual(result.kappa, 0.38 / 0.68, places=12)

    def test_perfect_judge_kappa_one(self):
        gold = balanced_gold()
        self.assertEqual(cohens_kappa(gold, gold), 1.0)

    def test_constant_majority_judge_kappa_zero(self):
        # 90% accuracy, no judgement: kappa sees through it.
        gold = ["pass"] * 90 + ["fail"] * 10
        result = calibrate_judge(gold, ["pass"] * 100)
        self.assertEqual(result.accuracy, 0.9)
        self.assertEqual(result.kappa, 0.0)

    def test_inverted_judge_kappa_minus_one(self):
        gold = balanced_gold()
        judge = ["fail"] * 50 + ["pass"] * 50
        self.assertEqual(cohens_kappa(gold, judge), -1.0)

    def test_prevalence_paradox_high_accuracy_low_kappa(self):
        # 95% accuracy on a 95/5 gold set is mostly the base rate:
        # chance agreement is 0.932, so kappa is only 0.265.
        gold = ["pass"] * 95 + ["fail"] * 5
        judge = ["pass"] * 94 + ["fail"] + ["pass"] * 4 + ["fail"]
        result = calibrate_judge(gold, judge)
        self.assertAlmostEqual(result.accuracy, 0.95)
        self.assertAlmostEqual(result.expected_agreement, 0.932)
        self.assertAlmostEqual(result.kappa, 0.2647, places=4)
        self.assertEqual(result.verdict, "not_trustworthy")


class TestPerClassAndConfusion(unittest.TestCase):
    def test_per_class_matches_hand_computation(self):
        # Same hand case as the kappa test. A: precision 3/3,
        # recall 3/4. B: precision 2/3, recall 2/4. C: precision
        # 2/4, recall 2/2.
        result = calibrate_judge(list("AAAABBBBCC"), list("AAABBBCCCC"))
        a, b, c = (result.class_metrics(label) for label in "ABC")
        self.assertEqual((a.precision, a.recall), (1.0, 0.75))
        self.assertAlmostEqual(a.f1, 6 / 7)
        self.assertAlmostEqual(b.precision, 2 / 3)
        self.assertEqual(b.recall, 0.5)
        self.assertAlmostEqual(b.f1, 4 / 7)
        self.assertEqual((c.precision, c.recall), (0.5, 1.0))
        self.assertAlmostEqual(c.f1, 2 / 3)
        self.assertAlmostEqual(result.macro_f1,
                               (6 / 7 + 4 / 7 + 2 / 3) / 3)
        self.assertAlmostEqual(result.weighted_f1, 0.704762, places=6)
        self.assertAlmostEqual(result.balanced_accuracy, 0.75)

    def test_confusion_matrix_counts(self):
        result = calibrate_judge(list("AAAABBBBCC"), list("AAABBBCCCC"))
        self.assertEqual(result.confusion["A"],
                         {"A": 3, "B": 1, "C": 0})
        self.assertEqual(result.confusion["B"],
                         {"A": 0, "B": 2, "C": 2})
        self.assertEqual(result.confusion["C"],
                         {"A": 0, "B": 0, "C": 2})

    def test_never_predicted_class_precision_is_zero_with_counts(self):
        gold = ["pass"] * 90 + ["fail"] * 10
        result = calibrate_judge(gold, ["pass"] * 100)
        fail = result.class_metrics("fail")
        self.assertEqual((fail.support, fail.predicted), (10, 0))
        self.assertEqual((fail.precision, fail.recall, fail.f1),
                         (0.0, 0.0, 0.0))
        self.assertTrue(any("never predicts" in w
                            for w in result.warnings))

    def test_labels_argument_fixes_order_and_includes_absent(self):
        gold = balanced_gold()
        result = calibrate_judge(gold, gold,
                                 labels=["pass", "fail", "abstain"])
        self.assertEqual(result.labels, ["pass", "fail", "abstain"])
        self.assertEqual(result.class_metrics("abstain").support, 0)
        # The absent class drags macro F1 to 2/3. That is the label
        # set the caller asked to be measured on.
        self.assertAlmostEqual(result.macro_f1, 2 / 3)

    def test_labels_must_cover_observed(self):
        with self.assertRaises(ValueError):
            calibrate_judge(["pass", "fail"], ["pass", "fail"],
                            labels=["pass"])

    def test_duplicate_labels_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_judge(["pass"], ["pass"],
                            labels=["pass", "pass"])

    def test_boolean_and_int_labels(self):
        gold = [True, False] * 50
        result = calibrate_judge(gold, gold)
        self.assertEqual(result.kappa, 1.0)
        self.assertEqual(result.verdict, "trustworthy_for_gating")
        ints = calibrate_judge([1, 0] * 50, [1, 0] * 50)
        self.assertEqual(ints.accuracy, 1.0)
        json.dumps(ints.to_dict())


class TestEceHandComputed(unittest.TestCase):
    def test_ece_matches_hand_computation(self):
        # Confidences 0.9, 0.9, 0.6, 0.6 with correctness
        # right, wrong, right, right. The 0.9 bin: mean confidence
        # 0.9, accuracy 0.5, gap 0.4, weight 1/2. The 0.6 bin:
        # mean confidence 0.6, accuracy 1.0, gap 0.4, weight 1/2.
        # ECE = 0.2 + 0.2 = 0.4.
        ece = expected_calibration_error(
            ["a"] * 4, ["a", "b", "a", "a"], [0.9, 0.9, 0.6, 0.6])
        self.assertAlmostEqual(ece, 0.4)

    def test_one_bin_can_hide_miscalibration(self):
        # Same data, one bin: mean confidence 0.75, accuracy 0.75,
        # ECE 0. Bin count is part of the measurement, which is why
        # the bin table ships with the number.
        ece = expected_calibration_error(
            ["a"] * 4, ["a", "b", "a", "a"], [0.9, 0.9, 0.6, 0.6],
            bins=1)
        self.assertAlmostEqual(ece, 0.0)

    def test_confidence_edges_land_in_outer_bins(self):
        # Confidence 0.0 and correct, confidence 1.0 and wrong:
        # both bins have a gap of 1, so ECE is 1.
        ece = expected_calibration_error(
            ["a", "a"], ["a", "b"], [0.0, 1.0])
        self.assertAlmostEqual(ece, 1.0)

    def test_stated_confidence_matching_accuracy_has_zero_ece(self):
        gold = balanced_gold(100)
        judge = symmetric_judge(100, correct=92)
        result = calibrate_judge(gold, judge, [0.92] * 200)
        self.assertAlmostEqual(result.ece, 0.0)
        self.assertAlmostEqual(result.confidence_gap, 0.0)

    def test_overconfidence_gap_is_positive(self):
        gold = balanced_gold(100)
        judge = symmetric_judge(100, correct=92)
        result = calibrate_judge(gold, judge, [0.99] * 200)
        self.assertAlmostEqual(result.ece, 0.07)
        self.assertAlmostEqual(result.confidence_gap, 0.07)

    def test_underconfidence_gap_is_negative(self):
        gold = balanced_gold()
        result = calibrate_judge(gold, gold, [0.6] * 100)
        self.assertAlmostEqual(result.ece, 0.4)
        self.assertAlmostEqual(result.confidence_gap, -0.4)

    def test_no_confidences_means_no_ece_and_a_warning(self):
        gold = balanced_gold()
        result = calibrate_judge(gold, gold)
        self.assertIsNone(result.ece)
        self.assertIsNone(result.confidence_gap)
        self.assertTrue(any("no confidences" in w
                            for w in result.warnings))
        self.assertIn("ECE not computed", result.summary())

    def test_invalid_confidences_rejected(self):
        gold = ["pass", "fail"]
        for bad in ([1.5, 0.5], [-0.1, 0.5], [float("nan"), 0.5],
                    [True, 0.5], ["high", 0.5]):
            with self.assertRaises(ValueError, msg=str(bad)):
                calibrate_judge(gold, gold, bad)

    def test_confidence_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_judge(["pass", "fail"], ["pass", "fail"], [0.9])

    def test_invalid_bins_rejected(self):
        for bad in (0, -3, 2.5, True):
            with self.assertRaises(ValueError, msg=str(bad)):
                expected_calibration_error(
                    ["a"], ["a"], [0.9], bins=bad)


class TestVerdictSeededDefects(unittest.TestCase):
    def test_perfect_judge_is_trustworthy(self):
        gold = balanced_gold()
        result = calibrate_judge(gold, gold, [1.0] * 100)
        self.assertEqual(result.verdict, "trustworthy_for_gating")
        self.assertTrue(result.trustworthy)
        self.assertEqual(result.ece, 0.0)

    def test_good_judge_is_trustworthy(self):
        # 46 of 50 correct per class: accuracy 0.92, kappa 0.84,
        # Wilson lower bound 0.850.
        result = calibrate_judge(balanced_gold(), symmetric_judge())
        self.assertAlmostEqual(result.kappa, 0.84)
        self.assertAlmostEqual(result.accuracy_ci[0], 0.850, places=3)
        self.assertEqual(result.verdict, "trustworthy_for_gating")

    def test_biased_lenient_judge_is_not_trustworthy(self):
        # Passes everything good and 80% of the bad: fail recall
        # 0.2 is the number that matters for a gate.
        gold = balanced_gold()
        judge = ["pass"] * 50 + ["pass"] * 40 + ["fail"] * 10
        result = calibrate_judge(gold, judge)
        self.assertEqual(result.class_metrics("fail").recall, 0.2)
        self.assertAlmostEqual(result.kappa, 0.2)
        self.assertEqual(result.verdict, "not_trustworthy")

    def test_biased_strict_judge_is_not_trustworthy(self):
        gold = balanced_gold()
        judge = ["fail"] * 40 + ["pass"] * 10 + ["fail"] * 50
        result = calibrate_judge(gold, judge)
        self.assertEqual(result.class_metrics("pass").recall, 0.2)
        self.assertEqual(result.verdict, "not_trustworthy")

    def test_random_judge_is_not_trustworthy(self):
        rng = random.Random(0)
        gold = ["pass", "fail"] * 100
        judge = [rng.choice(["pass", "fail"]) for _ in gold]
        result = calibrate_judge(gold, judge)
        self.assertLess(abs(result.kappa), 0.2)
        self.assertEqual(result.verdict, "not_trustworthy")

    def test_overconfident_judge_blocked_by_ece_alone(self):
        # Identical labels, two confidence stories. At 0.92 stated
        # the judge gates; at 0.99 stated ECE 0.07 blocks it. The
        # labels did not change, the honesty of the number did.
        gold = balanced_gold(100)
        judge = symmetric_judge(100, correct=92)
        honest = calibrate_judge(gold, judge, [0.92] * 200)
        inflated = calibrate_judge(gold, judge, [0.99] * 200)
        self.assertEqual(honest.verdict, "trustworthy_for_gating")
        self.assertEqual(inflated.verdict, "use_with_caution")
        self.assertTrue(any("ECE" in r and r.startswith("fail")
                            for r in inflated.reasons))

    def test_small_perfect_sample_is_inconclusive(self):
        gold = ["pass", "fail"] * 6
        result = calibrate_judge(gold, gold)
        self.assertEqual(result.accuracy, 1.0)
        self.assertEqual(result.verdict, "inconclusive_small_sample")
        self.assertAlmostEqual(result.accuracy_ci[0], 0.758, places=3)
        self.assertTrue(any("small gold set" in w
                            for w in result.warnings))

    def test_thin_rare_class_blocks_gating_verdict(self):
        # Perfect on 95 pass and 5 fail. The failing class is the
        # one the gate exists for and five items do not measure it.
        gold = ["pass"] * 95 + ["fail"] * 5
        result = calibrate_judge(gold, gold)
        self.assertEqual(result.accuracy, 1.0)
        self.assertEqual(result.verdict, "use_with_caution")
        self.assertTrue(any("thin gold class" in w
                            for w in result.warnings))

    def test_single_class_gold_cannot_certify_a_judge(self):
        result = calibrate_judge(["pass"] * 100, ["pass"] * 100)
        self.assertNotEqual(result.verdict, "trustworthy_for_gating")
        self.assertTrue(any("single class" in w
                            for w in result.warnings))

    def test_middling_judge_is_use_with_caution(self):
        # 40 of 50 per class: kappa 0.6, accuracy 0.8. Useful with
        # a human, not a sole gate.
        result = calibrate_judge(balanced_gold(),
                                 symmetric_judge(correct=40))
        self.assertAlmostEqual(result.kappa, 0.6)
        self.assertEqual(result.verdict, "use_with_caution")

    def test_thresholds_are_configurable_not_magic(self):
        strict = JudgeGateThresholds(min_kappa=0.90)
        result = calibrate_judge(balanced_gold(), symmetric_judge(),
                                 thresholds=strict)
        self.assertEqual(result.verdict, "use_with_caution")
        # Lowering the item minimum alone is not enough: 12 of 12
        # has a Wilson lower bound of 0.758, so the accuracy floor
        # has to move too. Every threshold is visible and movable.
        small = JudgeGateThresholds(min_items=10, min_class_support=5,
                                    min_accuracy_lower=0.70)
        gold = ["pass", "fail"] * 6
        result = calibrate_judge(gold, gold, thresholds=small)
        self.assertEqual(result.verdict, "trustworthy_for_gating")

    def test_invalid_thresholds_and_confidence_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_judge(["pass"], ["pass"],
                            thresholds=JudgeGateThresholds(min_items=0))
        with self.assertRaises(ValueError):
            calibrate_judge(["pass"], ["pass"], confidence=1.0)


class TestValidation(unittest.TestCase):
    def test_empty_gold_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_judge([], [])

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_judge(["pass", "fail"], ["pass"])

    def test_none_labels_rejected_with_abstain_guidance(self):
        with self.assertRaises(ValueError) as caught:
            calibrate_judge(["pass", None], ["pass", "fail"])
        self.assertIn("abstain", str(caught.exception))
        with self.assertRaises(ValueError):
            calibrate_judge(["pass", "fail"], ["pass", None])

    def test_unhashable_labels_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_judge([["pass"]], [["pass"]])

    def test_explicit_abstain_label_is_measured(self):
        gold = balanced_gold()
        judge = ["abstain"] * 10 + gold[10:]
        result = calibrate_judge(gold, judge)
        self.assertIn("abstain", result.labels)
        self.assertEqual(result.class_metrics("abstain").precision, 0.0)


class TestMultipleJudges(unittest.TestCase):
    def test_ranking_pairwise_and_trustworthy_list(self):
        gold = balanced_gold()
        summary = calibrate_judges(gold, {
            "good": symmetric_judge(),
            "always-pass": ["pass"] * 100,
        })
        self.assertEqual(summary.best.name, "good")
        self.assertEqual(summary.trustworthy_judges, ["good"])
        self.assertIn("good vs always-pass", summary.pairwise_kappa)
        self.assertIn("best by kappa: good", summary.summary())

    def test_agreeing_judges_can_both_be_wrong(self):
        # Pairwise kappa 1.0, neither trustworthy. Agreement between
        # judges is not agreement with reality.
        gold = ["pass"] * 90 + ["fail"] * 10
        summary = calibrate_judges(gold, {
            "a": ["pass"] * 100, "b": ["pass"] * 100})
        self.assertEqual(summary.pairwise_kappa["a vs b"], 1.0)
        self.assertEqual(summary.trustworthy_judges, [])

    def test_per_judge_confidences(self):
        gold = balanced_gold(100)
        judge = symmetric_judge(100, correct=92)
        summary = calibrate_judges(
            gold, {"honest": judge, "quiet": judge},
            confidences={"honest": [0.92] * 200})
        by_name = {j.name: j for j in summary.judges}
        self.assertAlmostEqual(by_name["honest"].ece, 0.0)
        self.assertIsNone(by_name["quiet"].ece)

    def test_unknown_confidence_judge_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_judges(["pass"], {"a": ["pass"]},
                             confidences={"b": [0.9]})

    def test_no_judges_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_judges(["pass"], {})

    def test_to_dict_and_markdown(self):
        gold = balanced_gold()
        summary = calibrate_judges(gold, {"good": symmetric_judge()})
        payload = summary.to_dict()
        json.dumps(payload)
        self.assertEqual(payload["best"], "good")
        self.assertEqual(payload["judges"][0]["verdict"],
                         "trustworthy_for_gating")
        markdown = judge_markdown(summary)
        self.assertIn("| good | 0.920 |", markdown)
        self.assertIn("trustworthy_for_gating", markdown)


class TestJudgeCli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "agent_eval", *args],
            cwd=ROOT, capture_output=True, text=True,
            env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})

    def write_payload(self, directory, payload):
        path = Path(directory) / "labels.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    def test_judge_command_reports_verdicts(self):
        gold = balanced_gold()
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_payload(tmp, {
                "gold": gold,
                "judges": {"good": symmetric_judge(),
                           "always-pass": ["pass"] * 100}})
            proc = self.run_cli("judge", "--input", path)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("trustworthy_for_gating", proc.stdout)
            self.assertIn("not_trustworthy", proc.stdout)
            self.assertIn("kappa 0.000", proc.stdout)

    def test_fail_if_untrustworthy_exits_one(self):
        gold = ["pass"] * 90 + ["fail"] * 10
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_payload(tmp, {
                "gold": gold, "judge": ["pass"] * 100})
            proc = self.run_cli("judge", "--input", path,
                                "--fail-if-untrustworthy")
            self.assertEqual(proc.returncode, 1, proc.stderr)

    def test_trustworthy_judge_passes_the_gate(self):
        gold = balanced_gold()
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_payload(tmp, {
                "gold": gold,
                "judges": {"good": {
                    "labels": symmetric_judge(),
                    "confidences": [0.92] * 100}}})
            proc = self.run_cli("judge", "--input", path,
                                "--fail-if-untrustworthy", "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["trustworthy_judges"], ["good"])
            self.assertEqual(payload["judges"][0]["ece"], 0.0)

    def test_judge_markdown(self):
        gold = balanced_gold()
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_payload(tmp, {
                "gold": gold, "judge": symmetric_judge()})
            proc = self.run_cli("judge", "--input", path, "--markdown")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("| Judge | Accuracy |", proc.stdout)

    def test_bad_payload_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_payload(tmp, {"judges": {"a": ["pass"]}})
            proc = self.run_cli("judge", "--input", path)
            self.assertEqual(proc.returncode, 2)
            self.assertIn("gold", proc.stderr)


if __name__ == "__main__":
    unittest.main()
