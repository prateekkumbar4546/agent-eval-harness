import json
import math
import tempfile
import unittest
from pathlib import Path

from agent_eval import (
    RepeatabilityThresholds,
    fleiss_kappa,
    repeatability_markdown,
    runs_needed,
    summarise_repeatability,
)
from agent_eval.cli import main as cli_main
from agent_eval.runner import RunReport, TaskOutcome


def report(pattern, agent="a", suite="s", version="1", weights=None,
           scores=None):
    return RunReport(
        suite_name=suite, suite_version=version, agent_name=agent,
        outcomes=[
            TaskOutcome(
                task_id=f"t{i}", passed=(c == "P"),
                score=(scores[i] if scores is not None
                       else (1.0 if c == "P" else 0.0)),
                weight=(weights[i] if weights is not None else 1.0),
                grader="exact", reason="")
            for i, c in enumerate(pattern)])


class FleissKappaTests(unittest.TestCase):
    def test_perfect_agreement_is_one(self):
        self.assertEqual(fleiss_kappa([[3, 0], [0, 3], [3, 0]]), 1.0)

    def test_known_value(self):
        # Per item agreement averages 2/3, category shares are even,
        # so chance agreement is 1/2 and kappa is 1/3.
        self.assertAlmostEqual(
            fleiss_kappa([[3, 0], [2, 1], [1, 2], [0, 3]]), 1 / 3)

    def test_systematic_disagreement_is_negative(self):
        # Every item splits 2-2 across 4 raters: agreement 1/3
        # against chance 1/2 gives kappa -1/3.
        self.assertAlmostEqual(fleiss_kappa([[2, 2]] * 20), -1 / 3)

    def test_single_category_is_one_by_convention(self):
        self.assertEqual(fleiss_kappa([[4, 0]] * 5), 1.0)

    def test_three_categories(self):
        self.assertEqual(fleiss_kappa([[2, 0, 0], [0, 2, 0]]), 1.0)

    def test_validation(self):
        for bad in ([], [[1]], [[1, 0]], [[2, 0], [1, 0]],
                    [[2, 0], [2]], [[2, -1], [1, 0]],
                    [[True, 1], [1, 1]]):
            with self.assertRaises(ValueError, msg=str(bad)):
                fleiss_kappa(bad)


class RunsNeededTests(unittest.TestCase):
    def test_known_value(self):
        # (1.96 * 0.05 / 0.02) ** 2 = 24.01, rounded up.
        self.assertEqual(runs_needed(0.05, 0.02), 25)

    def test_zero_spread_needs_one_run(self):
        self.assertEqual(runs_needed(0.0, 0.02), 1)

    def test_tighter_target_needs_more_runs(self):
        self.assertGreater(runs_needed(0.05, 0.01),
                           runs_needed(0.05, 0.02))

    def test_validation(self):
        for args in ((-0.1, 0.02), (0.05, 0.0), (0.05, -0.01),
                     (float("nan"), 0.02)):
            with self.assertRaises(ValueError):
                runs_needed(*args)
        with self.assertRaises(ValueError):
            runs_needed(0.05, 0.02, confidence=1.0)


class SummariseRepeatabilityTests(unittest.TestCase):
    def test_constant_headline_with_churning_tasks_is_caught(self):
        # The pass rate never moves, but every task flips every run.
        # A headline-only check calls this perfectly stable.
        reports = [report("P" * 10 + "F" * 10),
                   report("F" * 10 + "P" * 10),
                   report("P" * 10 + "F" * 10),
                   report("F" * 10 + "P" * 10)]
        summary = summarise_repeatability(reports)
        self.assertEqual(summary.pass_rate_std, 0.0)
        self.assertEqual(summary.flip_rate, 1.0)
        self.assertAlmostEqual(summary.pairwise_discordance, 2 / 3)
        self.assertAlmostEqual(summary.kappa, -1 / 3)
        self.assertEqual(summary.verdict, "not_repeatable")
        self.assertFalse(summary.repeatable)
        # Planning uses the noise floor, not the flat headline.
        self.assertGreater(summary.noise_floor_std, 0.1)
        self.assertGreater(summary.runs_needed, 100)

    def test_stable_runs_are_repeatable(self):
        base = "P" * 38 + "FF"
        reports = [report(base)] * 4 + [report("P" * 37 + "F" + "FF")]
        summary = summarise_repeatability(reports)
        self.assertEqual(summary.verdict, "repeatable")
        self.assertTrue(summary.repeatable)
        self.assertEqual(summary.flaky_tasks, ["t37"])
        self.assertLess(summary.flip_rate, 0.05)
        self.assertGreater(summary.kappa, 0.8)

    def test_two_runs_are_inconclusive_however_clean(self):
        reports = [report("P" * 18 + "FF")] * 2
        summary = summarise_repeatability(reports)
        self.assertEqual(summary.verdict, "inconclusive_small_sample")
        self.assertEqual(summary.flip_rate, 0.0)

    def test_few_tasks_are_inconclusive(self):
        reports = [report("PPF")] * 4
        summary = summarise_repeatability(reports)
        self.assertEqual(summary.verdict, "inconclusive_small_sample")

    def test_single_outcome_class_caps_verdict(self):
        reports = [report("P" * 20)] * 4
        summary = summarise_repeatability(reports)
        self.assertEqual(summary.verdict, "use_with_caution")
        self.assertEqual(summary.kappa, 1.0)
        self.assertTrue(any("never measured" in w
                            for w in summary.warnings))
        self.assertIsNone(summary.icc)

    def test_coin_flip_agent_is_not_repeatable(self):
        reports = [report("P" * 20), report("F" * 20),
                   report("P" * 20), report("F" * 20),
                   report("P" * 20)]
        summary = summarise_repeatability(reports)
        self.assertAlmostEqual(summary.mean_pass_rate, 0.6)
        self.assertAlmostEqual(summary.kappa, -0.25)
        self.assertEqual(summary.verdict, "not_repeatable")
        # Observed spread dwarfs the independent-flip floor: the
        # runs differ by far more than task flips explain.
        self.assertGreater(summary.pass_rate_std,
                           4 * summary.noise_floor_std)

    def test_middling_noise_is_use_with_caution(self):
        base = "P" * 18 + "FF"
        reports = [report(base)] * 3 + [report("P" * 17 + "F" + "FF")]
        summary = summarise_repeatability(reports)
        self.assertEqual(summary.verdict, "use_with_caution")
        self.assertAlmostEqual(summary.kappa, 0.875, places=3)

    def test_variance_components_known_values(self):
        # Task scores [0, 2] and [2, 4]: within variance 2, between
        # variance 1, ICC 1/3, coefficient 1.96 * sqrt(2 * 2).
        reports = [
            report("PF", scores=[0.0, 2.0]),
            report("PF", scores=[2.0, 4.0]),
        ]
        summary = summarise_repeatability(reports)
        self.assertAlmostEqual(summary.within_task_variance, 2.0)
        self.assertAlmostEqual(summary.between_task_variance, 1.0)
        self.assertAlmostEqual(summary.icc, 1 / 3)
        self.assertAlmostEqual(summary.repeatability_coefficient,
                               1.959964 * 2, places=5)

    def test_per_task_flip_and_discordance(self):
        reports = [report("P" * 10), report("F" + "P" * 9),
                   report("P" * 10), report("F" + "P" * 9)]
        summary = summarise_repeatability(reports)
        task = summary.tasks[0]
        self.assertEqual(task.flips, 3)
        self.assertEqual(task.flip_rate, 1.0)
        self.assertAlmostEqual(task.pairwise_discordance, 2 / 3)
        self.assertEqual(summary.tasks[1].flip_rate, 0.0)

    def test_noise_floor_uses_unbiased_task_variance(self):
        # One task passing 2 of 4 runs among 9 always passing:
        # p(1-p) estimate is 2*2/(4*3) = 1/3, floor sqrt(1/3)/10.
        reports = [report("P" * 10), report("P" * 10),
                   report("F" + "P" * 9), report("F" + "P" * 9)]
        summary = summarise_repeatability(reports)
        self.assertAlmostEqual(summary.noise_floor_std,
                               math.sqrt(1 / 3) / 10)

    def test_mean_interval_widens_with_spread(self):
        quiet = summarise_repeatability([report("P" * 18 + "FF")] * 4)
        loud = summarise_repeatability(
            [report("P" * 20), report("P" * 10 + "F" * 10)] * 2)
        quiet_width = quiet.mean_pass_rate_ci[1] - quiet.mean_pass_rate_ci[0]
        loud_width = loud.mean_pass_rate_ci[1] - loud.mean_pass_rate_ci[0]
        self.assertEqual(quiet_width, 0.0)
        self.assertGreater(loud_width, 0.2)

    def test_agent_name_mismatch_warns(self):
        reports = [report("P" * 18 + "FF", agent="v1"),
                   report("P" * 18 + "FF", agent="v2"),
                   report("P" * 18 + "FF", agent="v1")]
        summary = summarise_repeatability(reports)
        self.assertTrue(any("agent names differ" in w
                            for w in summary.warnings))

    def test_thresholds_are_configurable(self):
        reports = [report("P" * 18 + "FF")] * 2
        summary = summarise_repeatability(
            reports, thresholds=RepeatabilityThresholds(min_runs=2))
        self.assertEqual(summary.verdict, "repeatable")

    def test_validation(self):
        with self.assertRaises(ValueError):
            summarise_repeatability([report("PP")])
        with self.assertRaises(ValueError):
            summarise_repeatability(
                [report("PP"), report("PP", version="2")])
        with self.assertRaises(ValueError):
            summarise_repeatability(
                [report("PP"), report("PPP")])
        with self.assertRaises(ValueError):
            summarise_repeatability(
                [report("PP", weights=[1.0, 1.0]),
                 report("PP", weights=[2.0, 1.0])])
        with self.assertRaises(ValueError):
            summarise_repeatability(
                [report("PP"), report("PP")], confidence=1.5)
        with self.assertRaises(ValueError):
            summarise_repeatability(
                [report("PP"), report("PP")], target_half_width=0)
        with self.assertRaises(ValueError):
            summarise_repeatability(
                [report("PP"), report("PP")],
                thresholds=RepeatabilityThresholds(min_runs=1))

    def test_to_dict_and_markdown(self):
        reports = [report("P" * 10 + "F" * 10),
                   report("F" * 10 + "P" * 10)] * 2
        summary = summarise_repeatability(reports)
        payload = summary.to_dict()
        self.assertEqual(payload["verdict"], "not_repeatable")
        self.assertEqual(payload["flip_rate"], 1.0)
        self.assertEqual(len(payload["task_details"]), 20)
        json.dumps(payload)
        markdown = repeatability_markdown(summary)
        self.assertIn("| Task |", markdown)
        self.assertIn("not_repeatable", markdown)
        self.assertIn("verdict: not_repeatable", summary.summary())


class CliTests(unittest.TestCase):
    def _write(self, directory, name, rep):
        path = Path(directory) / name
        rep.save(path)
        return str(path)

    def test_cli_repeatability_and_fail_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            churn = [self._write(tmp, f"run{i}.json", rep)
                     for i, rep in enumerate(
                         [report("P" * 10 + "F" * 10),
                          report("F" * 10 + "P" * 10)] * 2)]
            self.assertEqual(
                cli_main(["repeatability", "--inputs", *churn]), 0)
            self.assertEqual(
                cli_main(["repeatability", "--inputs", *churn,
                          "--fail-if-not-repeatable"]), 1)
            self.assertEqual(
                cli_main(["repeatability", "--inputs", *churn,
                          "--json"]), 0)
            self.assertEqual(
                cli_main(["repeatability", "--inputs", *churn,
                          "--markdown"]), 0)

    def test_cli_repeatable_passes_fail_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = "P" * 38 + "FF"
            paths = [self._write(tmp, f"run{i}.json", report(base))
                     for i in range(4)]
            self.assertEqual(
                cli_main(["repeatability", "--inputs", *paths,
                          "--fail-if-not-repeatable"]), 0)

    def test_cli_bad_input_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "run.json", report("PP"))
            self.assertEqual(
                cli_main(["repeatability", "--inputs", path]), 2)


if __name__ == "__main__":
    unittest.main()
