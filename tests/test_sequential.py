import contextlib
import io
import json
import math
import random
import statistics
import tempfile
import unittest
from pathlib import Path

from agent_eval import (
    PairedSPRT, plan_sprt, sprt_markdown, sprt_paired,
    theta1_for_delta,
)
from agent_eval.cli import main as cli_main
from agent_eval.runner import RunReport, TaskOutcome


def report(name, pattern, suite="s", version="1", weights=None):
    """One task per character: P passes, F fails."""
    return RunReport(
        suite_name=suite, suite_version=version, agent_name=name,
        outcomes=[TaskOutcome(
            task_id=f"t{i}", passed=(c == "P"),
            score=1.0 if c == "P" else 0.0,
            weight=weights[i] if weights else 1.0,
            grader="exact", reason="")
            for i, c in enumerate(pattern)])


def feed(test, wins, losses, concordant=0):
    for _ in range(concordant):
        test.update(True, True)
    for _ in range(wins):
        if test.finished:
            break
        test.update(False, True)
    for _ in range(losses):
        if test.finished:
            break
        test.update(True, False)
    return test


class PlanTests(unittest.TestCase):
    def test_boundaries_are_wald(self):
        plan = plan_sprt(theta1=0.65, alpha=0.05, beta=0.20)
        self.assertAlmostEqual(plan.log_upper, math.log(0.80 / 0.05))
        self.assertAlmostEqual(plan.log_lower, math.log(0.20 / 0.95))
        self.assertAlmostEqual(plan.win_increment, math.log(1.3))
        self.assertAlmostEqual(plan.loss_increment, math.log(0.7))

    def test_pure_streak_lengths(self):
        # 10 wins give LLR 2.624, under the 2.773 boundary; the
        # eleventh crosses. 4 losses give -1.427, above -1.558.
        plan = plan_sprt()
        self.assertEqual(plan.wins_to_accept_h1_alone, 11)
        self.assertEqual(plan.losses_to_accept_h0_alone, 5)

    def test_expected_sample_sizes(self):
        plan = plan_sprt()
        self.assertAlmostEqual(
            plan.expected_discordant_under_h0, 28.5, delta=0.2)
        self.assertAlmostEqual(
            plan.expected_discordant_under_h1, 41.7, delta=0.2)
        self.assertEqual(plan.fixed_sample_discordant, 67)
        self.assertLess(plan.expected_discordant_under_h1,
                        plan.fixed_sample_discordant)

    def test_discordance_conversion(self):
        plan = plan_sprt(discordance_rate=0.2)
        self.assertAlmostEqual(plan.implied_pass_rate_delta, 0.06)
        self.assertAlmostEqual(
            plan.expected_tasks_under_h1,
            plan.expected_discordant_under_h1 / 0.2)
        self.assertIn("discordance rate 0.200", plan.summary())

    def test_theta1_for_delta(self):
        self.assertAlmostEqual(theta1_for_delta(0.06, 0.2), 0.65)
        self.assertAlmostEqual(theta1_for_delta(0.03, 0.2), 0.575)
        with self.assertRaises(ValueError):
            theta1_for_delta(0.2, 0.2)
        with self.assertRaises(ValueError):
            theta1_for_delta(0.06, 0.0)
        with self.assertRaises(ValueError):
            theta1_for_delta(-0.06, 0.2)

    def test_plan_validation(self):
        for kwargs in ({"theta1": 0.5}, {"theta1": 1.0},
                       {"theta1": 0.4}, {"alpha": 0.0},
                       {"alpha": 0.5}, {"beta": -0.1},
                       {"beta": float("nan")},
                       {"direction": "sideways"},
                       {"discordance_rate": 0.0},
                       {"discordance_rate": 1.5}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                plan_sprt(**kwargs)


class StreamingTests(unittest.TestCase):
    def test_concordant_tasks_add_no_evidence(self):
        test = feed(PairedSPRT(), wins=3, losses=0, concordant=200)
        self.assertEqual(test.decision, "continue")
        self.assertEqual(test.concordant, 200)
        self.assertAlmostEqual(test.log_likelihood_ratio,
                               3 * math.log(1.3))

    def test_ten_straight_wins_do_not_decide(self):
        test = feed(PairedSPRT(), wins=10, losses=0)
        self.assertEqual(test.decision, "continue")
        self.assertEqual(test.update(False, True), "accept_h1")
        self.assertEqual(test.tasks_examined, 11)

    def test_five_straight_losses_accept_h0(self):
        test = feed(PairedSPRT(), wins=0, losses=4)
        self.assertEqual(test.decision, "continue")
        self.assertEqual(test.update(True, False), "accept_h0")

    def test_mixed_sequence_llr_by_hand(self):
        test = PairedSPRT()
        for baseline_passed, candidate_passed in (
                (False, True), (True, False), (True, True),
                (False, True), (False, True)):
            test.update(baseline_passed, candidate_passed)
        self.assertEqual((test.wins, test.losses, test.concordant),
                         (3, 1, 1))
        self.assertAlmostEqual(
            test.log_likelihood_ratio,
            3 * math.log(1.3) + math.log(0.7))

    def test_update_after_decision_is_an_error(self):
        test = feed(PairedSPRT(), wins=11, losses=0)
        with self.assertRaises(ValueError):
            test.update(False, True)

    def test_non_bool_outcomes_refused(self):
        test = PairedSPRT()
        with self.assertRaises(ValueError):
            test.update(1, True)
        with self.assertRaises(ValueError):
            test.update(True, "pass")

    def test_truncation_leaves_inconclusive(self):
        test = PairedSPRT(max_tasks=5)
        feed(test, wins=5, losses=0)
        self.assertTrue(test.truncated)
        self.assertTrue(test.finished)
        result = test.result(tasks_total=100)
        self.assertEqual(result.verdict, "inconclusive")
        self.assertIn("task cap reached", result.summary())
        with self.assertRaises(ValueError):
            test.update(False, True)

    def test_max_tasks_validation(self):
        for bad in (0, -3, 2.5, True):
            with self.assertRaises(ValueError, msg=str(bad)):
                PairedSPRT(max_tasks=bad)

    def test_regression_direction_swaps_wins(self):
        test = PairedSPRT(direction="regression")
        for _ in range(11):
            decision = test.update(True, False)
        self.assertEqual(decision, "accept_h1")
        self.assertEqual(test.result().verdict, "regression_detected")
        # The same stream under improvement accepts H0 quickly.
        other = PairedSPRT(direction="improvement")
        feed(other, wins=0, losses=5)
        self.assertEqual(other.decision, "accept_h0")
        self.assertEqual(other.result().verdict,
                         "effect_not_detected")

    def test_stricter_alpha_needs_more_wins(self):
        loose = feed(PairedSPRT(alpha=0.10), wins=20, losses=0)
        strict = feed(PairedSPRT(alpha=0.01), wins=20, losses=0)
        self.assertLess(loose.tasks_examined,
                        strict.tasks_examined)


class PairedReportTests(unittest.TestCase):
    def test_early_stop_saves_tasks(self):
        baseline = report("base", "F" * 11 + "P" * 89)
        candidate = report("cand", "P" * 100)
        result = sprt_paired(baseline, candidate)
        self.assertEqual(result.decision, "accept_h1")
        self.assertEqual(result.verdict, "improvement_detected")
        self.assertEqual(result.tasks_examined, 11)
        self.assertEqual(result.tasks_saved, 89)
        self.assertTrue(result.stopped_early)
        self.assertIn("stopped early", result.summary())

    def test_outcomes_past_the_stop_are_not_read(self):
        # Eleven fixes, then ninety regressions. The test stops at
        # the boundary and the later flips never enter the result.
        baseline = report("base", "F" * 11 + "P" * 90)
        candidate = report("cand", "P" * 11 + "F" * 90)
        result = sprt_paired(baseline, candidate)
        self.assertEqual(result.wins, 11)
        self.assertEqual(result.losses, 0)

    def test_no_decision_is_inconclusive_not_a_verdict(self):
        baseline = report("base", "FP" * 10)
        candidate = report("cand", "PF" * 10)
        result = sprt_paired(baseline, candidate)
        self.assertEqual(result.decision, "continue")
        self.assertEqual(result.verdict, "inconclusive")
        self.assertFalse(result.truncated)
        self.assertEqual(result.tasks_saved, 0)

    def test_accept_h0_wording_is_not_proof_of_no_effect(self):
        baseline = report("base", "P" * 20)
        candidate = report("cand", "F" * 5 + "P" * 15)
        result = sprt_paired(baseline, candidate)
        self.assertEqual(result.decision, "accept_h0")
        self.assertIn("not proof of no effect", result.summary())

    def test_max_tasks_truncates_replay(self):
        baseline = report("base", "F" * 50)
        candidate = report("cand", "P" * 50)
        result = sprt_paired(baseline, candidate, max_tasks=5)
        self.assertTrue(result.truncated)
        self.assertEqual(result.tasks_examined, 5)
        self.assertEqual(result.verdict, "inconclusive")

    def test_mismatched_reports_refused(self):
        base = report("base", "PFPF")
        with self.assertRaises(ValueError):
            sprt_paired(base, report("cand", "PFPF", suite="other"))
        with self.assertRaises(ValueError):
            sprt_paired(base, report("cand", "PFPF", version="2"))
        with self.assertRaises(ValueError):
            sprt_paired(base, report("cand", "PFP"))
        with self.assertRaises(ValueError):
            sprt_paired(base, report(
                "cand", "PFPF", weights=[2.0, 1.0, 1.0, 1.0]))
        with self.assertRaises(ValueError):
            sprt_paired(report("base", ""), report("cand", ""))

    def test_duplicate_task_ids_refused(self):
        base = report("base", "PF")
        base.outcomes[1].task_id = "t0"
        with self.assertRaises(ValueError):
            sprt_paired(base, report("cand", "PF"))

    def test_non_uniform_weights_warn(self):
        weights = [3.0] + [1.0] * 10
        baseline = report("base", "F" * 11, weights=weights)
        candidate = report("cand", "P" * 11, weights=weights)
        result = sprt_paired(baseline, candidate)
        self.assertTrue(any("unweighted" in w
                            for w in result.warnings))

    def test_task_order_is_baseline_order(self):
        # Candidate outcomes shuffled in the file still pair by id,
        # and examination follows baseline order.
        baseline = report("base", "F" * 11 + "P" * 9)
        candidate = report("cand", "P" * 20)
        candidate.outcomes.reverse()
        result = sprt_paired(baseline, candidate)
        self.assertEqual(result.tasks_examined, 11)


class SimulationTests(unittest.TestCase):
    """Seeded simulations of the flip stream the test assumes.

    Bounds carry sampling slack around the nominal rates; the seed
    makes each run reproducible. These check the boundary
    arithmetic end to end, not any real system.
    """

    def simulate(self, theta, trials=4000, seed=11):
        rng = random.Random(seed)
        accepted = 0
        discordant = []
        for _ in range(trials):
            test = PairedSPRT()
            while not test.finished:
                win = rng.random() < theta
                test.update(not win, win)
            accepted += test.decision == "accept_h1"
            discordant.append(test.discordant)
        return accepted / trials, statistics.fmean(discordant)

    def test_type_one_rate_at_nominal_alpha(self):
        rate, mean_discordant = self.simulate(0.5)
        # Nominal alpha 0.05; Wald overshoot makes the true rate a
        # little lower, sampling noise a little either way.
        self.assertLessEqual(rate, 0.062)
        self.assertGreater(rate, 0.02)
        self.assertLess(mean_discordant, 45)

    def test_power_at_theta1_and_sample_saving(self):
        rate, mean_discordant = self.simulate(0.65)
        # Nominal power 0.80 at beta 0.20.
        self.assertGreaterEqual(rate, 0.77)
        # Against 67 flipped tasks for a fixed-sample test at the
        # same error rates, sequential stopping decides sooner on
        # average. Wald approximation says 41.7, overshoot adds a
        # few.
        self.assertLess(mean_discordant, 55)
        self.assertLess(mean_discordant,
                        plan_sprt().fixed_sample_discordant)

    def test_half_size_effect_is_usually_missed(self):
        # The stated limit: theta 0.575 sits halfway to theta1 and
        # the test, by its contract, accepts H1 well under half
        # the time. Detecting it needs a smaller theta1 and the
        # larger sample that comes with it.
        rate, _ = self.simulate(0.575, trials=2000)
        self.assertLess(rate, 0.5)
        self.assertGreater(rate, 0.2)

    def test_peeking_at_fixed_sample_p_inflates_false_alarms(self):
        # The failure the SPRT exists to prevent: check a one-sided
        # binomial p-value after every flip, stop at the first
        # p under 0.05, cap at the fixed-sample size. Under H0 the
        # false alarm rate lands far above 0.05.
        rng = random.Random(11)
        trials = 1000
        hits = 0
        for _ in range(trials):
            wins = 0
            for n in range(1, 68):
                wins += rng.random() < 0.5
                p_value = sum(math.comb(n, i)
                              for i in range(wins, n + 1)) / 2 ** n
                if p_value < 0.05:
                    hits += 1
                    break
        self.assertGreater(hits / trials, 0.12)


class OutputTests(unittest.TestCase):
    def result(self):
        return sprt_paired(report("base", "F" * 11 + "P" * 9),
                           report("cand", "P" * 20))

    def test_to_dict_is_json_ready(self):
        payload = self.result().to_dict()
        json.dumps(payload)
        self.assertEqual(payload["decision"], "accept_h1")
        self.assertEqual(payload["tasks_saved"], 9)
        self.assertTrue(payload["stopped_early"])

    def test_summary_and_markdown_name_the_facts(self):
        result = self.result()
        self.assertIn("11 candidate-only passes", result.summary())
        markdown = sprt_markdown(result)
        self.assertIn("# Sequential test: improvement", markdown)
        self.assertIn("| Tasks not examined | 9 |", markdown)


class CliTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli_main(argv)
        return code, out.getvalue(), err.getvalue()

    def write_pair(self, directory, baseline_pattern,
                   candidate_pattern):
        paths = []
        for name, pattern in (("base", baseline_pattern),
                              ("cand", candidate_pattern)):
            path = Path(directory) / f"{name}.json"
            report(name, pattern).save(path)
            paths.append(str(path))
        return paths

    def test_sprt_command(self):
        with tempfile.TemporaryDirectory() as directory:
            base, cand = self.write_pair(
                directory, "F" * 11 + "P" * 9, "P" * 20)
            code, out, _ = self.run_cli(
                ["sprt", "--baseline", base, "--candidate", cand])
            self.assertEqual(code, 0)
            self.assertIn("improvement detected", out)
            self.assertIn("stopped early", out)

    def test_sprt_json_includes_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            base, cand = self.write_pair(
                directory, "F" * 11 + "P" * 9, "P" * 20)
            code, out, _ = self.run_cli([
                "sprt", "--baseline", base, "--candidate", cand,
                "--json", "--discordance-rate", "0.2"])
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["decision"], "accept_h1")
            self.assertEqual(
                payload["plan"]["fixed_sample_discordant"], 67)
            self.assertAlmostEqual(
                payload["plan"]["implied_pass_rate_delta"], 0.06)

    def test_sprt_markdown_out(self):
        with tempfile.TemporaryDirectory() as directory:
            base, cand = self.write_pair(
                directory, "F" * 11 + "P" * 9, "P" * 20)
            target = Path(directory) / "sprt.md"
            code, _, _ = self.run_cli([
                "sprt", "--baseline", base, "--candidate", cand,
                "--markdown", "--out", str(target)])
            self.assertEqual(code, 0)
            self.assertIn("# Sequential test",
                          target.read_text())

    def test_fail_on_accept_h1_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            # Candidate regresses on the first eleven tasks.
            base, cand = self.write_pair(
                directory, "P" * 20, "F" * 11 + "P" * 9)
            code, out, _ = self.run_cli([
                "sprt", "--baseline", base, "--candidate", cand,
                "--direction", "regression",
                "--fail-on-accept-h1"])
            self.assertEqual(code, 1)
            self.assertIn("regression detected", out)
            code, _, _ = self.run_cli([
                "sprt", "--baseline", base, "--candidate", cand,
                "--direction", "regression"])
            self.assertEqual(code, 0)

    def test_sprt_input_error_exit_two(self):
        with tempfile.TemporaryDirectory() as directory:
            base, cand = self.write_pair(directory, "PF", "PF")
            code, _, err = self.run_cli([
                "sprt", "--baseline", base, "--candidate", cand,
                "--theta1", "0.5"])
            self.assertEqual(code, 2)
            self.assertIn("theta1", err)


if __name__ == "__main__":
    unittest.main()
