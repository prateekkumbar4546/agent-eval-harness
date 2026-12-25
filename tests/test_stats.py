import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval.runner import RunReport, TaskOutcome
from agent_eval.stats import (
    compare_statistically,
    mcnemar_exact_p,
    summarise_repeated,
    wilson_interval,
)

ROOT = Path(__file__).resolve().parents[1]


def report(agent, pattern, suite="demo", version="1"):
    """pattern: string of P/F, one char per task t0..tn."""
    return RunReport(
        suite_name=suite, suite_version=version, agent_name=agent,
        outcomes=[
            TaskOutcome(task_id=f"t{i}", passed=(c == "P"),
                        score=1.0 if c == "P" else 0.0, weight=1.0,
                        grader="exact", reason="")
            for i, c in enumerate(pattern)
        ],
    )


class TestWilson(unittest.TestCase):
    def test_all_pass_interval(self):
        lo, hi = wilson_interval(15, 15)
        self.assertAlmostEqual(lo, 0.796, places=3)
        self.assertEqual(hi, 1.0)

    def test_none_pass_interval(self):
        lo, hi = wilson_interval(0, 15)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.204, places=3)

    def test_interval_contains_estimate_and_shrinks_with_n(self):
        lo_small, hi_small = wilson_interval(8, 10)
        lo_big, hi_big = wilson_interval(800, 1000)
        self.assertLess(lo_small, 0.8)
        self.assertGreater(hi_small, 0.8)
        self.assertLess(hi_big - lo_big, hi_small - lo_small)

    def test_higher_confidence_is_wider(self):
        lo90, hi90 = wilson_interval(50, 100, confidence=0.90)
        lo99, hi99 = wilson_interval(50, 100, confidence=0.99)
        self.assertLess(lo99, lo90)
        self.assertGreater(hi99, hi90)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            wilson_interval(5, 4)
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)
        with self.assertRaises(ValueError):
            wilson_interval(1, 2, confidence=1.0)


class TestMcNemar(unittest.TestCase):
    def test_all_flips_one_way(self):
        self.assertAlmostEqual(mcnemar_exact_p(10, 0), 2 * 0.5 ** 10)

    def test_balanced_flips(self):
        self.assertEqual(mcnemar_exact_p(5, 5), 1.0)

    def test_no_discordant_pairs(self):
        self.assertEqual(mcnemar_exact_p(0, 0), 1.0)

    def test_symmetric(self):
        self.assertEqual(mcnemar_exact_p(9, 1), mcnemar_exact_p(1, 9))
        self.assertLess(mcnemar_exact_p(9, 1), 0.05)


class TestCompareStatistically(unittest.TestCase):
    def test_large_regression_is_significant(self):
        base = report("base", "P" * 38 + "FF")
        cand = report("cand", "P" * 20 + "F" * 20)
        result = compare_statistically(base, cand, resamples=1000, seed=7)
        self.assertEqual(result.verdict, "regression")
        self.assertEqual(len(result.regressions), 18)
        self.assertEqual(result.improvements, [])
        self.assertAlmostEqual(result.pass_rate_delta, -0.45)
        self.assertLess(result.delta_ci[1], 0.0)
        self.assertLess(result.mcnemar_p, 0.001)

    def test_one_flip_in_forty_is_inconclusive(self):
        base = report("base", "P" * 40)
        cand = report("cand", "P" * 39 + "F")
        result = compare_statistically(base, cand, resamples=1000, seed=7)
        self.assertEqual(result.verdict, "inconclusive")
        self.assertEqual(result.regressions, ["t39"])
        self.assertLessEqual(result.delta_ci[0], 0.0)
        self.assertGreaterEqual(result.delta_ci[1], 0.0)

    def test_large_improvement_is_significant(self):
        base = report("base", "P" * 10 + "F" * 30)
        cand = report("cand", "P" * 35 + "F" * 5)
        result = compare_statistically(base, cand, resamples=1000, seed=7)
        self.assertEqual(result.verdict, "improvement")
        self.assertGreater(result.delta_ci[0], 0.0)
        self.assertEqual(len(result.improvements), 25)

    def test_identical_runs_zero_delta(self):
        run = report("base", "PPFP")
        result = compare_statistically(run, report("cand", "PPFP"),
                                       resamples=200, seed=1)
        self.assertEqual(result.pass_rate_delta, 0.0)
        self.assertEqual(result.delta_ci, (0.0, 0.0))
        self.assertEqual(result.verdict, "inconclusive")
        self.assertEqual(result.unchanged_pass, 3)
        self.assertEqual(result.unchanged_fail, 1)

    def test_deterministic_for_a_seed(self):
        base = report("base", "P" * 30 + "F" * 10)
        cand = report("cand", "P" * 25 + "F" * 15)
        first = compare_statistically(base, cand, resamples=500, seed=42)
        second = compare_statistically(base, cand, resamples=500, seed=42)
        self.assertEqual(first.delta_ci, second.delta_ci)
        self.assertEqual(first.score_delta_ci, second.score_delta_ci)

    def test_wilson_intervals_reported(self):
        base = report("base", "P" * 15)
        cand = report("cand", "F" * 15)
        result = compare_statistically(base, cand, resamples=200, seed=1)
        self.assertAlmostEqual(result.baseline_ci[0], 0.796, places=3)
        self.assertAlmostEqual(result.candidate_ci[1], 0.204, places=3)
        data = result.to_dict()
        self.assertEqual(data["verdict"], "regression")
        self.assertEqual(data["tasks"], 15)

    def test_mismatched_suites_rejected(self):
        with self.assertRaises(ValueError):
            compare_statistically(report("a", "PP"),
                                  report("b", "PP", version="2"))
        with self.assertRaises(ValueError):
            compare_statistically(report("a", "PP"), report("b", "PPP"))

    def test_invalid_resamples_and_confidence(self):
        with self.assertRaises(ValueError):
            compare_statistically(report("a", "PP"), report("b", "PP"),
                                  resamples=10)
        with self.assertRaises(ValueError):
            compare_statistically(report("a", "PP"), report("b", "PP"),
                                  confidence=0.0)


class TestRepeatedRuns(unittest.TestCase):
    def test_flaky_tasks_flagged(self):
        runs = [report("a", "PPF"), report("a", "PFP"), report("a", "PPF")]
        summary = summarise_repeated(runs)
        self.assertEqual(summary.runs, 3)
        self.assertEqual(summary.flaky_tasks, ["t1", "t2"])
        self.assertEqual(summary.always_pass, ["t0"])
        self.assertEqual(summary.always_fail, [])
        by_id = {t.task_id: t for t in summary.tasks}
        self.assertAlmostEqual(by_id["t1"].pass_rate, 2 / 3)
        self.assertTrue(by_id["t1"].flaky)
        self.assertFalse(by_id["t0"].flaky)

    def test_pass_rate_spread(self):
        runs = [report("a", "PPPP"), report("a", "PPFF")]
        summary = summarise_repeated(runs)
        self.assertAlmostEqual(summary.mean_pass_rate, 0.75)
        self.assertEqual(summary.min_pass_rate, 0.5)
        self.assertEqual(summary.max_pass_rate, 1.0)
        data = summary.to_dict()
        self.assertEqual(data["flaky_tasks"], ["t2", "t3"])

    def test_per_task_wilson_intervals(self):
        runs = [report("a", "PPF"), report("a", "PFP"), report("a", "PPF")]
        summary = summarise_repeated(runs)
        by_id = {t.task_id: t for t in summary.tasks}
        # 3 of 3 is not proof: the 95% interval starts near 0.44.
        lo, hi = by_id["t0"].pass_rate_ci
        self.assertAlmostEqual(lo, 0.439, places=3)
        self.assertEqual(hi, 1.0)
        # 2 of 3 spans most of the range.
        lo, hi = by_id["t1"].pass_rate_ci
        self.assertAlmostEqual(lo, 0.208, places=3)
        self.assertAlmostEqual(hi, 0.939, places=3)
        self.assertGreater(hi - lo, 0.7)
        data = summary.to_dict()
        self.assertEqual(data["confidence"], 0.95)
        self.assertEqual(data["tasks"][1]["pass_rate_ci"],
                         [round(lo, 6), round(hi, 6)])
        self.assertIn("95% Wilson 0.208 to 0.939", summary.summary())

    def test_same_rate_more_runs_narrows_interval(self):
        few = summarise_repeated(
            [report("a", "P"), report("a", "P"), report("a", "F")])
        many = summarise_repeated(
            [report("a", "P")] * 66 + [report("a", "F")] * 34)
        few_ci = few.tasks[0].pass_rate_ci
        many_ci = many.tasks[0].pass_rate_ci
        self.assertAlmostEqual(few.tasks[0].pass_rate, 2 / 3)
        self.assertAlmostEqual(many.tasks[0].pass_rate, 0.66)
        self.assertLess(many_ci[1] - many_ci[0], few_ci[1] - few_ci[0])
        self.assertLess(many_ci[1] - many_ci[0], 0.2)

    def test_confidence_widens_interval_and_is_validated(self):
        runs = [report("a", "PP"), report("a", "PF")]
        narrow = summarise_repeated(runs, confidence=0.90).tasks[1]
        wide = summarise_repeated(runs, confidence=0.99).tasks[1]
        self.assertLess(wide.pass_rate_ci[0], narrow.pass_rate_ci[0])
        self.assertGreater(wide.pass_rate_ci[1], narrow.pass_rate_ci[1])
        for bad in (0.0, 1.0, 1.5):
            with self.assertRaises(ValueError):
                summarise_repeated(runs, confidence=bad)

    def test_needs_two_runs_and_matching_tasks(self):
        with self.assertRaises(ValueError):
            summarise_repeated([report("a", "PP")])
        with self.assertRaises(ValueError):
            summarise_repeated([report("a", "PP"), report("a", "PPP")])
        with self.assertRaises(ValueError):
            summarise_repeated([report("a", "PP"),
                                report("a", "PP", suite="other")])


class TestCliStats(unittest.TestCase):
    def run_cli(self, *args):
        env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
        return subprocess.run(
            [sys.executable, "-m", "agent_eval", *args],
            capture_output=True, text=True, cwd=ROOT, env=env)

    def test_compare_stats_flag_and_significant_gate(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.json"
            cand = Path(tmp) / "cand.json"
            report("base", "P" * 38 + "FF").save(base)
            report("cand", "P" * 20 + "F" * 20).save(cand)
            proc = self.run_cli(
                "compare", "--baseline", str(base), "--candidate", str(cand),
                "--max-pass-rate-drop", "1", "--max-score-drop", "1",
                "--allow-new-failures", "--stats", "--resamples", "500")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("verdict: regression", proc.stdout)
            self.assertIn("Wilson", proc.stdout)
            gated = self.run_cli(
                "compare", "--baseline", str(base), "--candidate", str(cand),
                "--max-pass-rate-drop", "1", "--max-score-drop", "1",
                "--allow-new-failures", "--fail-on-significant-regression",
                "--resamples", "500")
            self.assertEqual(gated.returncode, 1, gated.stderr)

    def test_compare_stats_json(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.json"
            cand = Path(tmp) / "cand.json"
            report("base", "PPPP").save(base)
            report("cand", "PPPF").save(cand)
            proc = self.run_cli(
                "compare", "--baseline", str(base), "--candidate", str(cand),
                "--stats", "--json", "--resamples", "200")
            data = json.loads(proc.stdout)
            self.assertIn("statistics", data)
            self.assertEqual(data["statistics"]["regressions"], ["t3"])

    def test_stability_command(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, pattern in enumerate(["PPF", "PFP", "PPF"]):
                path = Path(tmp) / f"run{i}.json"
                report("a", pattern).save(path)
                paths.append(str(path))
            proc = self.run_cli("stability", "--inputs", *paths)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("flaky tasks: t1, t2", proc.stdout)
            proc = self.run_cli("stability", "--inputs", *paths, "--json")
            data = json.loads(proc.stdout)
            self.assertEqual(data["runs"], 3)
            self.assertIn("pass_rate_ci", data["tasks"][0])
            proc = self.run_cli("stability", "--inputs", *paths,
                                "--confidence", "0.90")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("90% Wilson", proc.stdout)
            proc = self.run_cli("stability", "--inputs", *paths,
                                "--confidence", "1.5")
            self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
