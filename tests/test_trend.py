import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval.runner import RunReport, TaskOutcome
from agent_eval.trend import summarise_trend, trend_markdown

ROOT = Path(__file__).resolve().parents[1]


def report(agent, passed_count, tasks=40, suite="demo", version="1",
           created_at=""):
    """First passed_count tasks pass, the rest fail."""
    return RunReport(
        suite_name=suite, suite_version=version, agent_name=agent,
        created_at=created_at,
        outcomes=[
            TaskOutcome(task_id=f"t{i}", passed=i < passed_count,
                        score=1.0 if i < passed_count else 0.0,
                        weight=1.0, grader="exact", reason="")
            for i in range(tasks)
        ],
    )


def sequence(counts, **kwargs):
    return [report(f"v{j + 1}", count, **kwargs)
            for j, count in enumerate(counts)]


class TestSummariseTrend(unittest.TestCase):
    def test_slow_decline_no_single_step_shows_is_caught(self):
        # Two tasks lost per run on a 40 task suite. Every adjacent
        # step is a 0.05 move, well inside noise for a pairwise
        # gate, but the ordering of eight runs is not shuffling.
        result = summarise_trend(sequence([38, 36, 34, 32, 30, 28, 26, 24]))
        self.assertEqual(result.verdict, "declining")
        self.assertAlmostEqual(result.slope_per_run, -0.05)
        self.assertAlmostEqual(result.projected_change, -0.35)
        self.assertLess(result.permutation_p, 0.05)
        self.assertAlmostEqual(result.largest_step_delta, -0.05)
        self.assertIn("verdict: declining", result.summary())

    def test_slow_improvement_is_caught(self):
        result = summarise_trend(sequence([24, 26, 28, 30, 32, 34, 36, 38]))
        self.assertEqual(result.verdict, "improving")
        self.assertAlmostEqual(result.slope_per_run, 0.05)
        self.assertTrue(result.improving_tasks)
        self.assertEqual(result.declining_tasks, [])

    def test_noisy_flat_sequence_is_not_a_trend(self):
        result = summarise_trend(sequence([30, 32, 29, 31, 30, 32, 29, 31]))
        self.assertEqual(result.verdict, "no_clear_trend")
        self.assertGreater(result.permutation_p, 0.5)

    def test_one_bad_final_run_is_not_a_trend(self):
        # Seven flat runs and one collapse. The linear slope points
        # down, but the Theil-Sen slope is zero and shuffling puts
        # the bad run at an end a quarter of the time. That is an
        # incident to investigate, not evidence of drift.
        result = summarise_trend(sequence([36] * 7 + [20]))
        self.assertEqual(result.verdict, "no_clear_trend")
        self.assertEqual(result.slope_per_run, 0.0)
        self.assertLess(result.linear_slope_per_run, 0.0)
        self.assertAlmostEqual(result.largest_step_delta, -0.4)
        self.assertEqual(result.largest_step_from_run, 7)

    def test_step_change_reports_the_step(self):
        result = summarise_trend(sequence([36, 36, 36, 36, 24, 24, 24, 24]))
        self.assertEqual(result.verdict, "declining")
        self.assertAlmostEqual(result.largest_step_delta, -0.3)
        self.assertEqual(result.largest_step_from_run, 4)

    def test_identical_runs_have_p_one(self):
        result = summarise_trend(sequence([30] * 6))
        self.assertEqual(result.permutation_p, 1.0)
        self.assertEqual(result.verdict, "no_clear_trend")
        self.assertEqual(result.slope_per_run, 0.0)

    def test_declining_tasks_are_named_worst_first(self):
        result = summarise_trend(sequence([38, 36, 34, 32, 30, 28, 26, 24]))
        declining_ids = [t.task_id for t in result.declining_tasks]
        # Tasks t24 to t37 stop passing at some point in the window.
        self.assertEqual(set(declining_ids),
                         {f"t{i}" for i in range(24, 38)})
        scores = [t.trend_score for t in result.declining_tasks]
        self.assertEqual(scores, sorted(scores))
        self.assertIn("declining tasks (14)", result.summary())

    def test_too_few_runs_is_an_error_not_a_verdict(self):
        # Four runs floor at a two-sided p of 0.083, so at 95%
        # confidence no ordering could earn a verdict. Refuse.
        with self.assertRaises(ValueError):
            summarise_trend(sequence([38, 36, 34, 32]))
        # At 90% the same four runs can reach the level.
        result = summarise_trend(sequence([38, 36, 34, 32]),
                                 confidence=0.90)
        self.assertEqual(result.runs, 4)
        # Three runs are never a trend, at any level.
        with self.assertRaises(ValueError):
            summarise_trend(sequence([38, 36, 34]), confidence=0.50)

    def test_stricter_level_needs_more_runs(self):
        with self.assertRaises(ValueError):
            summarise_trend(sequence([38, 37, 36, 35, 34, 33]),
                            confidence=0.999)

    def test_permutations_must_resolve_the_level(self):
        with self.assertRaises(ValueError):
            summarise_trend(sequence([38, 36, 34, 32, 30]),
                            permutations=50)
        with self.assertRaises(ValueError):
            summarise_trend(sequence([38, 36, 34, 32, 30]),
                            confidence=0.999, permutations=500)

    def test_invalid_confidence(self):
        with self.assertRaises(ValueError):
            summarise_trend(sequence([38, 36, 34, 32, 30]),
                            confidence=1.0)

    def test_suite_mismatch_is_an_error(self):
        reports = sequence([38, 36, 34, 32, 30])
        reports[-1].suite_version = "2"
        with self.assertRaises(ValueError):
            summarise_trend(reports)

    def test_task_set_mismatch_is_an_error(self):
        reports = sequence([38, 36, 34, 32, 30])
        reports[-1].outcomes.pop()
        with self.assertRaises(ValueError):
            summarise_trend(reports)

    def test_out_of_order_timestamps_are_an_error(self):
        reports = [
            report(f"v{j + 1}", count,
                   created_at=f"2026-12-{20 - j:02d}T00:00:00+00:00")
            for j, count in enumerate([24, 26, 28, 30, 32])
        ]
        with self.assertRaises(ValueError):
            summarise_trend(reports)

    def test_ordered_timestamps_are_accepted(self):
        reports = [
            report(f"v{j + 1}", count,
                   created_at=f"2026-12-{10 + j:02d}T00:00:00+00:00")
            for j, count in enumerate([24, 26, 28, 30, 32])
        ]
        self.assertEqual(summarise_trend(reports).verdict, "improving")

    def test_deterministic_for_a_seed(self):
        reports = sequence([38, 35, 36, 33, 31, 30, 28, 27])
        first = summarise_trend(reports, seed=11)
        second = summarise_trend(reports, seed=11)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_p_value_never_reports_zero(self):
        result = summarise_trend(sequence([38, 36, 34, 32, 30, 28, 26, 24]),
                                 permutations=100)
        self.assertGreaterEqual(result.permutation_p, 1 / 101)

    def test_to_dict_and_markdown(self):
        result = summarise_trend(sequence([38, 36, 34, 32, 30, 28, 26, 24]))
        payload = result.to_dict()
        self.assertEqual(payload["verdict"], "declining")
        self.assertEqual(len(payload["pass_rates"]), 8)
        self.assertEqual(len(payload["pass_rate_cis"]), 8)
        json.dumps(payload)  # must stay JSON serialisable
        markdown = trend_markdown(result)
        self.assertIn("| 1 | v1 | 0.950 |", markdown)
        self.assertIn("declining", markdown)


class TestTrendCli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "agent_eval", *args],
            cwd=ROOT, capture_output=True, text=True,
            env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})

    def write_sequence(self, directory, counts):
        paths = []
        for j, count in enumerate(counts):
            path = Path(directory) / f"run{j + 1}.json"
            report(f"v{j + 1}", count).save(path)
            paths.append(str(path))
        return paths

    def test_trend_command_reports_decline(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.write_sequence(tmp, [38, 36, 34, 32, 30, 28, 26, 24])
            proc = self.run_cli("trend", "--inputs", *paths)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("verdict: declining", proc.stdout)

    def test_fail_on_decline_exits_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.write_sequence(tmp, [38, 36, 34, 32, 30, 28, 26, 24])
            proc = self.run_cli("trend", "--inputs", *paths,
                                "--fail-on-decline")
            self.assertEqual(proc.returncode, 1, proc.stderr)

    def test_flat_sequence_passes_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.write_sequence(tmp, [30, 32, 29, 31, 30, 32, 29, 31])
            proc = self.run_cli("trend", "--inputs", *paths,
                                "--fail-on-decline")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("no_clear_trend", proc.stdout)

    def test_trend_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.write_sequence(tmp, [38, 36, 34, 32, 30, 28, 26, 24])
            proc = self.run_cli("trend", "--inputs", *paths, "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["verdict"], "declining")
            proc = self.run_cli("trend", "--inputs", *paths, "--markdown")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("| Run | Agent |", proc.stdout)

    def test_too_few_runs_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.write_sequence(tmp, [38, 36, 34])
            proc = self.run_cli("trend", "--inputs", *paths)
            self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
