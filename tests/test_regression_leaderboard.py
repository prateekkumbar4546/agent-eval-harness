import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval.leaderboard import leaderboard_markdown, report_markdown
from agent_eval.regression import GateConfig, compare_reports
from agent_eval.runner import RunReport, TaskOutcome


def report(agent, outcomes, suite="demo", version="1"):
    return RunReport(suite_name=suite, suite_version=version,
                     agent_name=agent, outcomes=outcomes)


def outcome(task_id, passed, cost=0.01, latency=100.0, score=None):
    return TaskOutcome(task_id=task_id, passed=passed,
                       score=(1.0 if passed else 0.0) if score is None else score,
                       weight=1.0, grader="exact", reason="",
                       cost_usd=cost, latency_ms=latency)


class TestRegressionGate(unittest.TestCase):
    def setUp(self):
        self.base = report("base", [outcome("a", True), outcome("b", True)])

    def test_identical_run_passes(self):
        result = compare_reports(self.base, report("cand", [outcome("a", True),
                                                            outcome("b", True)]))
        self.assertTrue(result.passed)
        self.assertEqual(result.violations, [])

    def test_new_failure_fails_gate(self):
        cand = report("cand", [outcome("a", True), outcome("b", False)])
        result = compare_reports(self.base, cand)
        self.assertFalse(result.passed)
        self.assertEqual(result.newly_failing, ["b"])

    def test_allowed_drop_with_new_failures_allowed(self):
        cand = report("cand", [outcome("a", True), outcome("b", False)])
        result = compare_reports(self.base, cand, GateConfig(
            max_pass_rate_drop=0.5, max_score_drop=0.5, allow_new_failures=True))
        self.assertTrue(result.passed)

    def test_fixed_tasks_reported(self):
        base = report("base", [outcome("a", True), outcome("b", False)])
        cand = report("cand", [outcome("a", True), outcome("b", True)])
        result = compare_reports(base, cand)
        self.assertTrue(result.passed)
        self.assertEqual(result.fixed, ["b"])

    def test_cost_increase_gate(self):
        cand = report("cand", [outcome("a", True, cost=0.05),
                               outcome("b", True, cost=0.05)])
        result = compare_reports(self.base, cand,
                                 GateConfig(max_cost_increase_frac=0.10))
        self.assertFalse(result.passed)
        self.assertTrue(any("cost rose" in v for v in result.violations))

    def test_cost_gate_off_by_default(self):
        cand = report("cand", [outcome("a", True, cost=9.0),
                               outcome("b", True, cost=9.0)])
        self.assertTrue(compare_reports(self.base, cand).passed)

    def test_latency_increase_gate(self):
        cand = report("cand", [outcome("a", True, latency=500.0),
                               outcome("b", True, latency=500.0)])
        result = compare_reports(self.base, cand,
                                 GateConfig(max_latency_p95_increase_frac=0.20))
        self.assertFalse(result.passed)

    def test_min_pass_rate_floor(self):
        cand = report("cand", [outcome("a", True), outcome("b", False)])
        result = compare_reports(self.base, cand, GateConfig(
            max_pass_rate_drop=None, max_score_drop=None,
            allow_new_failures=True, min_pass_rate=0.9))
        self.assertFalse(result.passed)

    def test_suite_mismatch_is_violation(self):
        cand = report("cand", [outcome("a", True)], suite="other")
        result = compare_reports(self.base, cand)
        self.assertFalse(result.passed)
        self.assertTrue(any("suite mismatch" in v for v in result.violations))

    def test_version_mismatch_is_violation(self):
        cand = report("cand", [outcome("a", True), outcome("b", True)], version="2")
        self.assertFalse(compare_reports(self.base, cand).passed)

    def test_missing_task_is_violation(self):
        cand = report("cand", [outcome("a", True)])
        result = compare_reports(self.base, cand, GateConfig(
            max_pass_rate_drop=None, max_score_drop=None, allow_new_failures=True))
        self.assertFalse(result.passed)
        self.assertTrue(any("missing tasks" in v for v in result.violations))

    def test_deltas(self):
        cand = report("cand", [outcome("a", True, cost=0.02),
                               outcome("b", False, cost=0.02)])
        result = compare_reports(self.base, cand)
        self.assertAlmostEqual(result.deltas["pass_rate"], -0.5)
        self.assertAlmostEqual(result.deltas["cost_usd"], 0.02)

    def test_summary_text(self):
        cand = report("cand", [outcome("a", False), outcome("b", True)])
        self.assertIn("gate FAILED", compare_reports(self.base, cand).summary())
        same = report("cand", [outcome("a", True), outcome("b", True)])
        self.assertEqual(compare_reports(self.base, same).summary(), "gate PASSED")


class TestLeaderboard(unittest.TestCase):
    def test_ranking_by_score_then_cost(self):
        cheap = report("cheap", [outcome("a", True, cost=0.01)])
        pricey = report("pricey", [outcome("a", True, cost=0.99)])
        weak = report("weak", [outcome("a", False, cost=0.001)])
        text = leaderboard_markdown([pricey, weak, cheap])
        lines = [line for line in text.splitlines() if line.startswith("| 1")
                 or line.startswith("| 2") or line.startswith("| 3")]
        self.assertIn("cheap", lines[0])
        self.assertIn("pricey", lines[1])
        self.assertIn("weak", lines[2])

    def test_empty_leaderboard(self):
        text = leaderboard_markdown([])
        self.assertIn("no runs", text)

    def test_pipe_in_agent_name_escaped(self):
        text = leaderboard_markdown([report("a|b", [outcome("a", True)])])
        self.assertIn("a\\|b", text)

    def test_report_markdown_sections(self):
        run = report("agent-x", [outcome("a", True), outcome("b", False)])
        run.outcomes[0].tags = ["basic"]
        text = report_markdown(run)
        self.assertIn("# Eval report: agent-x", text)
        self.assertIn("1/2", text)
        self.assertIn("FAIL", text)
        self.assertIn("## By tag", text)


if __name__ == "__main__":
    unittest.main()
