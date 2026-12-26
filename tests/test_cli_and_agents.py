import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval import AGENTS, load_suite, run_seeded_faults, run_suite
from agent_eval.cli import main
from agent_eval.models import AgentInput

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "examples" / "suites" / "smoke.json"


def run_cli(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class TestExampleAgents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = load_suite(SMOKE)

    def test_good_passes_smoke(self):
        report = run_suite(AGENTS["good"], self.suite, agent_name="good")
        self.assertEqual(report.passed, report.total)
        self.assertEqual(report.total, 15)

    def test_bad_fails_smoke(self):
        report = run_suite(AGENTS["bad"], self.suite, agent_name="bad")
        self.assertEqual(report.passed, 0)

    def test_empty_fails_smoke(self):
        report = run_suite(AGENTS["empty"], self.suite, agent_name="empty")
        self.assertEqual(report.passed, 0)

    def test_expensive_matches_good_answers_at_higher_cost(self):
        good = run_suite(AGENTS["good"], self.suite, agent_name="good")
        pricey = run_suite(AGENTS["expensive"], self.suite, agent_name="expensive")
        self.assertEqual(pricey.passed, good.passed)
        self.assertGreater(pricey.accounting().total_cost_usd,
                           good.accounting().total_cost_usd * 50)

    def test_good_agent_arithmetic_generalises(self):
        task = AgentInput(task_id="x", prompt="What is 6 * 7?")
        self.assertEqual(AGENTS["good"](task).output, "42")

    def test_good_agent_unknown_question(self):
        task = AgentInput(task_id="x", prompt="What is the meaning of life?")
        self.assertEqual(AGENTS["good"](task).output, "I do not know.")


class TestSeededFaults(unittest.TestCase):
    def test_all_faults_caught(self):
        result = run_seeded_faults()
        self.assertEqual(result["missed"], [])
        self.assertEqual(result["caught"], result["total"])
        self.assertGreaterEqual(result["total"], 25)


class TestCli(unittest.TestCase):
    def test_validate(self):
        code, out, _ = run_cli(["validate", "--suite", str(SMOKE)])
        self.assertEqual(code, 0)
        self.assertIn("15 tasks, valid", out)

    def test_run_good_and_write_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            traces_path = Path(tmp) / "traces.jsonl"
            md_path = Path(tmp) / "report.md"
            code, out, _ = run_cli([
                "run", "--suite", str(SMOKE), "--agent", "good",
                "--out", str(report_path), "--traces", str(traces_path),
                "--markdown", str(md_path)])
            self.assertEqual(code, 0)
            self.assertIn("15/15 passed", out)
            data = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["passed"], 15)
            self.assertEqual(len(traces_path.read_text(encoding="utf-8").splitlines()), 15)
            self.assertIn("Eval report", md_path.read_text(encoding="utf-8"))

    def test_run_bad_exits_zero_without_floor(self):
        code, out, _ = run_cli(["run", "--suite", str(SMOKE), "--agent", "bad"])
        self.assertEqual(code, 0)
        self.assertIn("0/15 passed", out)

    def test_run_fail_under(self):
        code, _, err = run_cli(["run", "--suite", str(SMOKE), "--agent", "bad",
                                "--fail-under", "0.5"])
        self.assertEqual(code, 1)
        self.assertIn("below floor", err)

    def test_run_unknown_agent(self):
        code, _, err = run_cli(["run", "--suite", str(SMOKE), "--agent", "nope"])
        self.assertEqual(code, 2)
        self.assertIn("unknown agent", err)

    def test_run_missing_suite(self):
        code, _, err = run_cli(["run", "--suite", "nope.json", "--agent", "good"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def _saved_reports(self, tmp):
        base = Path(tmp) / "base.json"
        cand = Path(tmp) / "cand.json"
        run_cli(["run", "--suite", str(SMOKE), "--agent", "good",
                 "--out", str(base)])
        run_cli(["run", "--suite", str(SMOKE), "--agent", "bad",
                 "--out", str(cand)])
        return base, cand

    def test_compare_gate_fails_on_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, cand = self._saved_reports(tmp)
            code, out, _ = run_cli(["compare", "--baseline", str(base),
                                    "--candidate", str(cand)])
        self.assertEqual(code, 1)
        self.assertIn("gate FAILED", out)
        self.assertIn("newly failing", out)

    def test_compare_gate_passes_for_same_agent(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, _ = self._saved_reports(tmp)
            code, out, _ = run_cli(["compare", "--baseline", str(base),
                                    "--candidate", str(base)])
        self.assertEqual(code, 0)
        self.assertIn("gate PASSED", out)

    def test_compare_json_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, cand = self._saved_reports(tmp)
            code, out, _ = run_cli(["compare", "--baseline", str(base),
                                    "--candidate", str(cand), "--json"])
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out)["passed"])

    def test_report_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, _ = self._saved_reports(tmp)
            code, out, _ = run_cli(["report", "--input", str(base)])
        self.assertEqual(code, 0)
        self.assertIn("# Eval report: good", out)

    def test_leaderboard_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, cand = self._saved_reports(tmp)
            code, out, _ = run_cli(["leaderboard", "--inputs",
                                    str(cand), str(base)])
        self.assertEqual(code, 0)
        self.assertIn("| 1 | good |", out)
        self.assertIn("| 2 | bad |", out)

    def test_benchmark_command(self):
        code, out, _ = run_cli(["benchmark"])
        self.assertEqual(code, 0)
        self.assertIn("caught", out)

    def test_demo_command_grades_example_agents(self):
        code, out, _ = run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("good on smoke v1: 15/15 passed", out)
        self.assertIn("bad on smoke v1: 0/15 passed", out)
        self.assertIn("expensive on smoke v1: 15/15 passed", out)
        self.assertIn("gate FAILED:", out)
        self.assertIn("cost rose 9900.0%", out)

    def test_demo_suite_out_writes_a_loadable_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            written = Path(tmp) / "smoke.json"
            code, out, _ = run_cli(["demo", "--suite-out", str(written)])
            self.assertEqual(code, 0)
            self.assertIn(f"wrote bundled suite to {written}", out)
            suite = load_suite(written)
            self.assertEqual(suite.name, "smoke")
            self.assertEqual(len(suite.tasks), 15)

    def test_bundled_suite_matches_the_example_suite(self):
        # The demo grades the bundled copy and the docs grade the
        # example copy. If they drift, the documented numbers stop
        # matching the demo, so the copies must stay identical.
        from agent_eval.demo import bundled_suite_text
        self.assertEqual(json.loads(bundled_suite_text()),
                         json.loads(SMOKE.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
