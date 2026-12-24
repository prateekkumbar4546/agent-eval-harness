import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval.accounting import PriceTable, percentile, summarise
from agent_eval.models import AgentResult, Suite, Task
from agent_eval.runner import RunReport, read_traces, run_suite
from agent_eval.suites import SuiteError, load_suite, save_suite, suite_from_dict, validate_suite

ROOT = Path(__file__).resolve().parents[1]


def make_suite(tasks=None, defaults=None):
    return Suite(name="demo", version="1", defaults=defaults or {}, tasks=tasks or [
        Task(id="a", prompt="say yes", expected="yes",
             grader={"type": "exact"}, tags=["basic"]),
        Task(id="b", prompt="say no", expected="no",
             grader={"type": "exact"}, tags=["basic", "negation"], weight=2.0),
    ])


class TestRunner(unittest.TestCase):
    def test_string_agent(self):
        report = run_suite(lambda task: "yes" if task.task_id == "a" else "no",
                           make_suite(), agent_name="echo")
        self.assertEqual(report.passed, 2)
        self.assertEqual(report.pass_rate, 1.0)
        self.assertEqual(report.weighted_score, 1.0)

    def test_agent_never_sees_expected(self):
        seen = []

        def spy(task):
            seen.append(task)
            return "yes"

        run_suite(spy, make_suite())
        self.assertFalse(hasattr(seen[0], "expected"))
        self.assertFalse(hasattr(seen[0], "grader"))

    def test_dict_agent_result(self):
        report = run_suite(
            lambda task: {"output": "yes", "input_tokens": 10,
                          "output_tokens": 5, "latency_ms": 12.0},
            make_suite())
        outcome = report.outcome("a")
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.input_tokens, 10)
        self.assertEqual(outcome.latency_ms, 12.0)

    def test_agent_exception_fails_task_not_run(self):
        def flaky(task):
            if task.task_id == "a":
                raise RuntimeError("boom")
            return "no"

        report = run_suite(flaky, make_suite())
        self.assertEqual(report.total, 2)
        self.assertFalse(report.outcome("a").passed)
        self.assertIn("boom", report.outcome("a").error)
        self.assertTrue(report.outcome("b").passed)

    def test_weighted_score(self):
        report = run_suite(lambda task: "yes", make_suite())
        # Task a (weight 1) passes, task b (weight 2) fails.
        self.assertAlmostEqual(report.weighted_score, 1 / 3)
        self.assertEqual(report.pass_rate, 0.5)

    def test_by_tag_and_grader(self):
        report = run_suite(lambda task: "yes", make_suite())
        self.assertEqual(report.by_tag()["basic"]["passed"], 1)
        self.assertEqual(report.by_tag()["negation"]["pass_rate"], 0.0)
        self.assertEqual(report.by_grader()["exact"]["total"], 2)

    def test_measured_latency_with_fake_clock(self):
        ticks = iter([0.0, 0.25, 1.0, 1.5])
        report = run_suite(lambda task: AgentResult(output="yes"),
                           make_suite(), clock=lambda: next(ticks))
        self.assertEqual(report.outcome("a").latency_ms, 250.0)
        self.assertEqual(report.outcome("b").latency_ms, 500.0)

    def test_reported_latency_wins_over_measured(self):
        report = run_suite(
            lambda task: AgentResult(output="yes", latency_ms=42.0), make_suite())
        self.assertEqual(report.outcome("a").latency_ms, 42.0)

    def test_traces_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "traces.jsonl"
            run_suite(lambda task: "yes", make_suite(),
                      agent_name="echo", trace_path=path)
            traces = read_traces(path)
        self.assertEqual(len(traces), 2)
        self.assertEqual(traces[0]["task_id"], "a")
        self.assertTrue(traces[0]["passed"])
        self.assertFalse(traces[1]["passed"])
        self.assertEqual(traces[0]["agent"], "echo")

    def test_report_round_trip(self):
        report = run_suite(lambda task: "yes", make_suite(), agent_name="echo")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            report.save(path)
            loaded = RunReport.load(path)
        self.assertEqual(loaded.agent_name, "echo")
        self.assertEqual(loaded.passed, report.passed)
        self.assertEqual(loaded.weighted_score, report.weighted_score)
        self.assertEqual(loaded.outcomes[0].task_id, "a")

    def test_headline_mentions_numbers(self):
        report = run_suite(lambda task: "yes", make_suite(), agent_name="echo")
        headline = report.headline()
        self.assertIn("1/2 passed", headline)
        self.assertIn("echo", headline)


class TestAccounting(unittest.TestCase):
    def test_price_table_cost(self):
        prices = PriceTable(input_per_million=1.0, output_per_million=2.0)
        self.assertAlmostEqual(prices.cost(1_000_000, 500_000), 2.0)

    def test_cost_from_prices(self):
        suite = make_suite(defaults={"prices": {"input_per_million": 1.0,
                                                "output_per_million": 1.0}})
        report = run_suite(
            lambda task: AgentResult(output="yes", input_tokens=1000,
                                     output_tokens=1000, latency_ms=10.0),
            suite)
        self.assertAlmostEqual(report.accounting().total_cost_usd, 0.004)
        self.assertEqual(report.accounting().unpriced_tasks, 0)

    def test_reported_cost_wins(self):
        report = run_suite(
            lambda task: AgentResult(output="yes", cost_usd=0.25,
                                     input_tokens=999, latency_ms=1.0),
            make_suite(), prices=PriceTable(100.0, 100.0))
        self.assertAlmostEqual(report.accounting().total_cost_usd, 0.50)

    def test_unpriced_tokens_flagged_not_invented(self):
        report = run_suite(
            lambda task: AgentResult(output="yes", input_tokens=100,
                                     output_tokens=50, latency_ms=1.0),
            make_suite())
        acct = report.accounting()
        self.assertEqual(acct.total_cost_usd, 0.0)
        self.assertEqual(acct.unpriced_tasks, 2)

    def test_cost_per_passed(self):
        report = run_suite(
            lambda task: AgentResult(output="yes", cost_usd=0.30, latency_ms=1.0),
            make_suite())
        self.assertAlmostEqual(report.accounting().cost_per_passed_usd, 0.60)

    def test_cost_per_passed_none_when_nothing_passes(self):
        report = run_suite(lambda task: "maybe", make_suite())
        self.assertIsNone(report.accounting().cost_per_passed_usd)

    def test_percentile(self):
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile([], 95), 0.0)
        self.assertEqual(percentile([5], 95), 5)

    def test_summarise(self):
        stats = summarise([10, 20, 30])
        self.assertEqual(stats["total"], 60)
        self.assertEqual(stats["mean"], 20)
        self.assertEqual(summarise([])["count"], 0)


class TestSuites(unittest.TestCase):
    def test_load_smoke_suite(self):
        suite = load_suite(ROOT / "examples" / "suites" / "smoke.json")
        self.assertEqual(suite.name, "smoke")
        self.assertEqual(len(suite.tasks), 15)
        self.assertEqual(validate_suite(suite), [])

    def test_duplicate_ids_rejected(self):
        data = {"name": "x", "tasks": [
            {"id": "a", "prompt": "p", "grader": {"type": "exact"}},
            {"id": "a", "prompt": "q", "grader": {"type": "exact"}},
        ]}
        with self.assertRaises(SuiteError) as ctx:
            suite_from_dict(data)
        self.assertIn("duplicate", str(ctx.exception))

    def test_unknown_grader_rejected(self):
        data = {"name": "x", "tasks": [
            {"id": "a", "prompt": "p", "grader": {"type": "vibes"}}]}
        with self.assertRaises(SuiteError):
            suite_from_dict(data)

    def test_unknown_invariant_rejected(self):
        data = {"name": "x", "tasks": [
            {"id": "a", "prompt": "p", "grader": {
                "type": "contract", "invariants": [{"kind": "telepathy"}]}}]}
        with self.assertRaises(SuiteError):
            suite_from_dict(data)

    def test_empty_prompt_and_bad_weight_listed_together(self):
        suite = Suite(name="x", tasks=[
            Task(id="a", prompt="", grader={"type": "exact"}, weight=0)])
        problems = validate_suite(suite)
        self.assertEqual(len(problems), 2)

    def test_unknown_task_field_rejected(self):
        data = {"name": "x", "tasks": [
            {"id": "a", "prompt": "p", "grader": {"type": "exact"},
             "answer_key": "yes"}]}
        with self.assertRaises(SuiteError):
            suite_from_dict(data)

    def test_missing_file(self):
        with self.assertRaises(SuiteError):
            load_suite(ROOT / "examples" / "suites" / "nope.json")

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(SuiteError):
                load_suite(path)

    def test_save_and_reload(self):
        suite = make_suite()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            save_suite(suite, path)
            loaded = load_suite(path)
            raw = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded.task_ids(), ["a", "b"])
        self.assertEqual(raw["name"], "demo")


if __name__ == "__main__":
    unittest.main()
