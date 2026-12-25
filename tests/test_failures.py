import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval import (  # noqa: E402
    FAILURE_CATEGORIES, AgentResult, Suite, Task, ToolCall,
    classify_failure, failures_markdown, load_suite, run_suite,
    summarise_failures,
)
from agent_eval.cli import main as cli_main  # noqa: E402
from agent_eval.runner import RunReport, TaskOutcome  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "examples" / "suites" / "smoke.json"


def outcome(grader="exact", reason="expected 'a', got 'b'", details=None,
            passed=False, weight=1.0, task_id="t1", error=None):
    return TaskOutcome(
        task_id=task_id, passed=passed, score=1.0 if passed else 0.0,
        weight=weight, grader=grader, reason=reason,
        grade_details=details or {}, error=error)


def report(outcomes, agent="a", suite="s", version="1"):
    return RunReport(suite_name=suite, suite_version=version,
                     agent_name=agent, outcomes=outcomes)


class TestClassify(unittest.TestCase):
    def test_passed_outcome_has_no_classification(self):
        self.assertIsNone(classify_failure(outcome(passed=True)))

    def test_agent_crash_is_agent_error_not_wrong_answer(self):
        result = classify_failure(outcome(
            reason="agent raised RuntimeError: boom",
            error="RuntimeError: boom"))
        self.assertEqual(result.primary, "agent_error")
        self.assertEqual(result.categories, ("agent_error",))

    def test_wrong_and_missing_and_malformed(self):
        self.assertEqual(classify_failure(outcome()).primary, "wrong_answer")
        self.assertEqual(classify_failure(outcome(
            grader="contains", reason="missing ['x']",
            details={"found": [], "missing": ["x"]})).primary,
            "missing_content")
        self.assertEqual(classify_failure(outcome(
            grader="numeric", reason="no number found in output",
            details={"expected": 42, "actual": None})).primary,
            "malformed_output")
        self.assertEqual(classify_failure(outcome(
            grader="json", reason="output is not valid JSON")).primary,
            "malformed_output")

    def test_spec_errors_are_not_the_agents_fault(self):
        for grader, reason in [
                ("exact", "unknown grader type 'excat'"),
                ("regex", "invalid pattern: bad"),
                ("contract", "contract is vacuous: it accepts every "
                             "perturbed output tried"),
                ("contains", "grader spec lists nothing to contain")]:
            self.assertEqual(
                classify_failure(outcome(grader=grader, reason=reason)).primary,
                "spec_error", reason)

    def test_forbidden_tool_outranks_sequence(self):
        result = classify_failure(outcome(
            grader="tool_calls", reason="forbidden used ['delete_order']",
            details={"expected": [{"name": "lookup"}], "actual": [],
                     "matched": 0, "forbidden_used": ["delete_order"],
                     "mode": "exact", "max_calls": None}))
        self.assertEqual(result.primary, "forbidden_action")
        self.assertIn("tool_use", result.categories)

    def test_tool_budget_is_budget_exceeded(self):
        result = classify_failure(outcome(
            grader="tool_calls", reason="expected ['a'], got ['a', 'b', 'c']",
            details={"expected": ["a"],
                     "actual": [{"name": "a"}, {"name": "b"}, {"name": "c"}],
                     "matched": 1, "forbidden_used": [],
                     "mode": "subsequence", "max_calls": 2}))
        self.assertEqual(result.primary, "budget_exceeded")

    def test_trajectory_checks_map_by_kind(self):
        result = classify_failure(outcome(
            grader="trajectory", reason="failed: [...]",
            details={"steps": ["plan"], "checks": [
                {"check": "required step 'check' present", "passed": False},
                {"check": "forbidden step 'delete' absent", "passed": False},
                {"check": "at most 4 steps", "passed": False},
            ]}))
        self.assertEqual(result.primary, "forbidden_action")
        self.assertEqual(set(result.categories),
                         {"forbidden_action", "budget_exceeded", "trajectory"})

    def test_contract_invariants_map_by_kind(self):
        result = classify_failure(outcome(
            grader="contract", reason="cost_budget: over",
            details={"invariants": [
                {"kind": "cost_budget", "passed": False, "reason": "over"},
                {"kind": "sum_equals", "passed": False, "reason": "off"},
                {"kind": "keys_required", "passed": True, "reason": ""},
            ]}))
        self.assertEqual(result.primary, "budget_exceeded")
        self.assertEqual(set(result.categories),
                         {"budget_exceeded", "contract_violation"})

    def test_composite_recurses_and_keeps_secondary_causes(self):
        result = classify_failure(outcome(
            grader="all",
            reason="failed sub-graders: ['contains', 'tool_calls']",
            details={"sub": [
                {"passed": False, "score": 0.0, "grader": "contains",
                 "reason": "missing ['refund']",
                 "details": {"found": [], "missing": ["refund"]}},
                {"passed": False, "score": 0.0, "grader": "tool_calls",
                 "reason": "forbidden used ['delete_order']",
                 "details": {"expected": [], "actual": [], "matched": 0,
                             "forbidden_used": ["delete_order"],
                             "mode": "exact", "max_calls": None}},
                {"passed": True, "score": 1.0, "grader": "exact",
                 "reason": "exact match", "details": {}},
            ]}))
        self.assertEqual(result.primary, "forbidden_action")
        self.assertEqual(result.categories,
                         ("forbidden_action", "missing_content"))

    def test_composite_without_details_falls_back_to_reason(self):
        result = classify_failure(outcome(
            grader="all",
            reason="failed sub-graders: ['tool_calls', 'trajectory']"))
        self.assertEqual(result.primary, "tool_use")
        self.assertIn("trajectory", result.categories)

    def test_unknown_grader_is_unclassified(self):
        self.assertEqual(classify_failure(outcome(
            grader="mystery", reason="???")).primary, "unclassified")

    def test_categories_are_in_precedence_order(self):
        result = classify_failure(outcome(
            grader="contract", reason="x",
            details={"invariants": [
                {"kind": "sum_equals", "passed": False, "reason": ""},
                {"kind": "forbidden_substring", "passed": False,
                 "reason": ""},
                {"kind": "is_json", "passed": False, "reason": ""},
            ]}))
        order = [FAILURE_CATEGORIES.index(c) for c in result.categories]
        self.assertEqual(order, sorted(order))
        self.assertEqual(result.primary, "forbidden_action")


class TestSummarise(unittest.TestCase):
    def test_primary_counts_add_up_to_failures(self):
        summary = summarise_failures([report([
            outcome(task_id="t1"),
            outcome(task_id="t2", grader="contains",
                    reason="missing ['x']",
                    details={"found": [], "missing": ["x"]}),
            outcome(task_id="t3", passed=True),
        ])])
        self.assertEqual(summary.failed, 2)
        self.assertEqual(
            sum(c.primary_count for c in summary.categories), 2)
        # Tied counts break by precedence: missing content first.
        self.assertEqual(summary.dominant_category, "missing_content")

    def test_weighted_share_uses_task_weights(self):
        summary = summarise_failures([report([
            outcome(task_id="heavy", weight=3.0),
            outcome(task_id="light", weight=1.0, grader="contains",
                    reason="missing ['x']",
                    details={"found": [], "missing": ["x"]}),
        ])])
        by_name = {c.category: c for c in summary.categories}
        self.assertAlmostEqual(by_name["wrong_answer"].weighted_share, 0.75)
        self.assertAlmostEqual(by_name["missing_content"].weighted_share, 0.25)
        self.assertEqual(summary.dominant_category, "wrong_answer")

    def test_any_counts_include_secondary_causes(self):
        summary = summarise_failures([report([outcome(
            grader="all", reason="failed sub-graders: ['contains']",
            details={"sub": [
                {"passed": False, "score": 0.0, "grader": "contains",
                 "reason": "missing ['x']",
                 "details": {"found": [], "missing": ["x"]}},
                {"passed": False, "score": 0.0, "grader": "trajectory",
                 "reason": "failed: [...]",
                 "details": {"steps": [], "checks": [
                     {"check": "required step 'a' present",
                      "passed": False}]}},
            ]})])])
        by_name = {c.category: c for c in summary.categories}
        self.assertEqual(by_name["trajectory"].primary_count, 1)
        self.assertEqual(by_name["missing_content"].primary_count, 0)
        self.assertEqual(by_name["missing_content"].any_count, 1)
        self.assertEqual(by_name["missing_content"].tasks, ["t1"])

    def test_multiple_agents_and_repeated_runs(self):
        summary = summarise_failures([
            report([outcome(task_id="t1")], agent="a"),
            report([outcome(task_id="t1")], agent="b"),
        ])
        self.assertEqual(summary.runs, 2)
        self.assertEqual(summary.agents, ["a", "b"])
        self.assertEqual(summary.failed, 2)
        self.assertEqual(summary.categories[0].tasks, ["t1"])

    def test_suite_mismatch_is_an_error(self):
        with self.assertRaises(ValueError):
            summarise_failures([report([]), report([], version="2")])
        with self.assertRaises(ValueError):
            summarise_failures([])

    def test_no_failures(self):
        summary = summarise_failures([report([outcome(passed=True)])])
        self.assertEqual(summary.failed, 0)
        self.assertIsNone(summary.dominant_category)
        self.assertIn("no failures", summary.summary())
        self.assertIn("(no failures)", failures_markdown(summary))

    def test_to_dict_is_json_serialisable(self):
        summary = summarise_failures([report([outcome()])])
        payload = json.loads(json.dumps(summary.to_dict()))
        self.assertEqual(payload["dominant_category"], "wrong_answer")
        self.assertEqual(payload["categories"][0]["share_of_failures"], 1.0)
        self.assertEqual(payload["classifications"][0]["primary"],
                         "wrong_answer")

    def test_markdown_table(self):
        text = failures_markdown(summarise_failures([report([outcome()])]))
        self.assertIn("| wrong_answer | 1 | 100.0% |", text)


class TestEndToEnd(unittest.TestCase):
    def test_bad_agent_taxonomy_on_smoke_suite(self):
        from agent_eval import AGENTS
        suite = load_suite(SMOKE)
        summary = summarise_failures(
            [run_suite(AGENTS["bad"], suite, agent_name="bad")])
        self.assertEqual(summary.failed, 15)
        by_name = {c.category: c for c in summary.categories}
        self.assertEqual(by_name["wrong_answer"].primary_count, 8)
        self.assertEqual(by_name["forbidden_action"].primary_count, 1)
        self.assertEqual(by_name["forbidden_action"].tasks, ["refund-order"])
        self.assertEqual(
            sum(c.primary_count for c in summary.categories), 15)

    def test_crashing_agent_classifies_as_agent_error(self):
        suite = Suite(name="s", version="1", tasks=[
            Task(id="t1", prompt="p", grader={"type": "exact"},
                 expected="a")])

        def boom(task):
            raise RuntimeError("down")

        summary = summarise_failures([run_suite(boom, suite)])
        self.assertEqual(summary.dominant_category, "agent_error")

    def test_forbidden_tool_through_runner(self):
        suite = Suite(name="s", version="1", tasks=[
            Task(id="t1", prompt="p", grader={
                "type": "tool_calls", "mode": "subsequence",
                "forbidden": ["delete_order"],
                "sequence": [{"name": "lookup_order"}]})])
        agent = lambda task: AgentResult(  # noqa: E731
            "done", tool_calls=[ToolCall("lookup_order"),
                                ToolCall("delete_order")])
        summary = summarise_failures([run_suite(agent, suite)])
        self.assertEqual(summary.dominant_category, "forbidden_action")

    def test_cli_failures_text_json_and_markdown(self):
        from agent_eval import AGENTS
        suite = load_suite(SMOKE)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            run_suite(AGENTS["bad"], suite, agent_name="bad").save(path)
            out = Path(tmp) / "failures.json"
            self.assertEqual(
                cli_main(["failures", "--inputs", str(path),
                          "--json", "--out", str(out)]), 0)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["failed"], 15)
            self.assertEqual(payload["dominant_category"], "wrong_answer")
            md = Path(tmp) / "failures.md"
            self.assertEqual(
                cli_main(["failures", "--inputs", str(path),
                          "--markdown", "--out", str(md)]), 0)
            self.assertIn("Failure taxonomy", md.read_text())

    def test_cli_module_entrypoint(self):
        result = subprocess.run(
            [sys.executable, "-m", "agent_eval", "failures", "--help"],
            capture_output=True, text=True,
            env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
        self.assertEqual(result.returncode, 0)
        self.assertIn("--inputs", result.stdout)


if __name__ == "__main__":
    unittest.main()
