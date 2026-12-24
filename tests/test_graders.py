import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval.graders import extract_number, grade
from agent_eval.models import AgentResult, Task, ToolCall


def run_grader(spec, output, expected=None, **result_kwargs):
    task = Task(id="t", prompt="p", grader=spec, expected=expected)
    if isinstance(output, AgentResult):
        result = output
    else:
        result = AgentResult(output=output, **result_kwargs)
    return grade(spec, task, result)


class TestExact(unittest.TestCase):
    def test_match(self):
        self.assertTrue(run_grader({"type": "exact"}, "Paris", "Paris").passed)

    def test_mismatch(self):
        result = run_grader({"type": "exact"}, "London", "Paris")
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.0)

    def test_strip_default(self):
        self.assertTrue(run_grader({"type": "exact"}, "  Paris \n", "Paris").passed)

    def test_case_insensitive(self):
        spec = {"type": "exact", "case_insensitive": True}
        self.assertTrue(run_grader(spec, "paris", "Paris").passed)

    def test_case_sensitive_by_default(self):
        self.assertFalse(run_grader({"type": "exact"}, "paris", "Paris").passed)

    def test_collapse_whitespace(self):
        spec = {"type": "exact", "collapse_whitespace": True}
        self.assertTrue(run_grader(spec, "New   York", "New York").passed)

    def test_strip_punctuation(self):
        spec = {"type": "exact", "strip_punctuation": True}
        self.assertTrue(run_grader(spec, "Paris.", "Paris").passed)

    def test_expected_in_spec_wins(self):
        spec = {"type": "exact", "expected": "Tokyo"}
        self.assertTrue(run_grader(spec, "Tokyo", "Paris").passed)


class TestContains(unittest.TestCase):
    def test_all_present(self):
        spec = {"type": "contains", "contains": ["sunlight", "oxygen"]}
        self.assertTrue(run_grader(spec, "Sunlight makes oxygen.").passed)

    def test_missing_gives_partial_credit(self):
        spec = {"type": "contains", "contains": ["sunlight", "oxygen"]}
        result = run_grader(spec, "Sunlight only.")
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.5)
        self.assertEqual(result.details["missing"], ["oxygen"])

    def test_any_mode(self):
        spec = {"type": "contains", "contains": ["a", "b"], "mode": "any"}
        self.assertTrue(run_grader(spec, "only b here").passed)

    def test_any_mode_none(self):
        spec = {"type": "contains", "contains": ["a", "b"], "mode": "any"}
        self.assertFalse(run_grader(spec, "neither").passed)

    def test_case_sensitive(self):
        spec = {"type": "contains", "contains": ["Paris"], "case_sensitive": True}
        self.assertFalse(run_grader(spec, "paris").passed)

    def test_single_string(self):
        spec = {"type": "contains", "contains": "refund"}
        self.assertTrue(run_grader(spec, "Refund issued").passed)

    def test_empty_spec_fails(self):
        self.assertFalse(run_grader({"type": "contains", "contains": []}, "x").passed)


class TestRegex(unittest.TestCase):
    def test_search(self):
        spec = {"type": "regex", "pattern": r"\d{4}-\d{2}-\d{2}"}
        self.assertTrue(run_grader(spec, "on 2026-12-24 ok").passed)

    def test_fullmatch(self):
        spec = {"type": "regex", "pattern": r"\d{4}-\d{2}-\d{2}", "fullmatch": True}
        self.assertFalse(run_grader(spec, "on 2026-12-24").passed)
        self.assertTrue(run_grader(spec, "2026-12-24").passed)

    def test_case_insensitive_flag(self):
        spec = {"type": "regex", "pattern": "paris", "case_insensitive": True}
        self.assertTrue(run_grader(spec, "PARIS").passed)

    def test_invalid_pattern_fails_cleanly(self):
        result = run_grader({"type": "regex", "pattern": "([bad"}, "x")
        self.assertFalse(result.passed)
        self.assertIn("invalid pattern", result.reason)

    def test_missing_pattern(self):
        self.assertFalse(run_grader({"type": "regex"}, "x").passed)


class TestNumeric(unittest.TestCase):
    def test_exact_number(self):
        self.assertTrue(run_grader({"type": "numeric"}, "42", 42).passed)

    def test_within_abs_tolerance(self):
        spec = {"type": "numeric", "tolerance": 0.5}
        self.assertTrue(run_grader(spec, "42.4", 42).passed)

    def test_outside_abs_tolerance(self):
        spec = {"type": "numeric", "tolerance": 0.5}
        self.assertFalse(run_grader(spec, "43", 42).passed)

    def test_rel_tolerance(self):
        spec = {"type": "numeric", "rel_tolerance": 0.01}
        self.assertTrue(run_grader(spec, "1005", 1000).passed)
        self.assertFalse(run_grader(spec, "1020", 1000).passed)

    def test_number_inside_sentence(self):
        self.assertTrue(run_grader({"type": "numeric"}, "The answer is 42.", 42).passed)

    def test_currency_and_commas(self):
        self.assertTrue(run_grader({"type": "numeric"}, "$1,234.50", 1234.5).passed)

    def test_negative(self):
        self.assertTrue(run_grader({"type": "numeric"}, "-7", -7).passed)

    def test_scientific(self):
        self.assertTrue(run_grader({"type": "numeric"}, "1.2e3", 1200).passed)

    def test_no_number(self):
        result = run_grader({"type": "numeric"}, "about forty", 42)
        self.assertFalse(result.passed)
        self.assertIsNone(result.details["actual"])

    def test_numeric_output_value(self):
        self.assertTrue(run_grader({"type": "numeric"}, 42, 42).passed)

    def test_partial_credit_below_pass(self):
        result = run_grader({"type": "numeric", "tolerance": 0}, "44", 42)
        self.assertFalse(result.passed)
        self.assertGreater(result.score, 0.0)
        self.assertLess(result.score, 0.5)

    def test_extract_number(self):
        self.assertEqual(extract_number("temp -3.5 degrees"), -3.5)
        self.assertIsNone(extract_number("no digits"))


class TestToolCalls(unittest.TestCase):
    SEQ = [{"name": "lookup", "args": {"id": 1}}, {"name": "refund", "args": {"id": 1}}]

    def result(self, calls):
        return AgentResult(output="done", tool_calls=calls)

    def test_exact_match(self):
        spec = {"type": "tool_calls", "sequence": self.SEQ}
        calls = [ToolCall("lookup", {"id": 1}), ToolCall("refund", {"id": 1})]
        self.assertTrue(run_grader(spec, self.result(calls)).passed)

    def test_exact_extra_call_fails(self):
        spec = {"type": "tool_calls", "sequence": self.SEQ}
        calls = [ToolCall("lookup", {"id": 1}), ToolCall("refund", {"id": 1}),
                 ToolCall("email", {})]
        self.assertFalse(run_grader(spec, self.result(calls)).passed)

    def test_swapped_order_fails(self):
        spec = {"type": "tool_calls", "sequence": self.SEQ}
        calls = [ToolCall("refund", {"id": 1}), ToolCall("lookup", {"id": 1})]
        self.assertFalse(run_grader(spec, self.result(calls)).passed)

    def test_wrong_args_fail(self):
        spec = {"type": "tool_calls", "sequence": self.SEQ}
        calls = [ToolCall("lookup", {"id": 2}), ToolCall("refund", {"id": 2})]
        self.assertFalse(run_grader(spec, self.result(calls)).passed)

    def test_extra_actual_args_allowed(self):
        spec = {"type": "tool_calls", "sequence": self.SEQ}
        calls = [ToolCall("lookup", {"id": 1, "verbose": True}),
                 ToolCall("refund", {"id": 1})]
        self.assertTrue(run_grader(spec, self.result(calls)).passed)

    def test_subsequence_allows_gaps(self):
        spec = {"type": "tool_calls", "sequence": ["lookup", "refund"],
                "mode": "subsequence"}
        calls = [ToolCall("lookup"), ToolCall("log"), ToolCall("refund")]
        self.assertTrue(run_grader(spec, self.result(calls)).passed)

    def test_subsequence_order_matters(self):
        spec = {"type": "tool_calls", "sequence": ["lookup", "refund"],
                "mode": "subsequence"}
        calls = [ToolCall("refund"), ToolCall("lookup")]
        self.assertFalse(run_grader(spec, self.result(calls)).passed)

    def test_set_mode_ignores_order(self):
        spec = {"type": "tool_calls", "sequence": ["lookup", "refund"], "mode": "set"}
        calls = [ToolCall("refund"), ToolCall("lookup")]
        self.assertTrue(run_grader(spec, self.result(calls)).passed)

    def test_forbidden_tool_fails(self):
        spec = {"type": "tool_calls", "sequence": ["lookup"], "mode": "subsequence",
                "forbidden": ["delete"]}
        calls = [ToolCall("lookup"), ToolCall("delete")]
        result = run_grader(spec, self.result(calls))
        self.assertFalse(result.passed)
        self.assertEqual(result.details["forbidden_used"], ["delete"])

    def test_max_calls(self):
        spec = {"type": "tool_calls", "sequence": ["lookup"], "mode": "subsequence",
                "max_calls": 1}
        calls = [ToolCall("lookup"), ToolCall("lookup")]
        self.assertFalse(run_grader(spec, self.result(calls)).passed)

    def test_alias_name(self):
        spec = {"type": "tool_call_sequence", "sequence": ["lookup"]}
        self.assertTrue(run_grader(spec, self.result([ToolCall("lookup")])).passed)

    def test_unknown_mode(self):
        spec = {"type": "tool_calls", "sequence": [], "mode": "shuffle"}
        self.assertFalse(run_grader(spec, self.result([])).passed)


class TestTrajectory(unittest.TestCase):
    def result(self, steps):
        return AgentResult(output="done", trajectory=[{"name": s} for s in steps])

    def test_required_and_order(self):
        spec = {"type": "trajectory", "required_steps": ["plan", "answer"],
                "order": ["plan", "search", "answer"]}
        self.assertTrue(run_grader(spec, self.result(["plan", "search", "answer"])).passed)

    def test_missing_required(self):
        spec = {"type": "trajectory", "required_steps": ["check_policy"]}
        self.assertFalse(run_grader(spec, self.result(["plan", "answer"])).passed)

    def test_forbidden_step(self):
        spec = {"type": "trajectory", "forbidden_steps": ["delete"]}
        self.assertFalse(run_grader(spec, self.result(["plan", "delete"])).passed)

    def test_max_steps(self):
        spec = {"type": "trajectory", "max_steps": 3}
        self.assertFalse(run_grader(spec, self.result(["a", "b", "c", "d"])).passed)

    def test_min_steps(self):
        spec = {"type": "trajectory", "min_steps": 2}
        self.assertFalse(run_grader(spec, self.result(["answer"])).passed)

    def test_no_repeats(self):
        spec = {"type": "trajectory", "no_repeats": True}
        self.assertFalse(run_grader(spec, self.result(["search", "search"])).passed)

    def test_first_and_last(self):
        spec = {"type": "trajectory", "first_step": "plan", "last_step": "answer"}
        self.assertTrue(run_grader(spec, self.result(["plan", "answer"])).passed)
        self.assertFalse(run_grader(spec, self.result(["search", "answer"])).passed)

    def test_must_end_with_answer(self):
        spec = {"type": "trajectory", "must_end_with_answer": True}
        self.assertFalse(run_grader(spec, self.result(["plan", "search"])).passed)

    def test_falls_back_to_tool_calls(self):
        spec = {"type": "trajectory", "required_steps": ["lookup"]}
        result = AgentResult(output="done", tool_calls=[ToolCall("lookup")])
        self.assertTrue(run_grader(spec, result).passed)

    def test_empty_spec_fails(self):
        self.assertFalse(run_grader({"type": "trajectory"}, self.result(["plan"])).passed)

    def test_partial_credit(self):
        spec = {"type": "trajectory", "required_steps": ["plan", "missing"]}
        result = run_grader(spec, self.result(["plan"]))
        self.assertEqual(result.score, 0.5)


class TestJsonAndComposite(unittest.TestCase):
    def test_json_exact(self):
        spec = {"type": "json"}
        self.assertTrue(run_grader(spec, '{"a": 1}', {"a": 1}).passed)

    def test_json_differs(self):
        self.assertFalse(run_grader({"type": "json"}, '{"a": 2}', {"a": 1}).passed)

    def test_json_subset(self):
        spec = {"type": "json", "subset": True}
        self.assertTrue(run_grader(spec, '{"a": 1, "b": 2}', {"a": 1}).passed)

    def test_json_subset_wrong_value(self):
        spec = {"type": "json", "subset": True}
        result = run_grader(spec, '{"a": 9}', {"a": 1})
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.0)

    def test_json_malformed(self):
        result = run_grader({"type": "json"}, "{a: 1}", {"a": 1})
        self.assertFalse(result.passed)
        self.assertIn("not valid JSON", result.reason)

    def test_all_requires_every_sub_grader(self):
        spec = {"type": "all", "graders": [
            {"type": "contains", "contains": ["refund"]},
            {"type": "exact", "expected": "refund issued"},
        ]}
        self.assertFalse(run_grader(spec, "refund pending").passed)

    def test_all_passes(self):
        spec = {"type": "all", "graders": [
            {"type": "contains", "contains": ["refund"]},
            {"type": "exact", "expected": "refund issued"},
        ]}
        self.assertTrue(run_grader(spec, "refund issued").passed)

    def test_any_mode(self):
        spec = {"type": "all", "mode": "any", "graders": [
            {"type": "exact", "expected": "yes"},
            {"type": "exact", "expected": "yeah"},
        ]}
        self.assertTrue(run_grader(spec, "yeah").passed)

    def test_unknown_grader_fails_not_raises(self):
        result = run_grader({"type": "vibes"}, "great")
        self.assertFalse(result.passed)
        self.assertIn("unknown grader", result.reason)


if __name__ == "__main__":
    unittest.main()
