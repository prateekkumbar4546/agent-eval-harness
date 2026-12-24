import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval.contracts import Contract, check_invariant, parse_output
from agent_eval.graders import grade
from agent_eval.models import AgentResult, Task


def check(spec, output, context=None):
    return check_invariant(spec, output, context)


class TestInvariants(unittest.TestCase):
    def test_is_json(self):
        self.assertTrue(check({"kind": "is_json"}, '{"a": 1}').passed)
        self.assertFalse(check({"kind": "is_json"}, "{a: 1}").passed)
        self.assertTrue(check({"kind": "is_json"}, {"a": 1}).passed)

    def test_type_is(self):
        self.assertTrue(check({"kind": "type_is", "type": "array"}, "[1, 2]").passed)
        self.assertFalse(check({"kind": "type_is", "type": "array"}, '{"a": 1}').passed)
        self.assertFalse(check({"kind": "type_is", "type": "banana"}, "x").passed)

    def test_keys_required(self):
        spec = {"kind": "keys_required", "keys": ["city", "temp_c"]}
        self.assertTrue(check(spec, '{"city": "Austin", "temp_c": 31}').passed)
        result = check(spec, '{"city": "Austin"}')
        self.assertFalse(result.passed)
        self.assertIn("temp_c", result.reason)

    def test_keys_exact_rejects_extra(self):
        spec = {"kind": "keys_exact", "keys": ["city"]}
        self.assertFalse(check(spec, '{"city": "Austin", "extra": 1}').passed)

    def test_field_range(self):
        spec = {"kind": "field_range", "field": "temp_c", "min": -60, "max": 60}
        self.assertTrue(check(spec, {"temp_c": 31}).passed)
        self.assertFalse(check(spec, {"temp_c": 310}).passed)
        self.assertFalse(check(spec, {"temp_c": -100}).passed)
        self.assertFalse(check(spec, {}).passed)
        self.assertFalse(check(spec, {"temp_c": "hot"}).passed)

    def test_nested_field_path(self):
        spec = {"kind": "field_range", "field": "reading.temp_c", "max": 60}
        self.assertTrue(check(spec, {"reading": {"temp_c": 20}}).passed)
        self.assertFalse(check(spec, {"reading": {"temp_c": 90}}).passed)

    def test_field_type(self):
        spec = {"kind": "field_type", "field": "city", "type": "string"}
        self.assertTrue(check(spec, {"city": "Austin"}).passed)
        self.assertFalse(check(spec, {"city": 7}).passed)

    def test_field_in(self):
        spec = {"kind": "field_in", "field": "status", "values": ["ok", "warn"]}
        self.assertTrue(check(spec, {"status": "ok"}).passed)
        self.assertFalse(check(spec, {"status": "broken"}).passed)

    def test_field_matches(self):
        spec = {"kind": "field_matches", "field": "code", "pattern": r"^[A-Z]{3}-\d+$"}
        self.assertTrue(check(spec, {"code": "ABC-12"}).passed)
        self.assertFalse(check(spec, {"code": "abc"}).passed)

    def test_non_empty_and_lengths(self):
        self.assertFalse(check({"kind": "non_empty"}, "").passed)
        self.assertTrue(check({"kind": "non_empty"}, "x").passed)
        self.assertFalse(check({"kind": "max_length", "value": 3}, "toolong").passed)
        self.assertFalse(check({"kind": "min_length", "value": 3}, "hi").passed)

    def test_forbidden_and_required_substring(self):
        self.assertFalse(check(
            {"kind": "forbidden_substring", "value": "api_key"},
            "the API_KEY is here").passed)
        self.assertTrue(check(
            {"kind": "required_substring", "value": "refund"},
            "Refund issued").passed)
        self.assertFalse(check(
            {"kind": "required_substring", "value": "refund"},
            "all done").passed)

    def test_sorted_and_unique(self):
        self.assertTrue(check({"kind": "sorted_ascending"}, "[1, 3, 7]").passed)
        self.assertFalse(check({"kind": "sorted_ascending"}, "[7, 3, 1]").passed)
        self.assertFalse(check({"kind": "unique_items"}, "[1, 1, 2]").passed)
        self.assertTrue(check({"kind": "unique_items", "field": "ids"},
                              {"ids": [1, 2, 3]}).passed)

    def test_sum_equals_conservation(self):
        spec = {"kind": "sum_equals", "field": "parts", "total_field": "total"}
        self.assertTrue(check(spec, {"parts": [10, 20, 12], "total": 42}).passed)
        result = check(spec, {"parts": [10, 20, 12], "total": 43})
        self.assertFalse(result.passed)
        self.assertIn("42", result.reason)

    def test_sum_equals_tolerance(self):
        spec = {"kind": "sum_equals", "field": "parts", "total_field": "total",
                "tolerance": 0.01}
        self.assertTrue(check(spec, {"parts": [0.1, 0.2], "total": 0.3}).passed)

    def test_budgets(self):
        context = {"cost_usd": 0.50, "latency_ms": 900.0,
                   "tool_calls": ["search", "search", "search"]}
        self.assertFalse(check({"kind": "cost_budget", "max_usd": 0.10},
                               "done", context).passed)
        self.assertTrue(check({"kind": "cost_budget", "max_usd": 1.0},
                              "done", context).passed)
        self.assertFalse(check({"kind": "latency_budget", "max_ms": 500},
                               "done", context).passed)
        self.assertFalse(check({"kind": "tool_budget", "max_calls": 2},
                               "done", context).passed)
        self.assertFalse(check({"kind": "no_forbidden_tools", "tools": ["search"]},
                               "done", context).passed)

    def test_budget_unknown_cost_fails(self):
        result = check({"kind": "cost_budget", "max_usd": 1.0}, "done", {})
        self.assertFalse(result.passed)
        self.assertIn("unknown", result.reason)

    def test_unknown_kind(self):
        result = check({"kind": "telepathy"}, "x")
        self.assertFalse(result.passed)
        self.assertIn("unknown invariant", result.reason)

    def test_parse_output(self):
        self.assertEqual(parse_output('{"a": 1}'), {"a": 1})
        self.assertEqual(parse_output("plain text"), "plain text")
        self.assertEqual(parse_output("{broken"), "{broken")


class TestContractClass(unittest.TestCase):
    def test_programmatic_checks(self):
        contract = Contract("even", checks=[lambda v: v % 2 == 0])
        self.assertTrue(contract.holds(4))
        self.assertFalse(contract.holds(3))

    def test_check_returning_reason(self):
        def positive(value):
            return True if value > 0 else "must be positive"
        contract = Contract("positive", checks=[positive])
        results = contract.check(-1)
        self.assertFalse(results[0].passed)
        self.assertEqual(results[0].reason, "must be positive")

    def test_raising_check_fails(self):
        def boom(value):
            raise RuntimeError("nope")
        contract = Contract("boom", checks=[boom])
        self.assertFalse(contract.holds(1))

    def test_vacuity_probe_catches_strong_contract(self):
        contract = Contract("weather", invariants=[
            {"kind": "keys_exact", "keys": ["city", "temp_c"]},
            {"kind": "field_range", "field": "temp_c", "min": -60, "max": 60},
        ])
        probe = contract.vacuity_probe({"city": "Austin", "temp_c": 31})
        self.assertFalse(probe["vacuous"])
        self.assertGreater(probe["caught"], 0)

    def test_vacuity_probe_flags_empty_contract(self):
        probe = Contract("empty").vacuity_probe({"city": "Austin"})
        self.assertTrue(probe["vacuous"])
        self.assertEqual(probe["caught"], 0)

    def test_contract_grader_partial_credit(self):
        spec = {"type": "contract", "invariants": [
            {"kind": "keys_required", "keys": ["a"]},
            {"kind": "field_range", "field": "a", "max": 10},
        ]}
        task = Task(id="t", prompt="p", grader=spec)
        result = grade(spec, task, AgentResult(output=json.dumps({"a": 99})))
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.5)

    def test_contract_grader_vacuity_gate(self):
        spec = {"type": "contract", "probe_vacuity": True, "invariants": [
            {"kind": "max_length", "value": 100000},
        ]}
        task = Task(id="t", prompt="p", grader=spec)
        result = grade(spec, task, AgentResult(output="short"))
        self.assertFalse(result.passed)
        self.assertIn("vacuous", result.reason)

    def test_contract_grader_no_invariants(self):
        spec = {"type": "contract", "invariants": []}
        task = Task(id="t", prompt="p", grader=spec)
        self.assertFalse(grade(spec, task, AgentResult(output="x")).passed)


if __name__ == "__main__":
    unittest.main()
