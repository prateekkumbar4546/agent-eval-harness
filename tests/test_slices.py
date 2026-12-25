import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval.runner import RunReport, TaskOutcome
from agent_eval.slices import compare_slices, holm_adjust, slices_markdown

ROOT = Path(__file__).resolve().parents[1]


def report(agent, spec, suite="demo", version="1"):
    """spec: list of (task_id, passed, tags)."""
    return RunReport(
        suite_name=suite, suite_version=version, agent_name=agent,
        outcomes=[
            TaskOutcome(task_id=task_id, passed=passed,
                        score=1.0 if passed else 0.0, weight=1.0,
                        grader="exact", reason="", tags=list(tags))
            for task_id, passed, tags in spec
        ],
    )


def masked_pair():
    """Payments collapses, everything else improves enough to hide it.

    Baseline 30/40, candidate 32/40: the headline improves while the
    payments slice falls from 10/10 to 2/10.
    """
    base, cand = [], []
    for i in range(10):
        base.append((f"pay{i}", True, ["payments"]))
        cand.append((f"pay{i}", i < 2, ["payments"]))
    for i in range(30):
        base.append((f"misc{i}", i < 20, ["misc"]))
        cand.append((f"misc{i}", True, ["misc"]))
    return report("base", base), report("cand", cand)


class TestHolmAdjust(unittest.TestCase):
    def test_known_values(self):
        adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adjusted["a"], 0.03)
        self.assertAlmostEqual(adjusted["c"], 0.06)
        self.assertAlmostEqual(adjusted["b"], 0.06)

    def test_single_test_is_unchanged(self):
        self.assertEqual(holm_adjust({"a": 0.2}), {"a": 0.2})

    def test_empty_family(self):
        self.assertEqual(holm_adjust({}), {})

    def test_caps_at_one_and_never_shrinks(self):
        adjusted = holm_adjust({"a": 0.9, "b": 0.95, "c": 0.01})
        self.assertEqual(adjusted["a"], 1.0)
        self.assertEqual(adjusted["b"], 1.0)
        for name, raw in (("a", 0.9), ("b", 0.95), ("c", 0.01)):
            self.assertGreaterEqual(adjusted[name], raw)

    def test_ordering_cannot_invert(self):
        adjusted = holm_adjust({"a": 0.011, "b": 0.012, "c": 0.5})
        self.assertLessEqual(adjusted["a"], adjusted["b"])
        self.assertLessEqual(adjusted["b"], adjusted["c"])

    def test_invalid_p_value(self):
        with self.assertRaises(ValueError):
            holm_adjust({"a": 1.5})


class TestCompareSlices(unittest.TestCase):
    def test_masked_regression_is_named(self):
        base, cand = masked_pair()
        result = compare_slices(base, cand, resamples=500, seed=3)
        self.assertGreater(result.overall_delta, 0.0)
        self.assertEqual(result.regressed_slices, ["payments"])
        self.assertEqual(result.masked_regressions, ["payments"])
        payments = next(s for s in result.slices if s.tag == "payments")
        self.assertEqual(payments.baseline_pass_rate, 1.0)
        self.assertEqual(payments.candidate_pass_rate, 0.2)
        self.assertEqual(len(payments.regressions), 8)
        self.assertLess(payments.mcnemar_p_holm, 0.05)
        self.assertEqual(payments.verdict, "regression")
        self.assertIn("masked regressions", result.summary())

    def test_visible_regression_is_not_masked(self):
        base = report("base", [(f"t{i}", True, ["core"]) for i in range(20)])
        cand = report("cand", [(f"t{i}", i < 8, ["core"]) for i in range(20)])
        result = compare_slices(base, cand, resamples=500)
        self.assertLess(result.overall_delta, 0.0)
        self.assertEqual(result.regressed_slices, ["core"])
        self.assertEqual(result.masked_regressions, [])

    def test_improvement_verdict(self):
        base = report("base", [(f"t{i}", i < 5, ["core"]) for i in range(20)])
        cand = report("cand", [(f"t{i}", True, ["core"]) for i in range(20)])
        result = compare_slices(base, cand, resamples=500)
        self.assertEqual(result.improved_slices, ["core"])
        self.assertEqual(result.slices[0].verdict, "improvement")

    def test_nominal_p_value_does_not_survive_many_slices(self):
        # One slice with 6 regressions and no improvements has a raw
        # McNemar p of 0.031, under 0.05. With nine quiet slices also
        # tested, Holm pushes it to 0.31 and the verdict must stay
        # inconclusive: testing many tags manufactures false alarms.
        base, cand = [], []
        for i in range(6):
            base.append((f"hot{i}", True, ["hot"]))
            cand.append((f"hot{i}", False, ["hot"]))
        for tag in range(9):
            for i in range(4):
                base.append((f"s{tag}t{i}", True, [f"slice{tag}"]))
                cand.append((f"s{tag}t{i}", True, [f"slice{tag}"]))
        result = compare_slices(report("base", base), report("cand", cand),
                                resamples=500)
        hot = next(s for s in result.slices if s.tag == "hot")
        self.assertLess(hot.mcnemar_p, 0.05)
        self.assertGreater(hot.mcnemar_p_holm, 0.05)
        self.assertEqual(hot.verdict, "inconclusive")
        self.assertEqual(result.regressed_slices, [])

    def test_small_flip_is_inconclusive(self):
        base = report("base", [(f"t{i}", True, ["core"]) for i in range(40)])
        cand = report("cand", [(f"t{i}", i < 39, ["core"]) for i in range(40)])
        result = compare_slices(base, cand, resamples=500)
        self.assertEqual(result.slices[0].verdict, "inconclusive")
        self.assertLessEqual(result.slices[0].delta_ci[0], 0.0)

    def test_multi_tag_task_counts_in_each_slice(self):
        base = report("base", [("t0", True, ["a", "b"]),
                               ("t1", True, ["a"])])
        cand = report("cand", [("t0", False, ["a", "b"]),
                               ("t1", True, ["a"])])
        result = compare_slices(base, cand, resamples=500)
        by_tag = {s.tag: s for s in result.slices}
        self.assertEqual(by_tag["a"].tasks, 2)
        self.assertEqual(by_tag["b"].tasks, 1)
        self.assertEqual(by_tag["b"].regressions, ["t0"])

    def test_untagged_tasks_form_their_own_slice(self):
        base = report("base", [("t0", True, []), ("t1", True, ["a"])])
        cand = report("cand", [("t0", False, []), ("t1", True, ["a"])])
        result = compare_slices(base, cand, resamples=500)
        self.assertIn("(untagged)", {s.tag for s in result.slices})

    def test_retagged_task_is_an_error(self):
        base = report("base", [("t0", True, ["payments"])])
        cand = report("cand", [("t0", True, ["billing"])])
        with self.assertRaises(ValueError):
            compare_slices(base, cand, resamples=500)

    def test_suite_mismatch_is_an_error(self):
        base = report("base", [("t0", True, ["a"])], version="1")
        cand = report("cand", [("t0", True, ["a"])], version="2")
        with self.assertRaises(ValueError):
            compare_slices(base, cand, resamples=500)

    def test_min_tasks_excludes_and_shrinks_the_family(self):
        base, cand = masked_pair()
        base.outcomes.append(TaskOutcome(
            task_id="solo", passed=True, score=1.0, weight=1.0,
            grader="exact", reason="", tags=["solo"]))
        cand.outcomes.append(TaskOutcome(
            task_id="solo", passed=False, score=0.0, weight=1.0,
            grader="exact", reason="", tags=["solo"]))
        result = compare_slices(base, cand, resamples=500, min_tasks=5)
        self.assertEqual(result.excluded_tags, ["solo"])
        self.assertNotIn("solo", {s.tag for s in result.slices})
        self.assertIn("excluded under 5 tasks", result.summary())

    def test_invalid_arguments(self):
        base, cand = masked_pair()
        with self.assertRaises(ValueError):
            compare_slices(base, cand, confidence=1.0)
        with self.assertRaises(ValueError):
            compare_slices(base, cand, resamples=10)
        with self.assertRaises(ValueError):
            compare_slices(base, cand, min_tasks=0)

    def test_deterministic_for_a_seed(self):
        base, cand = masked_pair()
        first = compare_slices(base, cand, resamples=500, seed=11)
        second = compare_slices(base, cand, resamples=500, seed=11)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_worst_slice_sorts_first(self):
        base, cand = masked_pair()
        result = compare_slices(base, cand, resamples=500)
        self.assertEqual(result.slices[0].tag, "payments")

    def test_to_dict_and_markdown(self):
        base, cand = masked_pair()
        result = compare_slices(base, cand, resamples=500)
        payload = result.to_dict()
        self.assertEqual(payload["masked_regressions"], ["payments"])
        self.assertEqual(len(payload["slices"]), 2)
        markdown = slices_markdown(result)
        self.assertIn("| payments | 10 |", markdown)
        self.assertIn("Masked regressions: payments", markdown)
        json.dumps(payload)  # must stay JSON serialisable


class TestSlicesCli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "agent_eval", *args],
            cwd=ROOT, capture_output=True, text=True,
            env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})

    def write_pair(self, directory):
        base, cand = masked_pair()
        base_path = Path(directory) / "base.json"
        cand_path = Path(directory) / "cand.json"
        base.save(base_path)
        cand.save(cand_path)
        return str(base_path), str(cand_path)

    def test_slices_command_reports_masked_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, cand = self.write_pair(tmp)
            proc = self.run_cli("slices", "--baseline", base,
                                "--candidate", cand, "--resamples", "500")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("masked regressions", proc.stdout)
            self.assertIn("payments", proc.stdout)

    def test_fail_on_slice_regression_exits_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, cand = self.write_pair(tmp)
            proc = self.run_cli("slices", "--baseline", base,
                                "--candidate", cand, "--resamples", "500",
                                "--fail-on-slice-regression")
            self.assertEqual(proc.returncode, 1, proc.stderr)

    def test_slices_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, cand = self.write_pair(tmp)
            proc = self.run_cli("slices", "--baseline", base,
                                "--candidate", cand, "--resamples", "500",
                                "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["masked_regressions"], ["payments"])

    def test_bad_confidence_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, cand = self.write_pair(tmp)
            proc = self.run_cli("slices", "--baseline", base,
                                "--candidate", cand, "--confidence", "1.5")
            self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
