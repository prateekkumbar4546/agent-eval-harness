import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval.hygiene import audit_suite, hygiene_markdown
from agent_eval.models import Suite, Task

ROOT = Path(__file__).resolve().parents[1]


def task(task_id, prompt, expected="Paris", grader=None, weight=1.0):
    return Task(
        id=task_id,
        prompt=prompt,
        grader=grader or {"type": "exact", "expected": expected},
        expected=expected,
        weight=weight,
    )


def kinds(report):
    return [f.kind for f in report.findings]


class AuditSuiteTests(unittest.TestCase):
    def test_clean_suite_has_no_findings(self):
        suite = Suite(name="clean", tasks=[
            task("a", "What is the capital of France?"),
            task("b", "What is two plus two?", expected="4"),
        ])
        report = audit_suite(suite)
        self.assertEqual(report.findings, [])
        self.assertEqual(report.errors, [])
        self.assertAlmostEqual(report.effective_tasks, 2.0)

    def test_exact_duplicate_is_a_warning(self):
        suite = Suite(name="dup", tasks=[
            task("a", "What is the capital of France?"),
            task("b", "  what is the capital of France ? "),
        ])
        report = audit_suite(suite)
        self.assertIn("duplicate_task", kinds(report))
        self.assertEqual(report.errors, [])

    def test_same_prompt_different_expected_is_an_error(self):
        suite = Suite(name="contra", tasks=[
            task("a", "What is the capital of France?", expected="Paris"),
            task("b", "What is the capital of France?", expected="Lyon"),
        ])
        report = audit_suite(suite)
        self.assertIn("contradictory_labels", kinds(report))
        self.assertTrue(report.errors)

    def test_same_prompt_complementary_graders_are_a_warning(self):
        suite = Suite(name="multi", tasks=[
            task("a", "Return JSON with keys city and temp_c",
                 expected=None,
                 grader={"type": "json", "subset": True}),
            task("b", "Return JSON with keys city and temp_c",
                 expected=None,
                 grader={"type": "contract", "invariants": []}),
        ])
        report = audit_suite(suite)
        self.assertIn("same_prompt_different_grader", kinds(report))
        self.assertEqual(report.errors, [])

    def test_label_options_in_prompt_are_not_a_leak(self):
        suite = Suite(name="labels", tasks=[
            task("a", "Classify the sentiment as positive or negative: "
                      "I love this.", expected="positive"),
        ])
        self.assertNotIn("leaked_answer", kinds(audit_suite(suite)))

    def test_near_duplicate_prompts_are_flagged(self):
        suite = Suite(name="near", tasks=[
            task("a", "Summarise the attached quarterly revenue report "
                      "for the finance team in three short bullet points"),
            task("b", "Summarise the attached quarterly revenue report "
                      "for the finance team in three short bullet points please"),
        ])
        report = audit_suite(suite)
        self.assertIn("near_duplicate", kinds(report))

    def test_distinct_prompts_are_not_near_duplicates(self):
        suite = Suite(name="distinct", tasks=[
            task("a", "Translate the word hello into French"),
            task("b", "Translate the word goodbye into German", expected="x"),
        ])
        self.assertNotIn("near_duplicate", kinds(audit_suite(suite)))

    def test_answer_leaked_into_prompt_is_an_error(self):
        suite = Suite(name="leak", tasks=[
            task("a", "The capital of France is Paris. "
                      "What is the capital of France?"),
        ])
        report = audit_suite(suite)
        self.assertIn("leaked_answer", kinds(report))
        self.assertTrue(report.errors)

    def test_short_expected_is_not_called_a_leak(self):
        suite = Suite(name="short", tasks=[
            task("a", "Is 2 greater than 1? Answer yes or no.",
                 expected="yes"),
        ])
        self.assertNotIn("leaked_answer", kinds(audit_suite(suite)))

    def test_weight_concentration_lowers_effective_tasks(self):
        suite = Suite(name="skew", tasks=[
            task("a", "First question about rivers", weight=9.0),
            task("b", "Second question about mountains", expected="x"),
        ])
        report = audit_suite(suite)
        self.assertLess(report.effective_tasks, 1.3)
        self.assertIn("weight_concentration", kinds(report))

    def test_threshold_out_of_range_is_an_error(self):
        suite = Suite(name="x", tasks=[task("a", "A question")])
        with self.assertRaises(ValueError):
            audit_suite(suite, near_threshold=1.5)

    def test_markdown_names_findings_and_effective_tasks(self):
        suite = Suite(name="contra", tasks=[
            task("a", "What is the capital of France?", expected="Paris"),
            task("b", "What is the capital of France?", expected="Lyon"),
        ])
        text = hygiene_markdown(audit_suite(suite))
        self.assertIn("contradictory_labels", text)
        self.assertIn("effective tasks", text)


class AuditCliTests(unittest.TestCase):
    def _run_cli(self, suite_dict, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(json.dumps(suite_dict), encoding="utf-8")
            return subprocess.run(
                [sys.executable, "-m", "agent_eval", "audit",
                 "--suite", str(path), *extra],
                cwd=ROOT, capture_output=True, text=True,
                env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
            )

    def test_cli_exits_1_on_contradiction(self):
        result = self._run_cli({
            "name": "contra", "version": "1",
            "tasks": [
                {"id": "a", "prompt": "Capital of France?",
                 "grader": {"type": "exact", "expected": "Paris"},
                 "expected": "Paris"},
                {"id": "b", "prompt": "Capital of France?",
                 "grader": {"type": "exact", "expected": "Lyon"},
                 "expected": "Lyon"},
            ],
        })
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("contradictory_labels", result.stdout)

    def test_cli_exits_0_on_clean_suite(self):
        result = self._run_cli({
            "name": "clean", "version": "1",
            "tasks": [
                {"id": "a", "prompt": "Capital of France?",
                 "grader": {"type": "exact", "expected": "Paris"},
                 "expected": "Paris"},
            ],
        })
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
