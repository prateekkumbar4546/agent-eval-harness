"""The README's your-own-agent example must keep running as documented."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_eval import load_suite, run_suite  # noqa: E402


def load_example():
    spec = importlib.util.spec_from_file_location(
        "custom_agent", ROOT / "examples" / "custom_agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CustomAgentExampleTests(unittest.TestCase):
    def test_example_agent_passes_only_the_refund_task(self):
        example = load_example()
        suite = load_suite(ROOT / "examples" / "suites" / "smoke.json")
        report = run_suite(example.my_agent, suite,
                           agent_name="custom-example")
        passed = [o.task_id for o in report.outcomes if o.passed]
        self.assertEqual(passed, ["refund-order"])
        self.assertIn("1/15 passed", report.headline())
        self.assertIn("p95 latency 180.0ms", report.headline())

    def test_readme_shows_the_example_and_its_real_headline(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("examples/custom_agent.py", readme)
        self.assertIn(
            "custom-example on smoke v1: 1/15 passed "
            "(pass rate 6.7%, weighted score 0.147, "
            "cost $0.0000, p95 latency 180.0ms)",
            readme,
        )


if __name__ == "__main__":
    unittest.main()
