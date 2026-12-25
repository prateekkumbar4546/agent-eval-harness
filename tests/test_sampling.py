import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval import (  # noqa: E402
    AgentResult, Suite, Task, pass_at_k, pass_pow_k, run_sampling,
    summarise_sampling,
)
from agent_eval.cli import main as cli_main  # noqa: E402
from agent_eval.runner import RunReport, TaskOutcome  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "examples" / "suites" / "smoke.json"


def report(pattern, agent="a", suite="s", version="1", weights=None,
           cost=0.0):
    """One task per character: P passes, F fails."""
    return RunReport(
        suite_name=suite, suite_version=version, agent_name=agent,
        outcomes=[TaskOutcome(
            task_id=f"t{i}", passed=(c == "P"),
            score=1.0 if c == "P" else 0.0,
            weight=(weights[i] if weights else 1.0),
            grader="exact", reason="", cost_usd=cost, latency_ms=10.0)
            for i, c in enumerate(pattern)])


class TestEstimators(unittest.TestCase):
    def test_known_values(self):
        # n=5, c=2: pass@2 = 1 - C(3,2)/C(5,2) = 1 - 3/10.
        self.assertAlmostEqual(pass_at_k(5, 2, 1), 0.4)
        self.assertAlmostEqual(pass_at_k(5, 2, 2), 0.7)
        self.assertAlmostEqual(pass_at_k(5, 2, 3), 0.9)
        self.assertAlmostEqual(pass_at_k(5, 2, 5), 1.0)
        # pass^2 = C(2,2)/C(5,2) = 1/10.
        self.assertAlmostEqual(pass_pow_k(5, 2, 1), 0.4)
        self.assertAlmostEqual(pass_pow_k(5, 2, 2), 0.1)
        self.assertAlmostEqual(pass_pow_k(5, 2, 3), 0.0)

    def test_matches_binomial_formula(self):
        for n in range(1, 12):
            for c in range(n + 1):
                for k in range(1, n + 1):
                    expected_at = 1.0 - (
                        math.comb(n - c, k) / math.comb(n, k)
                        if n - c >= k else 0.0)
                    expected_pow = (
                        math.comb(c, k) / math.comb(n, k) if c >= k else 0.0)
                    self.assertAlmostEqual(pass_at_k(n, c, k), expected_at)
                    self.assertAlmostEqual(pass_pow_k(n, c, k), expected_pow)

    def test_never_passed_gets_no_credit(self):
        for k in range(1, 6):
            self.assertEqual(pass_at_k(5, 0, k), 0.0)
            self.assertEqual(pass_pow_k(5, 0, k), 0.0)

    def test_always_passed_is_one(self):
        for k in range(1, 6):
            self.assertEqual(pass_at_k(5, 5, k), 1.0)
            self.assertEqual(pass_pow_k(5, 5, k), 1.0)

    def test_lucky_pass_is_not_reliable(self):
        # One pass in five: pass@5 is 1 on observed attempts, pass^2 is 0.
        self.assertEqual(pass_at_k(5, 1, 5), 1.0)
        self.assertEqual(pass_pow_k(5, 1, 2), 0.0)
        self.assertAlmostEqual(pass_at_k(5, 1, 1), 0.2)

    def test_monotonic_in_k(self):
        ats = [pass_at_k(10, 4, k) for k in range(1, 11)]
        pows = [pass_pow_k(10, 4, k) for k in range(1, 11)]
        self.assertEqual(ats, sorted(ats))
        self.assertEqual(pows, sorted(pows, reverse=True))
        self.assertAlmostEqual(ats[0], pows[0])

    def test_large_n_no_overflow(self):
        # One pass in 10000 attempts, k=100: about 1 - (9900/10000).
        value = pass_at_k(10000, 1, 100)
        self.assertGreater(value, 0.0)
        self.assertLess(value, 0.02)
        self.assertEqual(pass_pow_k(10000, 9999, 100),
                         pass_pow_k(10000, 9999, 100))
        self.assertGreater(pass_pow_k(10000, 9999, 100), 0.98)

    def test_k_beyond_attempts_is_error_not_extrapolation(self):
        with self.assertRaises(ValueError):
            pass_at_k(5, 2, 6)
        with self.assertRaises(ValueError):
            pass_pow_k(5, 2, 10)

    def test_invalid_counts(self):
        for args in [(0, 0, 1), (5, 6, 1), (5, -1, 1), (5, 2, 0),
                     (5, 2, -1), (5.0, 2, 1), (5, 2, True), ("5", 2, 1)]:
            with self.assertRaises(ValueError, msg=str(args)):
                pass_at_k(*args)
            with self.assertRaises(ValueError, msg=str(args)):
                pass_pow_k(*args)


class TestSummariseSampling(unittest.TestCase):
    def test_aggregate_values(self):
        # t0 passes 3/3, t1 passes 2/3, t2 passes 0/3.
        summary = summarise_sampling(
            [report("PPF"), report("PFF"), report("PPF")], ks=[1, 2, 3])
        self.assertEqual(summary.attempts, 3)
        self.assertEqual(summary.ks, (1, 2, 3))
        self.assertAlmostEqual(summary.mean_pass_rate, 5 / 9)
        # pass@1 per task: 1, 2/3, 0. pass@3: 1, 1, 0.
        # pass^2 per task: 1, C(2,2)/C(3,2)=1/3, 0.
        self.assertAlmostEqual(summary.mean_pass_at(1), 5 / 9)
        self.assertAlmostEqual(summary.mean_pass_at(3), 2 / 3)
        self.assertAlmostEqual(summary.mean_pass_pow(2), 4 / 9)
        self.assertAlmostEqual(summary.mean_pass_pow(3), 1 / 3)
        self.assertEqual(summary.solved_tasks, ["t0", "t1"])
        self.assertEqual(summary.never_passed_tasks, ["t2"])
        self.assertEqual(summary.always_passed_tasks, ["t0"])

    def test_weighted_aggregate(self):
        summary = summarise_sampling(
            [report("PF", weights=[3.0, 1.0]),
             report("PF", weights=[3.0, 1.0])], ks=[1])
        self.assertAlmostEqual(summary.mean_pass_at(1), 0.5)
        self.assertAlmostEqual(summary.mean_pass_at(1, weighted=True), 0.75)

    def test_default_ks(self):
        summary = summarise_sampling([report("P")] * 4)
        self.assertEqual(summary.ks, (1, 4))
        single = summarise_sampling([report("P")])
        self.assertEqual(single.ks, (1,))

    def test_ks_deduped_and_sorted(self):
        summary = summarise_sampling([report("P")] * 3, ks=[3, 1, 3])
        self.assertEqual(summary.ks, (1, 3))

    def test_cost_accounting(self):
        summary = summarise_sampling(
            [report("PF", cost=0.10), report("PP", cost=0.10)], ks=[1, 2])
        self.assertAlmostEqual(summary.total_cost_usd, 0.40)
        self.assertAlmostEqual(summary.mean_cost_per_run_usd, 0.20)
        self.assertAlmostEqual(summary.cost_per_solved_task_usd, 0.20)

    def test_cost_per_solved_none_when_nothing_solved(self):
        summary = summarise_sampling([report("FF"), report("FF")])
        self.assertIsNone(summary.cost_per_solved_task_usd)
        self.assertIsNone(summary.to_dict()["cost_per_solved_task_usd"])

    def test_to_dict_is_json_serialisable(self):
        summary = summarise_sampling(
            [report("PF"), report("PP")], ks=[1, 2])
        payload = json.loads(json.dumps(summary.to_dict()))
        self.assertEqual(payload["attempts_per_task"], 2)
        self.assertEqual(payload["pass_at_k"], {"1": 0.75, "2": 1.0})
        self.assertEqual(payload["pass_pow_k"], {"1": 0.75, "2": 0.5})
        self.assertEqual(payload["per_task"][1]["passes"], 1)

    def test_summary_text_names_never_passed(self):
        text = summarise_sampling(
            [report("PF"), report("PF")], ks=[1, 2]).summary()
        self.assertIn("pass@2", text)
        self.assertIn("pass^2", text)
        self.assertIn("never passed: t1", text)

    def test_per_task_wilson_intervals_and_widest(self):
        # t0 passes 3/3, t1 passes 2/3, t2 passes 0/3.
        summary = summarise_sampling(
            [report("PPF"), report("PFF"), report("PPF")], ks=[1, 3])
        by_id = {t.task_id: t for t in summary.tasks}
        # pass^3 is 1.0 for t0, but 3 attempts prove little: the
        # pass rate interval still starts near 0.44.
        self.assertEqual(by_id["t0"].pass_pow[3], 1.0)
        self.assertAlmostEqual(by_id["t0"].pass_rate_ci[0], 0.439, places=3)
        self.assertEqual(by_id["t2"].pass_rate_ci[0], 0.0)
        self.assertAlmostEqual(by_id["t2"].pass_rate_ci[1], 0.561, places=3)
        widest = summary.widest_pass_rate_ci
        self.assertEqual(widest[0], "t1")
        self.assertAlmostEqual(widest[1], 0.208, places=3)
        self.assertAlmostEqual(widest[2], 0.939, places=3)
        payload = summary.to_dict()
        self.assertEqual(payload["confidence"], 0.95)
        self.assertEqual(payload["widest_pass_rate_ci"]["task_id"], "t1")
        self.assertIn("pass_rate_ci", payload["per_task"][0])
        self.assertIn("widest per task pass rate interval: t1 0.208 to 0.939",
                      summary.summary())

    def test_confidence_validated(self):
        for bad in (0.0, 1.0, -0.5):
            with self.assertRaises(ValueError):
                summarise_sampling([report("P")], confidence=bad)
        narrow = summarise_sampling([report("P"), report("F")],
                                    confidence=0.90)
        wide = summarise_sampling([report("P"), report("F")],
                                  confidence=0.99)
        self.assertLess(wide.tasks[0].pass_rate_ci[0],
                        narrow.tasks[0].pass_rate_ci[0])

    def test_mismatched_reports_rejected(self):
        with self.assertRaises(ValueError):
            summarise_sampling([])
        with self.assertRaises(ValueError):
            summarise_sampling([report("P", suite="a"),
                                report("P", suite="b")])
        with self.assertRaises(ValueError):
            summarise_sampling([report("P", version="1"),
                                report("P", version="2")])
        with self.assertRaises(ValueError):
            summarise_sampling([report("PP"), report("P")])
        with self.assertRaises(ValueError):
            summarise_sampling([report("P"), report("P")], ks=[3])
        with self.assertRaises(ValueError):
            summarise_sampling([report("P"), report("P")], ks=[])

    def test_duplicate_task_ids_rejected(self):
        dup = report("PP")
        dup.outcomes[1].task_id = "t0"
        with self.assertRaises(ValueError):
            summarise_sampling([dup, report("PP")])


def flaky_suite():
    return Suite(name="flaky", version="1", tasks=[
        Task(id="steady", prompt="say yes",
             grader={"type": "exact"}, expected="yes"),
        Task(id="coin", prompt="say yes",
             grader={"type": "exact"}, expected="yes"),
        Task(id="hopeless", prompt="say yes",
             grader={"type": "exact"}, expected="yes"),
    ])


class TestRunSampling(unittest.TestCase):
    def test_run_sampling_with_flaky_agent(self):
        calls = {"coin": 0}

        def agent(task):
            if task.task_id == "steady":
                return AgentResult("yes", cost_usd=0.01, latency_ms=5.0)
            if task.task_id == "coin":
                calls["coin"] += 1
                answer = "yes" if calls["coin"] % 2 == 1 else "no"
                return AgentResult(answer, cost_usd=0.01, latency_ms=5.0)
            return AgentResult("no", cost_usd=0.01, latency_ms=5.0)

        result = run_sampling(agent, flaky_suite(), attempts=4,
                              agent_name="flaky", ks=[1, 2, 4])
        self.assertEqual(len(result.reports), 4)
        self.assertEqual([r.metadata["attempt"] for r in result.reports],
                         [1, 2, 3, 4])
        summary = result.summary
        by_id = {t.task_id: t for t in summary.tasks}
        self.assertEqual(by_id["coin"].passes, 2)
        # pass@2 for 2 of 4: 1 - C(2,2)/C(4,2) = 5/6. pass^2 = 1/6.
        self.assertAlmostEqual(by_id["coin"].pass_at[2], 5 / 6)
        self.assertAlmostEqual(by_id["coin"].pass_pow[2], 1 / 6)
        self.assertEqual(summary.never_passed_tasks, ["hopeless"])
        self.assertAlmostEqual(summary.total_cost_usd, 0.12)

    def test_run_sampling_validates_attempts(self):
        agent = lambda task: "yes"  # noqa: E731
        for bad in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                run_sampling(agent, flaky_suite(), attempts=bad)
        with self.assertRaises(ValueError):
            run_sampling(agent, flaky_suite(), attempts=2, ks=[3])

    def test_bad_confidence_rejected_before_any_attempt_runs(self):
        calls = []

        def agent(task):
            calls.append(task.task_id)
            return "yes"

        with self.assertRaises(ValueError):
            run_sampling(agent, flaky_suite(), attempts=3, confidence=1.5)
        self.assertEqual(calls, [])


class TestSamplingCli(unittest.TestCase):
    def test_sample_command_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "summary.json"
            code = cli_main(["sample", "--suite", str(SMOKE),
                             "--agent", "good", "--attempts", "3",
                             "--k", "1", "3", "--out", str(out), "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["attempts_per_task"], 3)
            self.assertEqual(payload["pass_at_k"], {"1": 1.0, "3": 1.0})
            self.assertEqual(payload["pass_pow_k"], {"1": 1.0, "3": 1.0})

    def test_sample_bad_agent_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "summary.json"
            code = cli_main(["sample", "--suite", str(SMOKE),
                             "--agent", "bad", "--attempts", "2",
                             "--out", str(out)])
            self.assertEqual(code, 0)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["pass_at_k"]["2"], 0.0)
            self.assertEqual(len(payload["never_passed_tasks"]), 15)

    def test_sample_rejects_k_beyond_attempts(self):
        code = cli_main(["sample", "--suite", str(SMOKE), "--agent", "good",
                         "--attempts", "2", "--k", "5"])
        self.assertEqual(code, 2)

    def test_passk_from_saved_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, pattern in enumerate(["PPF", "PFF", "PPF"]):
                path = Path(tmp) / f"run{i}.json"
                report(pattern).save(path)
                paths.append(str(path))
            out = Path(tmp) / "summary.json"
            code = cli_main(["passk", "--inputs", *paths,
                             "--k", "1", "3", "--out", str(out)])
            self.assertEqual(code, 0)
            payload = json.loads(out.read_text())
            self.assertAlmostEqual(payload["pass_at_k"]["3"], 2 / 3, places=5)
            self.assertAlmostEqual(payload["pass_pow_k"]["3"], 1 / 3, places=5)

    def test_sample_and_passk_confidence_flag(self):
        code = cli_main(["sample", "--suite", str(SMOKE), "--agent", "good",
                         "--attempts", "2", "--confidence", "1.5"])
        self.assertEqual(code, 2)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, pattern in enumerate(["PP", "PF"]):
                path = Path(tmp) / f"run{i}.json"
                report(pattern).save(path)
                paths.append(str(path))
            out = Path(tmp) / "summary.json"
            code = cli_main(["passk", "--inputs", *paths,
                             "--confidence", "0.90", "--out", str(out)])
            self.assertEqual(code, 0)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["confidence"], 0.90)
            self.assertIn("widest_pass_rate_ci", payload)

    def test_module_cli_sample(self):
        proc = subprocess.run(
            [sys.executable, "-m", "agent_eval", "sample",
             "--suite", str(SMOKE), "--agent", "good",
             "--attempts", "2", "--k", "1", "2"],
            cwd=ROOT, capture_output=True, text=True,
            env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("pass@2 1.000", proc.stdout)
        self.assertIn("pass^2 1.000", proc.stdout)


if __name__ == "__main__":
    unittest.main()
