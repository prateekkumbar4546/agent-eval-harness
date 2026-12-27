import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from agent_eval import pareto_markdown, summarise_pareto
from agent_eval.cli import main as cli_main
from agent_eval.runner import RunReport, TaskOutcome


def report(name, score, total_cost, latency, tasks=4, suite="s",
           version="1", weights=None, scores=None, latencies=None,
           passed=None, priced=True):
    outcomes = []
    for i in range(tasks):
        item_score = scores[i] if scores is not None else score
        outcomes.append(TaskOutcome(
            task_id=f"t{i}",
            passed=(passed[i] if passed is not None
                    else item_score >= 0.5),
            score=item_score,
            weight=weights[i] if weights is not None else 1.0,
            grader="exact", reason="",
            cost_usd=total_cost / tasks, priced=priced,
            latency_ms=(latencies[i] if latencies is not None
                        else latency)))
    return RunReport(suite_name=suite, suite_version=version,
                     agent_name=name, outcomes=outcomes)


def classic():
    # Hand placed: cheap and weak, mid, strong, a twin of strong,
    # and one run strong beats on every axis.
    return [
        report("cheap", 0.70, 5.0, 200.0),
        report("mid", 0.80, 10.0, 100.0),
        report("strong", 0.90, 20.0, 120.0),
        report("twin", 0.90, 20.0, 120.0),
        report("bloated", 0.85, 20.0, 150.0),
    ]


class FrontierTests(unittest.TestCase):
    def test_frontier_and_dominated(self):
        summary = summarise_pareto(classic())
        self.assertEqual([e.name for e in summary.frontier],
                         ["cheap", "mid", "strong", "twin"])
        self.assertEqual([e.name for e in summary.dominated],
                         ["bloated"])
        bloated = summary.entry("bloated")
        self.assertEqual(bloated.dominated_by, ["strong", "twin"])
        self.assertEqual(bloated.layer, 2)
        self.assertFalse(bloated.frontier)
        self.assertEqual(summary.entry("strong").dominates,
                         ["bloated"])

    def test_identical_twins_both_stay(self):
        summary = summarise_pareto([
            report("a", 0.9, 1.0, 100.0),
            report("b", 0.9, 1.0, 100.0)])
        self.assertEqual(sorted(e.name for e in summary.frontier),
                         ["a", "b"])
        self.assertEqual(summary.dominated, [])

    def test_cheaper_weaker_is_a_trade_not_dominated(self):
        summary = summarise_pareto([
            report("cheap", 0.5, 1.0, 100.0),
            report("strong", 0.9, 10.0, 100.0)])
        self.assertEqual(len(summary.frontier), 2)

    def test_faster_weaker_is_a_trade_not_dominated(self):
        summary = summarise_pareto([
            report("swift", 0.8, 10.0, 50.0),
            report("strong", 0.9, 10.0, 500.0)])
        self.assertEqual(len(summary.frontier), 2)

    def test_same_quality_more_cost_and_latency_is_dominated(self):
        summary = summarise_pareto([
            report("plain", 1.0, 1.0, 100.0),
            report("pricey", 1.0, 100.0, 300.0)])
        self.assertEqual([e.name for e in summary.frontier],
                         ["plain"])
        self.assertEqual(summary.entry("pricey").dominated_by,
                         ["plain"])

    def test_layers_peel_in_order(self):
        # Each run beats the next on every axis, so layers are
        # 1, 2, 3 in quality order.
        summary = summarise_pareto([
            report("best", 0.9, 1.0, 100.0),
            report("middle", 0.8, 2.0, 200.0),
            report("worst", 0.7, 3.0, 300.0)])
        self.assertEqual(
            {e.name: e.layer for e in summary.entries},
            {"best": 1, "middle": 2, "worst": 3})
        self.assertEqual(summary.entry("worst").dominated_by,
                         ["best", "middle"])

    def test_picks(self):
        summary = summarise_pareto(classic())
        self.assertEqual(summary.best_quality.name, "strong")
        self.assertEqual(summary.cheapest.name, "cheap")
        self.assertEqual(summary.fastest.name, "mid")
        self.assertIn(summary.closest_to_ideal.name,
                      [e.name for e in summary.frontier])

    def test_entry_fields(self):
        summary = summarise_pareto(classic())
        mid = summary.entry("mid")
        self.assertAlmostEqual(mid.quality, 0.80)
        self.assertAlmostEqual(mid.total_cost_usd, 10.0)
        self.assertAlmostEqual(mid.cost_per_task_usd, 2.5)
        self.assertAlmostEqual(mid.cost_per_passed_usd, 2.5)
        self.assertEqual(mid.passed, 4)
        self.assertEqual(mid.latency_ms, 100.0)

    def test_no_passes_cost_per_passed_is_none(self):
        summary = summarise_pareto([
            report("weak", 0.1, 1.0, 100.0),
            report("strong", 0.9, 2.0, 100.0)])
        self.assertIsNone(summary.entry("weak").cost_per_passed_usd)


class TradeoffTests(unittest.TestCase):
    def test_steps_are_hand_computed(self):
        summary = summarise_pareto(classic())
        steps = {(s.from_name, s.to_name): s
                 for s in summary.tradeoffs}
        step = steps[("cheap", "mid")]
        self.assertAlmostEqual(step.quality_delta, 0.10)
        self.assertAlmostEqual(step.cost_delta_usd, 5.0)
        self.assertAlmostEqual(step.cost_ratio, 2.0)
        self.assertAlmostEqual(step.latency_delta_ms, -100.0)
        # $5 for +0.10 quality is $50 per full quality point.
        self.assertAlmostEqual(step.cost_per_quality, 50.0)
        step = steps[("mid", "strong")]
        self.assertAlmostEqual(step.cost_per_quality, 100.0)
        # The twin step buys nothing measurable.
        step = steps[("strong", "twin")]
        self.assertAlmostEqual(step.quality_delta, 0.0)
        self.assertIsNone(step.cost_per_quality)

    def test_step_buying_speed_has_no_quality_ratio(self):
        summary = summarise_pareto([
            report("balanced", 0.85, 0.40, 350.0),
            report("swift", 0.80, 0.60, 120.0),
            report("premium", 0.92, 1.60, 500.0)])
        step = summary.tradeoffs[0]
        self.assertEqual((step.from_name, step.to_name),
                         ("balanced", "swift"))
        self.assertAlmostEqual(step.quality_delta, -0.05)
        self.assertAlmostEqual(step.latency_delta_ms, -230.0)
        self.assertIsNone(step.cost_per_quality)

    def test_zero_cost_ratio_is_none_not_infinite(self):
        summary = summarise_pareto([
            report("free", 0.7, 0.0, 100.0),
            report("paid", 0.9, 1.0, 100.0)])
        self.assertIsNone(summary.tradeoffs[0].cost_ratio)
        self.assertAlmostEqual(
            summary.tradeoffs[0].cost_per_quality, 5.0)


class MetricChoiceTests(unittest.TestCase):
    def test_pass_rate_quality(self):
        # Weighted score prefers a, pass rate prefers b.
        a = report("a", 0.0, 1.0, 100.0, scores=[1.0, 1.0, 0.9, 0.0],
                   passed=[True, True, False, False])
        b = report("b", 0.0, 2.0, 100.0, scores=[0.6, 0.6, 0.6, 0.0],
                   passed=[True, True, True, False])
        weighted = summarise_pareto([a, b])
        self.assertAlmostEqual(weighted.entry("a").quality, 0.725)
        by_pass = summarise_pareto([a, b], quality="pass_rate")
        self.assertAlmostEqual(by_pass.entry("a").quality, 0.5)
        self.assertAlmostEqual(by_pass.entry("b").quality, 0.75)
        self.assertEqual(by_pass.best_quality.name, "b")

    def test_weighted_against_mean(self):
        a = report("a", 0.0, 1.0, 100.0, scores=[1.0, 0.0, 0.0, 0.0],
                   weights=[7.0, 1.0, 1.0, 1.0])
        b = report("b", 0.5, 1.0, 100.0, weights=[7.0, 1.0, 1.0, 1.0])
        weighted = summarise_pareto([a, b])
        self.assertAlmostEqual(weighted.entry("a").quality, 0.7)
        mean = summarise_pareto([a, b], quality="mean_score")
        self.assertAlmostEqual(mean.entry("a").quality, 0.25)
        self.assertEqual(mean.best_quality.name, "b")

    def test_latency_metric_choice(self):
        # a is usually fast with one slow task, b is steady.
        a = report("a", 0.9, 1.0, 0.0,
                   latencies=[10.0, 10.0, 10.0, 1000.0])
        b = report("b", 0.9, 1.0, 100.0)
        p95 = summarise_pareto([a, b])
        self.assertEqual([e.name for e in p95.frontier], ["b"])
        p50 = summarise_pareto([a, b], latency="p50")
        self.assertEqual([e.name for e in p50.frontier], ["a"])
        mean = summarise_pareto([a, b], latency="mean")
        self.assertAlmostEqual(mean.entry("a").latency_ms, 257.5)


class EpsilonTests(unittest.TestCase):
    def test_cost_epsilon_lets_quality_win(self):
        reports = [report("better", 0.90, 11.0, 100.0),
                   report("cheaper", 0.80, 10.0, 100.0)]
        exact = summarise_pareto(reports)
        self.assertEqual(len(exact.frontier), 2)
        tolerant = summarise_pareto(reports, cost_epsilon_frac=0.15)
        self.assertEqual([e.name for e in tolerant.frontier],
                         ["better"])
        self.assertIn("epsilon tolerances", tolerant.summary())

    def test_quality_epsilon_lets_cost_and_speed_win(self):
        reports = [report("lean", 0.895, 10.0, 100.0),
                   report("heavy", 0.90, 20.0, 200.0)]
        exact = summarise_pareto(reports)
        self.assertEqual(len(exact.frontier), 2)
        tolerant = summarise_pareto(reports, quality_epsilon=0.01)
        self.assertEqual([e.name for e in tolerant.frontier],
                         ["lean"])

    def test_difference_inside_epsilon_never_decides_alone(self):
        # Slightly better quality, same cost and latency, but the
        # quality gap is inside the tolerance: no dominance.
        reports = [report("a", 0.905, 10.0, 100.0),
                   report("b", 0.90, 10.0, 100.0)]
        tolerant = summarise_pareto(reports, quality_epsilon=0.01)
        self.assertEqual(len(tolerant.frontier), 2)

    def test_epsilon_validation(self):
        reports = classic()
        for kwargs in ({"quality_epsilon": -0.1},
                       {"quality_epsilon": 1.1},
                       {"cost_epsilon_frac": -0.1},
                       {"cost_epsilon_frac": 1.0},
                       {"latency_epsilon_frac": float("nan")}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                summarise_pareto(reports, **kwargs)


class SelectionTests(unittest.TestCase):
    def test_constraints_filter_then_rank(self):
        summary = summarise_pareto(classic())
        chosen = summary.select(max_cost_usd=10.0)
        self.assertEqual([e.name for e in chosen], ["mid", "cheap"])
        chosen = summary.select(min_quality=0.85,
                                max_latency_ms=130.0)
        self.assertEqual([e.name for e in chosen],
                         ["strong", "twin"])
        chosen = summary.select(frontier_only=True, min_quality=0.85)
        self.assertEqual([e.name for e in chosen],
                         ["strong", "twin"])

    def test_no_run_meets_constraints(self):
        summary = summarise_pareto(classic())
        self.assertEqual(summary.select(max_cost_usd=1.0), [])

    def test_selection_validation(self):
        summary = summarise_pareto(classic())
        for kwargs in ({"max_cost_usd": -1.0},
                       {"max_latency_ms": float("inf")},
                       {"min_quality": -0.1}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                summary.select(**kwargs)


class WarningTests(unittest.TestCase):
    def test_unpriced_tasks_warn(self):
        summary = summarise_pareto([
            report("a", 0.9, 0.0, 100.0, priced=False),
            report("b", 0.8, 1.0, 100.0)])
        self.assertTrue(any("unpriced" in w and "a " in w
                            for w in summary.warnings))

    def test_zero_cost_axis_warns(self):
        summary = summarise_pareto([
            report("a", 0.9, 0.0, 100.0),
            report("b", 0.8, 0.0, 200.0)])
        self.assertTrue(any("zero cost" in w
                            for w in summary.warnings))

    def test_equal_quality_warns(self):
        summary = summarise_pareto([
            report("a", 0.9, 1.0, 100.0),
            report("b", 0.9, 2.0, 200.0)])
        self.assertTrue(any("same quality" in w
                            for w in summary.warnings))


class ValidationTests(unittest.TestCase):
    def test_needs_two_runs(self):
        with self.assertRaises(ValueError):
            summarise_pareto([report("a", 0.9, 1.0, 100.0)])
        with self.assertRaises(ValueError):
            summarise_pareto([])

    def test_duplicate_names_refused(self):
        with self.assertRaises(ValueError):
            summarise_pareto([report("a", 0.9, 1.0, 100.0),
                              report("a", 0.8, 1.0, 100.0)])

    def test_different_suite_or_version_refused(self):
        with self.assertRaises(ValueError):
            summarise_pareto([report("a", 0.9, 1.0, 100.0),
                              report("b", 0.8, 1.0, 100.0,
                                     suite="other")])
        with self.assertRaises(ValueError):
            summarise_pareto([report("a", 0.9, 1.0, 100.0),
                              report("b", 0.8, 1.0, 100.0,
                                     version="2")])

    def test_different_tasks_or_weights_refused(self):
        with self.assertRaises(ValueError):
            summarise_pareto([report("a", 0.9, 1.0, 100.0),
                              report("b", 0.8, 1.0, 100.0, tasks=5)])
        with self.assertRaises(ValueError):
            summarise_pareto([
                report("a", 0.9, 1.0, 100.0,
                       weights=[2.0, 1.0, 1.0, 1.0]),
                report("b", 0.8, 1.0, 100.0)])

    def test_bad_metrics_refused(self):
        with self.assertRaises(ValueError):
            summarise_pareto(classic(), quality="vibes")
        with self.assertRaises(ValueError):
            summarise_pareto(classic(), latency="p99")

    def test_corrupt_outcomes_refused(self):
        good = report("good", 0.9, 1.0, 100.0)
        for mutate in (
                lambda r: setattr(r.outcomes[0], "cost_usd", -1.0),
                lambda r: setattr(r.outcomes[0], "latency_ms", -1.0),
                lambda r: setattr(r.outcomes[0], "score", 1.5),
                lambda r: setattr(r.outcomes[0], "weight", 0.0),
                lambda r: setattr(r.outcomes[1], "task_id", "t0")):
            bad = report("bad", 0.8, 1.0, 100.0)
            mutate(bad)
            with self.assertRaises(ValueError):
                summarise_pareto([good, bad])

    def test_unknown_entry_name(self):
        summary = summarise_pareto(classic())
        with self.assertRaises(ValueError):
            summary.entry("nope")


class OutputTests(unittest.TestCase):
    def test_to_dict_is_json_ready(self):
        payload = summarise_pareto(classic()).to_dict()
        text = json.dumps(payload)
        self.assertIn('"frontier"', text)
        self.assertEqual(payload["frontier"],
                         ["cheap", "mid", "strong", "twin"])
        self.assertEqual(payload["dominated"], ["bloated"])
        self.assertEqual(len(payload["tradeoffs"]), 3)

    def test_summary_and_markdown_name_the_facts(self):
        summary = summarise_pareto(classic())
        text = summary.summary()
        self.assertIn("bloated", text)
        self.assertIn("dominated by strong, twin", text)
        self.assertIn("per +0.01 quality", text)
        markdown = pareto_markdown(summary)
        self.assertIn("| bloated | 0.850 | 20.0000 | 150.0 | 2 "
                      "| no | strong, twin |", markdown)


class CliTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli_main(argv)
        return code, out.getvalue(), err.getvalue()

    def write_reports(self, directory):
        paths = []
        for item in classic():
            path = Path(directory) / f"{item.agent_name}.json"
            item.save(path)
            paths.append(str(path))
        return paths

    def test_pareto_command(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_reports(directory)
            code, out, _ = self.run_cli(["pareto", "--inputs", *paths])
            self.assertEqual(code, 0)
            self.assertIn("frontier, cheapest first", out)
            self.assertIn("bloated", out)

    def test_pareto_json_and_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_reports(directory)
            code, out, _ = self.run_cli([
                "pareto", "--inputs", *paths, "--json",
                "--max-cost-usd", "10"])
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["selection"], ["mid", "cheap"])

    def test_pareto_markdown_out(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_reports(directory)
            target = Path(directory) / "frontier.md"
            code, out, _ = self.run_cli([
                "pareto", "--inputs", *paths, "--markdown",
                "--out", str(target)])
            self.assertEqual(code, 0)
            self.assertIn("# Pareto frontier", target.read_text())

    def test_require_frontier_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_reports(directory)
            code, _, _ = self.run_cli([
                "pareto", "--inputs", *paths,
                "--require-frontier", "mid"])
            self.assertEqual(code, 0)
            code, _, err = self.run_cli([
                "pareto", "--inputs", *paths,
                "--require-frontier", "bloated"])
            self.assertEqual(code, 1)
            self.assertIn("dominated", err)
            code, _, _ = self.run_cli([
                "pareto", "--inputs", *paths,
                "--require-frontier", "nope"])
            self.assertEqual(code, 2)

    def test_pareto_input_error_exit_two(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_reports(directory)
            code, _, err = self.run_cli(
                ["pareto", "--inputs", paths[0]])
            self.assertEqual(code, 2)
            self.assertIn("at least two", err)


if __name__ == "__main__":
    unittest.main()
