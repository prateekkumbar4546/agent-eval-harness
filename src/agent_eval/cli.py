"""Command line interface.

    python -m agent_eval demo
    python -m agent_eval run --suite examples/suites/smoke.json --agent good
    python -m agent_eval report --input report.json
    python -m agent_eval compare --baseline base.json --candidate cand.json
    python -m agent_eval compare --baseline base.json --candidate cand.json --stats
    python -m agent_eval stability --inputs run1.json run2.json run3.json
    python -m agent_eval sample --suite examples/suites/smoke.json --agent good --attempts 5 --k 1 3 5
    python -m agent_eval passk --inputs run1.json run2.json run3.json --k 1 3
    python -m agent_eval leaderboard --inputs a.json b.json
    python -m agent_eval failures --inputs a.json b.json
    python -m agent_eval slices --baseline base.json --candidate cand.json
    python -m agent_eval trend --inputs run1.json run2.json run3.json run4.json run5.json
    python -m agent_eval judge --input labels.json
    python -m agent_eval benchmark
    python -m agent_eval validate --suite examples/suites/smoke.json
    python -m agent_eval audit --suite examples/suites/smoke.json
    python -m agent_eval repeatability --inputs run1.json run2.json run3.json
    python -m agent_eval pareto --inputs a.json b.json c.json
    python -m agent_eval sprt --baseline base.json --candidate cand.json

Exit codes: 0 success, 1 a gate or benchmark failed, 2 usage or input
error. ``run`` exits 0 even when tasks fail, unless ``--fail-under``
sets a pass rate floor; grading a bad agent is a successful run.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .agents import AGENTS, AGENT_DESCRIPTIONS
from .demo import run_demo
from .failures import failures_markdown, summarise_failures
from .hygiene import audit_suite, hygiene_markdown
from .judge import JudgeGateThresholds, calibrate_judges, judge_markdown
from .leaderboard import leaderboard_markdown, report_markdown
from .pareto import pareto_markdown, summarise_pareto
from .regression import GateConfig, compare_reports
from .repeatability import (
    RepeatabilityThresholds,
    repeatability_markdown,
    summarise_repeatability,
)
from .runner import RunReport, run_suite
from .sampling import run_sampling, summarise_sampling
from .seeded_faults import run_seeded_faults
from .sequential import plan_sprt, sprt_markdown, sprt_paired
from .slices import compare_slices, slices_markdown
from .stats import compare_statistically, summarise_repeated
from .suites import SuiteError, load_suite
from .trend import summarise_trend, trend_markdown


def _add_run(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--suite", required=True, help="path to a suite JSON file")
    parser.add_argument("--agent", default="good",
                        help="example agent: " + ", ".join(
                            f"{name} ({AGENT_DESCRIPTIONS[name]})" for name in AGENTS))
    parser.add_argument("--out", help="write the JSON report here")
    parser.add_argument("--traces", help="write JSONL traces here")
    parser.add_argument("--markdown", help="write a markdown report here")
    parser.add_argument("--fail-under", type=float, default=None,
                        help="exit 1 when the pass rate is below this fraction")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-eval",
        description="Run task suites against agents, grade them, and gate regressions.")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser(
        "demo", help="grade the example agents on the bundled smoke "
                     "suite, no files of your own needed")
    demo.add_argument("--suite-out",
                      help="write the bundled suite JSON here so you "
                           "can edit it into your own")

    run = sub.add_parser("run", help="run a suite against an example agent")
    _add_run(run)

    report = sub.add_parser("report", help="print a markdown report for a saved run")
    report.add_argument("--input", required=True)
    report.add_argument("--out", help="write markdown here instead of stdout")

    compare = sub.add_parser("compare", help="gate a candidate run against a baseline")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--max-pass-rate-drop", type=float, default=0.0)
    compare.add_argument("--max-score-drop", type=float, default=0.0)
    compare.add_argument("--max-cost-increase-frac", type=float, default=None)
    compare.add_argument("--max-latency-increase-frac", type=float, default=None)
    compare.add_argument("--allow-new-failures", action="store_true")
    compare.add_argument("--min-pass-rate", type=float, default=None)
    compare.add_argument("--json", action="store_true", help="print the gate result as JSON")
    compare.add_argument("--stats", action="store_true",
                         help="add Wilson intervals, a paired bootstrap on the "
                              "pass rate delta, and an exact McNemar test")
    compare.add_argument("--confidence", type=float, default=0.95)
    compare.add_argument("--resamples", type=int, default=2000)
    compare.add_argument("--seed", type=int, default=0,
                         help="bootstrap seed, fixed so CI results reproduce")
    compare.add_argument("--fail-on-significant-regression", action="store_true",
                         help="exit 1 when the bootstrap interval for the pass "
                              "rate delta sits entirely below zero, even if the "
                              "threshold gate passes")

    stability = sub.add_parser(
        "stability", help="summarise repeated runs and name flaky tasks")
    stability.add_argument("--inputs", nargs="+", required=True)
    stability.add_argument("--confidence", type=float, default=0.95,
                           help="confidence for per task Wilson intervals")
    stability.add_argument("--json", action="store_true", help="print JSON")

    sample = sub.add_parser(
        "sample", help="run a suite repeatedly and report pass@k and pass^k")
    sample.add_argument("--suite", required=True)
    sample.add_argument("--agent", default="good",
                        help="example agent: " + ", ".join(sorted(AGENTS)))
    sample.add_argument("--attempts", type=int, default=5,
                        help="attempts per task; cost scales with this")
    sample.add_argument("--k", type=int, nargs="+", default=None,
                        help="k values to report, each at most --attempts "
                             "(default: 1 and --attempts)")
    sample.add_argument("--confidence", type=float, default=0.95,
                        help="confidence for per task Wilson intervals")
    sample.add_argument("--out", help="write the summary JSON here")
    sample.add_argument("--reports-dir",
                        help="save each attempt report JSON in this directory")
    sample.add_argument("--json", action="store_true", help="print JSON")

    passk = sub.add_parser(
        "passk", help="pass@k and pass^k from saved repeated runs")
    passk.add_argument("--inputs", nargs="+", required=True)
    passk.add_argument("--k", type=int, nargs="+", default=None,
                       help="k values to report, each at most the number "
                            "of input runs (default: 1 and the run count)")
    passk.add_argument("--confidence", type=float, default=0.95,
                       help="confidence for per task Wilson intervals")
    passk.add_argument("--out", help="write the summary JSON here")
    passk.add_argument("--json", action="store_true", help="print JSON")

    board = sub.add_parser("leaderboard", help="rank saved runs as markdown")
    board.add_argument("--inputs", nargs="+", required=True)
    board.add_argument("--title", default="Leaderboard")
    board.add_argument("--out", help="write markdown here instead of stdout")

    failures = sub.add_parser(
        "failures", help="classify failures across saved runs by cause")
    failures.add_argument("--inputs", nargs="+", required=True)
    failures.add_argument("--json", action="store_true", help="print JSON")
    failures.add_argument("--markdown", action="store_true",
                          help="print a markdown table")
    failures.add_argument("--out", help="write output here instead of stdout")


    slices = sub.add_parser(
        "slices", help="compare two runs tag by tag, with Holm correction")
    slices.add_argument("--baseline", required=True)
    slices.add_argument("--candidate", required=True)
    slices.add_argument("--confidence", type=float, default=0.95)
    slices.add_argument("--resamples", type=int, default=2000)
    slices.add_argument("--seed", type=int, default=0,
                        help="bootstrap seed, fixed so CI results reproduce")
    slices.add_argument("--min-tasks", type=int, default=1,
                        help="exclude tags with fewer tasks than this")
    slices.add_argument("--json", action="store_true", help="print JSON")
    slices.add_argument("--markdown", action="store_true",
                        help="print a markdown table")
    slices.add_argument("--out", help="write output here instead of stdout")
    slices.add_argument("--fail-on-slice-regression", action="store_true",
                        help="exit 1 when any tag regresses after Holm "
                             "correction, even if the overall pass rate "
                             "held or improved")

    trend = sub.add_parser(
        "trend", help="trend over saved runs, oldest first: slow drift "
                      "no single step gate can see")
    trend.add_argument("--inputs", nargs="+", required=True,
                       help="saved run reports, oldest first")
    trend.add_argument("--confidence", type=float, default=0.95)
    trend.add_argument("--permutations", type=int, default=2000,
                       help="permutations for the trend p-value")
    trend.add_argument("--seed", type=int, default=0,
                       help="permutation seed, fixed so CI results reproduce")
    trend.add_argument("--json", action="store_true", help="print JSON")
    trend.add_argument("--markdown", action="store_true",
                       help="print a markdown table")
    trend.add_argument("--out", help="write output here instead of stdout")
    trend.add_argument("--fail-on-decline", action="store_true",
                       help="exit 1 when the verdict is declining")

    judge = sub.add_parser(
        "judge", help="calibrate judges against gold labels: kappa, "
                      "per class precision and recall, ECE, and a "
                      "gating verdict")
    judge.add_argument("--input", required=True,
                       help='JSON file: {"gold": [...], "judges": '
                            '{"name": [...] or {"labels": [...], '
                            '"confidences": [...]}}}')
    judge.add_argument("--bins", type=int, default=10,
                       help="equal width confidence bins for ECE")
    judge.add_argument("--confidence", type=float, default=0.95,
                       help="confidence for Wilson accuracy intervals")
    judge.add_argument("--min-items", type=int, default=50,
                       help="smallest gold set that can earn a "
                            "gating verdict")
    judge.add_argument("--min-kappa", type=float, default=0.80)
    judge.add_argument("--max-ece", type=float, default=0.05)
    judge.add_argument("--json", action="store_true", help="print JSON")
    judge.add_argument("--markdown", action="store_true",
                       help="print a markdown table")
    judge.add_argument("--out", help="write output here instead of stdout")
    judge.add_argument("--fail-if-untrustworthy", action="store_true",
                       help="exit 1 when any judge is not trustworthy "
                            "for gating")

    repeatability = sub.add_parser(
        "repeatability", help="how much of a score is noise: flip "
                              "rate, Fleiss kappa across runs, "
                              "variance components, runs needed")
    repeatability.add_argument("--inputs", nargs="+", required=True,
                               help="saved run reports of the same "
                                    "suite by the same system")
    repeatability.add_argument("--confidence", type=float, default=0.95)
    repeatability.add_argument(
        "--target-half-width", type=float, default=0.02,
        help="half width the runs-needed estimate targets for the "
             "mean pass rate interval")
    repeatability.add_argument("--min-runs", type=int, default=3,
                               help="smallest run count that can earn "
                                    "a verdict")
    repeatability.add_argument("--max-flip-rate", type=float, default=0.05)
    repeatability.add_argument("--min-kappa", type=float, default=0.80)
    repeatability.add_argument("--json", action="store_true",
                               help="print JSON")
    repeatability.add_argument("--markdown", action="store_true",
                               help="print a markdown table")
    repeatability.add_argument("--out", help="write output here instead of stdout")
    repeatability.add_argument(
        "--fail-if-not-repeatable", action="store_true",
        help="exit 1 unless the verdict is repeatable")

    pareto = sub.add_parser(
        "pareto", help="quality, cost, and latency frontier across "
                       "saved runs: which runs are dominated, and "
                       "what each frontier step costs")
    pareto.add_argument("--inputs", nargs="+", required=True,
                        help="saved run reports of the same suite, "
                             "one per system or configuration")
    pareto.add_argument("--quality", default="weighted_score",
                        choices=["weighted_score", "pass_rate",
                                 "mean_score"])
    pareto.add_argument("--latency", default="p95",
                        choices=["p95", "p50", "mean"])
    pareto.add_argument("--quality-epsilon", type=float, default=0.0,
                        help="quality differences within this many "
                             "score points count as ties")
    pareto.add_argument("--cost-epsilon-frac", type=float, default=0.0,
                        help="cost differences within this fraction "
                             "count as ties")
    pareto.add_argument("--latency-epsilon-frac", type=float,
                        default=0.0,
                        help="latency differences within this "
                             "fraction count as ties")
    pareto.add_argument("--max-cost-usd", type=float, default=None,
                        help="selection ceiling on total cost")
    pareto.add_argument("--max-latency-ms", type=float, default=None,
                        help="selection ceiling on latency")
    pareto.add_argument("--min-quality", type=float, default=None,
                        help="selection floor on quality")
    pareto.add_argument("--json", action="store_true",
                        help="print JSON")
    pareto.add_argument("--markdown", action="store_true",
                        help="print a markdown table")
    pareto.add_argument("--out", help="write output here instead of stdout")
    pareto.add_argument(
        "--require-frontier", default=None, metavar="NAME",
        help="exit 1 unless the named run is on the frontier")

    sprt = sub.add_parser(
        "sprt", help="sequential probability ratio test over two "
                     "saved runs in task order: stop as soon as "
                     "the flips decide, with error rates that "
                     "survive peeking")
    sprt.add_argument("--baseline", required=True)
    sprt.add_argument("--candidate", required=True)
    sprt.add_argument("--direction", default="improvement",
                      choices=["improvement", "regression"],
                      help="which way H1 points; fix this before "
                           "looking at outcomes")
    sprt.add_argument("--theta1", type=float, default=0.65,
                      help="probability a flipped task flips in "
                           "the H1 direction under H1")
    sprt.add_argument("--alpha", type=float, default=0.05,
                      help="probability of accepting H1 under H0")
    sprt.add_argument("--beta", type=float, default=0.20,
                      help="probability of accepting H0 under H1")
    sprt.add_argument("--max-tasks", type=int, default=None,
                      help="truncate after this many tasks; hitting "
                           "the cap undecided is inconclusive")
    sprt.add_argument("--discordance-rate", type=float, default=None,
                      help="expected share of tasks that flip; "
                           "adds the planning numbers (expected "
                           "tasks, implied pass rate delta)")
    sprt.add_argument("--json", action="store_true",
                      help="print JSON")
    sprt.add_argument("--markdown", action="store_true",
                      help="print a markdown table")
    sprt.add_argument("--out", help="write output here instead of stdout")
    sprt.add_argument(
        "--fail-on-accept-h1", action="store_true",
        help="exit 1 when H1 is accepted (with --direction "
             "regression, the CI form of a sequential regression "
             "gate)")

    bench = sub.add_parser("benchmark", help="run the seeded-fault benchmark")
    bench.add_argument("--out", help="write benchmark JSON here")
    bench.add_argument("--json", action="store_true", help="print full JSON")

    validate = sub.add_parser("validate", help="validate a suite file")
    validate.add_argument("--suite", required=True)

    audit = sub.add_parser(
        "audit", help="audit a suite for duplicate, contradictory, "
                      "near-duplicate, and leaked-answer tasks")
    audit.add_argument("--suite", required=True)
    audit.add_argument("--near-threshold", type=float, default=0.85,
                       help="prompt token similarity that counts as a "
                            "near duplicate")
    audit.add_argument("--json", action="store_true", help="print JSON")
    audit.add_argument("--strict", action="store_true",
                       help="exit 1 on warnings too, not only errors")
    return parser


def _judge_payload(payload):
    """Gold labels, judge labels, and confidences from a JSON file.

    Accepts {"gold": [...], "judges": {"name": [...]}} with an
    optional {"labels": [...], "confidences": [...]} per judge, or a
    single "judge" list. Anything else is an input error that says
    what shape was expected, not a traceback.
    """
    if not isinstance(payload, dict) or "gold" not in payload:
        raise ValueError(
            'judge input must be a JSON object with "gold" labels and '
            '"judges" (or a single "judge")')
    gold = payload["gold"]
    if not isinstance(gold, list):
        raise ValueError('"gold" must be a list of labels')
    raw = payload.get("judges")
    if raw is None and "judge" in payload:
        raw = {"judge": payload["judge"]}
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            '"judges" must be an object mapping judge names to label '
            'lists, or supply a single "judge" list')
    judges = {}
    confidences = {}
    for name, entry in raw.items():
        if isinstance(entry, dict):
            labels = entry.get("labels")
            conf = entry.get("confidences")
        else:
            labels, conf = entry, None
        if not isinstance(labels, list):
            raise ValueError(
                f'judge {name!r} must be a list of labels or an '
                f'object with "labels" and optional "confidences"')
        if conf is not None and not isinstance(conf, list):
            raise ValueError(
                f'judge {name!r} "confidences" must be a list of '
                f'numbers between 0 and 1')
        judges[name] = labels
        confidences[name] = conf
    return gold, judges, confidences


def _write_or_print(text: str, out: str | None) -> None:
    if out:
        Path(out).write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text, end="" if text.endswith("\n") else "\n")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            print(run_demo(suite_out=args.suite_out), end="")
            return 0

        if args.command == "validate":
            suite = load_suite(args.suite)
            print(f"suite {suite.name} v{suite.version}: {len(suite.tasks)} tasks, valid")
            return 0

        if args.command == "audit":
            suite = load_suite(args.suite)
            report = audit_suite(suite, near_threshold=args.near_threshold)
            if args.json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                print(hygiene_markdown(report), end="")
            if report.errors or (args.strict and report.warnings):
                return 1
            return 0

        if args.command == "run":
            if args.agent not in AGENTS:
                print(f"unknown agent {args.agent!r}; choose from {sorted(AGENTS)}",
                      file=sys.stderr)
                return 2
            suite = load_suite(args.suite)
            report = run_suite(
                AGENTS[args.agent], suite, agent_name=args.agent,
                trace_path=args.traces,
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            print(report.headline())
            for outcome in report.outcomes:
                mark = "pass" if outcome.passed else "FAIL"
                print(f"  [{mark}] {outcome.task_id}: {outcome.reason}")
            if args.out:
                report.save(args.out)
                print(f"wrote {args.out}")
            if args.traces:
                print(f"wrote {args.traces}")
            if args.markdown:
                Path(args.markdown).write_text(report_markdown(report), encoding="utf-8")
                print(f"wrote {args.markdown}")
            if args.fail_under is not None and report.pass_rate < args.fail_under:
                print(f"pass rate {report.pass_rate:.3f} below floor {args.fail_under:.3f}",
                      file=sys.stderr)
                return 1
            return 0

        if args.command == "report":
            report = RunReport.load(args.input)
            _write_or_print(report_markdown(report), args.out)
            return 0

        if args.command == "compare":
            baseline = RunReport.load(args.baseline)
            candidate = RunReport.load(args.candidate)
            result = compare_reports(baseline, candidate, GateConfig(
                max_pass_rate_drop=args.max_pass_rate_drop,
                max_score_drop=args.max_score_drop,
                max_cost_increase_frac=args.max_cost_increase_frac,
                max_latency_p95_increase_frac=args.max_latency_increase_frac,
                allow_new_failures=args.allow_new_failures,
                min_pass_rate=args.min_pass_rate,
            ))
            stats = None
            if args.stats or args.fail_on_significant_regression:
                stats = compare_statistically(
                    baseline, candidate, confidence=args.confidence,
                    resamples=args.resamples, seed=args.seed)
            if args.json:
                payload = result.to_dict()
                if stats is not None:
                    payload["statistics"] = stats.to_dict()
                print(json.dumps(payload, indent=2))
            else:
                print(f"baseline:  {baseline.headline()}")
                print(f"candidate: {candidate.headline()}")
                print(result.summary())
                if result.fixed:
                    print(f"fixed tasks: {result.fixed}")
                if stats is not None:
                    print(stats.summary())
            if not result.passed:
                return 1
            if stats is not None and args.fail_on_significant_regression \
                    and stats.verdict == "regression":
                return 1
            return 0

        if args.command == "stability":
            reports = [RunReport.load(path) for path in args.inputs]
            summary = summarise_repeated(reports, confidence=args.confidence)
            if args.json:
                print(json.dumps(summary.to_dict(), indent=2))
            else:
                print(summary.summary())
            return 0

        if args.command == "sample":
            if args.agent not in AGENTS:
                print(f"unknown agent {args.agent!r}; choose from {sorted(AGENTS)}",
                      file=sys.stderr)
                return 2
            suite = load_suite(args.suite)
            result = run_sampling(
                AGENTS[args.agent], suite, attempts=args.attempts,
                agent_name=args.agent, ks=args.k, confidence=args.confidence,
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            if args.reports_dir:
                directory = Path(args.reports_dir)
                directory.mkdir(parents=True, exist_ok=True)
                for i, attempt_report in enumerate(result.reports, 1):
                    attempt_report.save(directory / f"attempt-{i}.json")
                print(f"wrote {len(result.reports)} attempt reports to {directory}")
            payload = result.summary.to_dict()
            if args.out:
                Path(args.out).write_text(json.dumps(payload, indent=2) + "\n",
                                          encoding="utf-8")
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(result.summary.summary())
                if args.out:
                    print(f"wrote {args.out}")
            return 0

        if args.command == "passk":
            reports = [RunReport.load(path) for path in args.inputs]
            summary = summarise_sampling(reports, ks=args.k,
                                         confidence=args.confidence)
            payload = summary.to_dict()
            if args.out:
                Path(args.out).write_text(json.dumps(payload, indent=2) + "\n",
                                          encoding="utf-8")
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(summary.summary())
                if args.out:
                    print(f"wrote {args.out}")
            return 0

        if args.command == "leaderboard":
            reports = [RunReport.load(path) for path in args.inputs]
            _write_or_print(leaderboard_markdown(reports, title=args.title), args.out)
            return 0

        if args.command == "failures":
            reports = [RunReport.load(path) for path in args.inputs]
            summary = summarise_failures(reports)
            if args.json:
                text = json.dumps(summary.to_dict(), indent=2) + "\n"
            elif args.markdown:
                text = failures_markdown(summary)
            else:
                text = summary.summary() + "\n"
            _write_or_print(text, args.out)
            return 0


        if args.command == "slices":
            baseline = RunReport.load(args.baseline)
            candidate = RunReport.load(args.candidate)
            summary = compare_slices(
                baseline, candidate, confidence=args.confidence,
                resamples=args.resamples, seed=args.seed,
                min_tasks=args.min_tasks)
            if args.json:
                text = json.dumps(summary.to_dict(), indent=2) + "\n"
            elif args.markdown:
                text = slices_markdown(summary)
            else:
                text = summary.summary() + "\n"
            _write_or_print(text, args.out)
            if args.fail_on_slice_regression and summary.regressed_slices:
                return 1
            return 0

        if args.command == "trend":
            reports = [RunReport.load(path) for path in args.inputs]
            summary = summarise_trend(
                reports, confidence=args.confidence,
                permutations=args.permutations, seed=args.seed)
            if args.json:
                text = json.dumps(summary.to_dict(), indent=2) + "\n"
            elif args.markdown:
                text = trend_markdown(summary)
            else:
                text = summary.summary() + "\n"
            _write_or_print(text, args.out)
            if args.fail_on_decline and summary.verdict == "declining":
                return 1
            return 0

        if args.command == "judge":
            payload = json.loads(
                Path(args.input).read_text(encoding="utf-8"))
            gold, judges, confidences = _judge_payload(payload)
            summary = calibrate_judges(
                gold, judges, confidences, bins=args.bins,
                confidence=args.confidence,
                thresholds=JudgeGateThresholds(
                    min_items=args.min_items, min_kappa=args.min_kappa,
                    max_ece=args.max_ece))
            if args.json:
                text = json.dumps(summary.to_dict(), indent=2) + "\n"
            elif args.markdown:
                text = judge_markdown(summary)
            else:
                text = summary.summary() + "\n"
            _write_or_print(text, args.out)
            if args.fail_if_untrustworthy and len(
                    summary.trustworthy_judges) != len(summary.judges):
                return 1
            return 0

        if args.command == "repeatability":
            reports = [RunReport.load(path) for path in args.inputs]
            summary = summarise_repeatability(
                reports, confidence=args.confidence,
                target_half_width=args.target_half_width,
                thresholds=RepeatabilityThresholds(
                    min_runs=args.min_runs,
                    max_flip_rate=args.max_flip_rate,
                    min_kappa=args.min_kappa))
            if args.json:
                text = json.dumps(summary.to_dict(), indent=2) + "\n"
            elif args.markdown:
                text = repeatability_markdown(summary)
            else:
                text = summary.summary() + "\n"
            _write_or_print(text, args.out)
            if args.fail_if_not_repeatable and not summary.repeatable:
                return 1
            return 0

        if args.command == "pareto":
            reports = [RunReport.load(path) for path in args.inputs]
            summary = summarise_pareto(
                reports, quality=args.quality, latency=args.latency,
                quality_epsilon=args.quality_epsilon,
                cost_epsilon_frac=args.cost_epsilon_frac,
                latency_epsilon_frac=args.latency_epsilon_frac)
            constrained = any(
                value is not None for value in (
                    args.max_cost_usd, args.max_latency_ms,
                    args.min_quality))
            selection = summary.select(
                max_cost_usd=args.max_cost_usd,
                max_latency_ms=args.max_latency_ms,
                min_quality=args.min_quality) if constrained else None
            if args.json:
                payload = summary.to_dict()
                if selection is not None:
                    payload["selection"] = [e.name for e in selection]
                text = json.dumps(payload, indent=2) + "\n"
            elif args.markdown:
                text = pareto_markdown(summary)
                if selection is not None:
                    names = ", ".join(e.name for e in selection) \
                        or "(none meet the constraints)"
                    text += f"\nSelection under constraints: {names}.\n"
            else:
                text = summary.summary() + "\n"
                if selection is not None:
                    names = ", ".join(e.name for e in selection) \
                        or "(none meet the constraints)"
                    text += f"  selection under constraints: {names}\n"
            _write_or_print(text, args.out)
            if args.require_frontier is not None:
                # entry() raises ValueError for an unknown name,
                # which the handler below reports as an input error.
                if not summary.entry(args.require_frontier).frontier:
                    print(f"{args.require_frontier} is dominated, "
                          f"not on the frontier", file=sys.stderr)
                    return 1
            return 0

        if args.command == "sprt":
            baseline = RunReport.load(args.baseline)
            candidate = RunReport.load(args.candidate)
            result = sprt_paired(
                baseline, candidate, theta1=args.theta1,
                alpha=args.alpha, beta=args.beta,
                direction=args.direction, max_tasks=args.max_tasks)
            plan = plan_sprt(
                theta1=args.theta1, alpha=args.alpha,
                beta=args.beta, direction=args.direction,
                discordance_rate=args.discordance_rate)
            if args.json:
                payload = result.to_dict()
                payload["plan"] = plan.to_dict()
                text = json.dumps(payload, indent=2) + "\n"
            elif args.markdown:
                text = sprt_markdown(result)
            else:
                text = result.summary() + "\n"
                if args.discordance_rate is not None:
                    text += plan.summary() + "\n"
            _write_or_print(text, args.out)
            if args.fail_on_accept_h1 \
                    and result.decision == "accept_h1":
                return 1
            return 0

        if args.command == "benchmark":
            result = run_seeded_faults()
            if args.out:
                Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                for item in result["results"]:
                    mark = "caught" if item["caught"] else "MISSED"
                    print(f"  [{mark}] {item['fault']} ({item['mechanism']})")
                print(f"seeded faults: {result['caught']}/{result['total']} caught")
                if args.out:
                    print(f"wrote {args.out}")
            return 0 if result["caught"] == result["total"] else 1
    except (SuiteError, OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
