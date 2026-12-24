"""Command line interface.

    python -m agent_eval run --suite examples/suites/smoke.json --agent good
    python -m agent_eval report --input report.json
    python -m agent_eval compare --baseline base.json --candidate cand.json
    python -m agent_eval leaderboard --inputs a.json b.json
    python -m agent_eval benchmark
    python -m agent_eval validate --suite examples/suites/smoke.json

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
from .leaderboard import leaderboard_markdown, report_markdown
from .regression import GateConfig, compare_reports
from .runner import RunReport, run_suite
from .seeded_faults import run_seeded_faults
from .suites import SuiteError, load_suite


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

    board = sub.add_parser("leaderboard", help="rank saved runs as markdown")
    board.add_argument("--inputs", nargs="+", required=True)
    board.add_argument("--title", default="Leaderboard")
    board.add_argument("--out", help="write markdown here instead of stdout")

    bench = sub.add_parser("benchmark", help="run the seeded-fault benchmark")
    bench.add_argument("--out", help="write benchmark JSON here")
    bench.add_argument("--json", action="store_true", help="print full JSON")

    validate = sub.add_parser("validate", help="validate a suite file")
    validate.add_argument("--suite", required=True)
    return parser


def _write_or_print(text: str, out: str | None) -> None:
    if out:
        Path(out).write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text, end="" if text.endswith("\n") else "\n")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            suite = load_suite(args.suite)
            print(f"suite {suite.name} v{suite.version}: {len(suite.tasks)} tasks, valid")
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
            if args.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print(f"baseline:  {baseline.headline()}")
                print(f"candidate: {candidate.headline()}")
                print(result.summary())
                if result.fixed:
                    print(f"fixed tasks: {result.fixed}")
            return 0 if result.passed else 1

        if args.command == "leaderboard":
            reports = [RunReport.load(path) for path in args.inputs]
            _write_or_print(leaderboard_markdown(reports, title=args.title), args.out)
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
    except (SuiteError, OSError, json.JSONDecodeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
