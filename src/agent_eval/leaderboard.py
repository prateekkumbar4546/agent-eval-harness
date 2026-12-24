"""Markdown reports and leaderboards.

Plain markdown on purpose: it renders in pull requests, wikis, and
terminals, and it diffs well when a leaderboard is committed to a repo.
"""

from __future__ import annotations

from .runner import RunReport


def _escape(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def leaderboard_markdown(reports: list[RunReport], title: str = "Leaderboard") -> str:
    """Rank reports by weighted score, then pass rate, then cost."""
    ranked = sorted(
        reports,
        key=lambda r: (-r.weighted_score, -r.pass_rate,
                       r.accounting().total_cost_usd, r.agent_name),
    )
    lines = [f"# {title}", ""]
    if ranked:
        suites = sorted({f"{r.suite_name} v{r.suite_version}" for r in ranked})
        lines.append("Suites: " + ", ".join(suites))
        lines.append("")
    lines.append("| Rank | Agent | Score | Pass rate | Passed | Cost (USD) | p95 latency (ms) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for i, report in enumerate(ranked, start=1):
        acct = report.accounting()
        lines.append(
            f"| {i} | {_escape(report.agent_name)} "
            f"| {report.weighted_score:.3f} "
            f"| {report.pass_rate:.1%} "
            f"| {report.passed}/{report.total} "
            f"| {acct.total_cost_usd:.4f} "
            f"| {acct.latency['p95']:.1f} |"
        )
    if not ranked:
        lines.append("| - | (no runs) | - | - | - | - | - |")
    lines.append("")
    lines.append("Ranked by weighted score, then pass rate, then total cost.")
    return "\n".join(lines) + "\n"


def report_markdown(report: RunReport) -> str:
    acct = report.accounting()
    lines = [
        f"# Eval report: {_escape(report.agent_name)}",
        "",
        f"Suite: {report.suite_name} v{report.suite_version}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Passed | {report.passed}/{report.total} |",
        f"| Pass rate | {report.pass_rate:.1%} |",
        f"| Weighted score | {report.weighted_score:.3f} |",
        f"| Mean score | {report.mean_score:.3f} |",
        f"| Total cost (USD) | {acct.total_cost_usd:.4f} |",
        f"| Unpriced tasks | {acct.unpriced_tasks} |",
        f"| Input tokens | {acct.input_tokens} |",
        f"| Output tokens | {acct.output_tokens} |",
        f"| Latency p50 (ms) | {acct.latency['p50']:.1f} |",
        f"| Latency p95 (ms) | {acct.latency['p95']:.1f} |",
    ]
    if acct.cost_per_passed_usd is not None:
        lines.append(f"| Cost per passed task (USD) | {acct.cost_per_passed_usd:.4f} |")
    lines += ["", "## Tasks", "",
              "| Task | Result | Score | Grader | Reason |",
              "|---|---|---:|---|---|"]
    for outcome in report.outcomes:
        result = "pass" if outcome.passed else "FAIL"
        lines.append(
            f"| {_escape(outcome.task_id)} | {result} | {outcome.score:.3f} "
            f"| {_escape(outcome.grader)} | {_escape(outcome.reason)} |")
    by_tag = report.by_tag()
    if by_tag:
        lines += ["", "## By tag", "",
                  "| Tag | Passed | Pass rate | Mean score |",
                  "|---|---:|---:|---:|"]
        for tag, stats in by_tag.items():
            lines.append(
                f"| {_escape(tag)} | {stats['passed']}/{stats['total']} "
                f"| {stats['pass_rate']:.1%} | {stats['mean_score']:.3f} |")
    return "\n".join(lines) + "\n"
