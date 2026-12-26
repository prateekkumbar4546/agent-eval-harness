"""Bundled demo: a first run that needs no files of your own.

The smoke suite ships inside the package, so an installed copy can
grade the example agents immediately:

    agent-eval demo
    agent-eval demo --suite-out smoke.json

The second form writes the bundled suite to a file you can edit into
your own. The example agents are rule based, not models. Their token
counts, costs, and latencies are reported values baked into the
example code so the accounting and gates can be tried offline. They
are not measurements of any provider.
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from .agents import AGENTS
from .models import Suite
from .regression import GateConfig, compare_reports
from .runner import run_suite
from .suites import suite_from_dict


def bundled_suite_text() -> str:
    """The bundled smoke suite as JSON text, exactly as shipped."""
    return (resources.files("agent_eval") / "data" / "smoke.json").read_text(
        encoding="utf-8")


def load_bundled_suite() -> Suite:
    """The bundled smoke suite, parsed and validated like any suite."""
    return suite_from_dict(
        json.loads(bundled_suite_text()), source="bundled smoke suite")


def run_demo(suite_out: str | Path | None = None) -> str:
    """Grade the example agents on the bundled suite and gate cost.

    Returns the text the ``demo`` command prints. When ``suite_out``
    is given, the bundled suite JSON is written there first so it can
    be edited into a suite of your own.
    """
    lines = []
    if suite_out is not None:
        Path(suite_out).write_text(bundled_suite_text(), encoding="utf-8")
        lines.append(f"wrote bundled suite to {suite_out}")
        lines.append("")
    suite = load_bundled_suite()
    reports = {}
    for name in ("good", "bad", "expensive"):
        report = run_suite(AGENTS[name], suite, agent_name=name)
        reports[name] = report
        lines.append(report.headline())
    lines.append("")
    lines.append("Same answers as good, one hundred times the cost. "
                 "A pass rate alone calls those runs equal:")
    gate = compare_reports(
        reports["good"], reports["expensive"],
        GateConfig(max_cost_increase_frac=0.10,
                   max_latency_p95_increase_frac=0.50))
    lines.append("good vs expensive, cost and latency gated:")
    lines.append(gate.summary())
    lines.append("")
    lines.append("Next steps:")
    lines.append("  agent-eval demo --suite-out smoke.json   "
                 "# write the suite out and edit it")
    lines.append("  agent-eval run --suite smoke.json --agent bad")
    lines.append("  agent-eval benchmark                     "
                 "# seeded faults the graders must catch")
    return "\n".join(lines) + "\n"
