"""agent_eval: a small, honest eval harness for agents.

Run a JSON task suite against any callable agent, grade answers, tool
calls, trajectories, and output contracts, account for cost and
latency, and gate regressions against a baseline run. Standard library
only.
"""

from .accounting import PriceTable, percentile, summarise
from .agents import AGENTS, bad_agent, empty_agent, expensive_agent, good_agent
from .contracts import Contract, check_invariant
from .graders import GRADERS, extract_number, grade
from .leaderboard import leaderboard_markdown, report_markdown
from .models import AgentInput, AgentResult, GradeResult, Suite, Task, ToolCall
from .regression import GateConfig, GateResult, compare_reports
from .runner import RunReport, TaskOutcome, read_traces, run_suite
from .seeded_faults import run_seeded_faults
from .stats import (
    RepeatedSummary,
    StatisticalComparison,
    TaskStability,
    compare_statistically,
    mcnemar_exact_p,
    summarise_repeated,
    wilson_interval,
)
from .suites import SuiteError, load_suite, save_suite, suite_from_dict, validate_suite

__version__ = "0.2.0"

__all__ = [
    "AGENTS", "GRADERS", "AgentInput", "AgentResult", "Contract",
    "GateConfig", "GateResult", "GradeResult", "PriceTable",
    "RepeatedSummary", "RunReport", "StatisticalComparison", "TaskStability",
    "Suite", "SuiteError", "Task", "TaskOutcome", "ToolCall",
    "bad_agent", "check_invariant", "compare_reports",
    "compare_statistically", "empty_agent",
    "expensive_agent", "extract_number", "good_agent", "grade",
    "leaderboard_markdown", "load_suite", "mcnemar_exact_p", "percentile",
    "read_traces",
    "report_markdown", "run_seeded_faults", "run_suite", "save_suite",
    "suite_from_dict", "summarise", "summarise_repeated", "validate_suite",
    "wilson_interval", "__version__",
]
