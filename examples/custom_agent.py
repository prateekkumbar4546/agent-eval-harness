"""Wrapping your own agent: any callable works.

The callable receives an AgentInput (prompt, input, tags, metadata).
It never sees the expected answer or the grader. Return a string for
plain answers, or an AgentResult when you have tool calls, a
trajectory, token counts, cost, or latency to report.

    PYTHONPATH=src python3 examples/custom_agent.py
"""

from pathlib import Path

from agent_eval import AgentResult, ToolCall, load_suite, run_suite


def my_agent(task):
    # Replace this body with a call to your own system. Report the
    # token counts and latency it gives you back, and the harness
    # will price and summarise them.
    if "refund" in task.prompt.lower():
        return AgentResult(
            output="Refund issued for order 42.",
            tool_calls=[
                ToolCall("lookup_order", {"order_id": 42}),
                ToolCall("check_policy", {"order_id": 42}),
                ToolCall("issue_refund", {"order_id": 42}),
            ],
            trajectory=[{"name": "plan"}, {"name": "lookup_order"},
                        {"name": "check_policy"}, {"name": "issue_refund"},
                        {"name": "answer"}],
            input_tokens=120, output_tokens=40, latency_ms=180.0,
        )
    return "I do not know."


def main() -> None:
    suite = load_suite(Path(__file__).parent / "suites" / "smoke.json")
    report = run_suite(my_agent, suite, agent_name="custom-example")
    print(report.headline())
    for outcome in report.outcomes:
        if not outcome.passed:
            print(f"  FAIL {outcome.task_id}: {outcome.reason}")


if __name__ == "__main__":
    main()
