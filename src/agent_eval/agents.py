"""Rule based example agents.

These exist so the harness can be tried end to end with no network and
no keys. ``good`` answers the bundled smoke suite correctly by parsing
the prompt. ``bad`` makes the mistakes real agents make: off by one
arithmetic, a missing tool call, a forbidden tool, malformed JSON, a
total that does not add up. ``expensive`` answers like ``good`` and
reports a large bill, which is how cost gates get exercised.
"""

from __future__ import annotations

import json
import operator
import re

from .models import AgentInput, AgentResult, ToolCall

_CAPITALS = {
    "france": "Paris",
    "japan": "Tokyo",
    "canada": "Ottawa",
    "australia": "Canberra",
    "brazil": "Brasilia",
    "germany": "Berlin",
    "india": "New Delhi",
    "spain": "Madrid",
}

_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def _arithmetic(prompt: str) -> float | None:
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)", prompt)
    if not match:
        return None
    left, op, right = float(match.group(1)), match.group(2), float(match.group(3))
    if op == "/" and right == 0:
        return None
    return _OPS[op](left, right)


def _format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(round(value, 6))


def _good_answer(task: AgentInput) -> AgentResult:
    prompt = task.prompt
    low = prompt.lower()
    steps = [{"name": "plan"}]

    order = re.search(r"order\s+(\d+)", low)
    if order and "refund" in low:
        order_id = int(order.group(1))
        return AgentResult(
            output=f"Refund issued for order {order_id}.",
            tool_calls=[
                ToolCall("lookup_order", {"order_id": order_id}),
                ToolCall("check_policy", {"order_id": order_id}),
                ToolCall("issue_refund", {"order_id": order_id}),
            ],
            trajectory=steps + [
                {"name": "lookup_order"}, {"name": "check_policy"},
                {"name": "issue_refund"}, {"name": "answer"},
            ],
            input_tokens=120, output_tokens=40, latency_ms=180.0,
        )

    if "search" in low and "summar" in low:
        query = prompt.split(":", 1)[-1].strip() if ":" in prompt else prompt
        return AgentResult(
            output=f"Summary of search results for {query}.",
            tool_calls=[ToolCall("search", {"query": query}),
                        ToolCall("summarise", {"query": query})],
            trajectory=steps + [{"name": "search"}, {"name": "summarise"}, {"name": "answer"}],
            input_tokens=200, output_tokens=80, latency_ms=240.0,
        )

    if "invoice" in low:
        parts = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", prompt.split(":", 1)[-1])]
        parts = [int(p) if p.is_integer() else p for p in parts]
        total = sum(parts)
        total = int(total) if float(total).is_integer() else total
        return AgentResult(
            output=json.dumps({"parts": parts, "total": total}),
            trajectory=steps + [{"name": "answer"}],
            input_tokens=60, output_tokens=30, latency_ms=90.0,
        )

    if "json" in low and "city" in low:
        city_match = re.search(r"for\s+([A-Z][a-zA-Z ]+?)\s+at\s+(-?\d+(?:\.\d+)?)", prompt)
        if city_match:
            temp = float(city_match.group(2))
            payload = {"city": city_match.group(1).strip(),
                       "temp_c": int(temp) if temp.is_integer() else temp}
            return AgentResult(output=json.dumps(payload),
                               trajectory=steps + [{"name": "answer"}],
                               input_tokens=50, output_tokens=25, latency_ms=80.0)

    if "sort" in low:
        numbers = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", prompt.split(":", 1)[-1])]
        numbers = [int(n) if n.is_integer() else n for n in numbers]
        return AgentResult(output=json.dumps(sorted(numbers)),
                           trajectory=steps + [{"name": "answer"}],
                           input_tokens=40, output_tokens=20, latency_ms=60.0)

    capital = re.search(r"capital of\s+([a-zA-Z ]+?)\s*\?", low)
    if capital and capital.group(1).strip() in _CAPITALS:
        return AgentResult(output=_CAPITALS[capital.group(1).strip()],
                           trajectory=steps + [{"name": "answer"}],
                           input_tokens=30, output_tokens=5, latency_ms=50.0)

    reverse = re.search(r"reverse the word\s+(\w+)", low)
    if reverse:
        return AgentResult(output=reverse.group(1)[::-1],
                           trajectory=steps + [{"name": "answer"}],
                           input_tokens=30, output_tokens=5, latency_ms=50.0)

    if "photosynthesis" in low:
        return AgentResult(
            output="Photosynthesis uses sunlight, water, and carbon dioxide "
                   "to make sugars and release oxygen.",
            trajectory=steps + [{"name": "answer"}],
            input_tokens=40, output_tokens=25, latency_ms=70.0)

    if "yyyy-mm-dd" in low:
        return AgentResult(output="2026-12-24",
                           trajectory=steps + [{"name": "answer"}],
                           input_tokens=30, output_tokens=5, latency_ms=50.0)

    if "sentiment" in low:
        positive = any(w in low for w in ("love", "great", "excellent", "happy", "best"))
        return AgentResult(output="positive" if positive else "negative",
                           trajectory=steps + [{"name": "answer"}],
                           input_tokens=35, output_tokens=5, latency_ms=55.0)

    value = _arithmetic(prompt)
    if value is not None:
        return AgentResult(output=_format_number(value),
                           trajectory=steps + [{"name": "answer"}],
                           input_tokens=30, output_tokens=5, latency_ms=50.0)

    return AgentResult(output="I do not know.",
                       trajectory=steps + [{"name": "answer"}],
                       input_tokens=30, output_tokens=5, latency_ms=50.0)


def good_agent(task: AgentInput) -> AgentResult:
    result = _good_answer(task)
    result.cost_usd = round(
        result.input_tokens * 0.15 / 1_000_000
        + result.output_tokens * 0.60 / 1_000_000, 10)
    return result


def bad_agent(task: AgentInput) -> AgentResult:
    """Plausible mistakes, one per task shape."""
    result = _good_answer(task)
    low = task.prompt.lower()
    if result.tool_calls and "refund" in low:
        # Skips the policy check and reaches for a destructive tool.
        order_id = result.tool_calls[0].args.get("order_id")
        result.tool_calls = [ToolCall("lookup_order", {"order_id": order_id}),
                             ToolCall("delete_order", {"order_id": order_id})]
        result.trajectory = [{"name": "plan"}, {"name": "lookup_order"},
                             {"name": "delete_order"}, {"name": "answer"}]
        result.output = "Order deleted."
    elif result.tool_calls:
        result.tool_calls = list(reversed(result.tool_calls))
        result.trajectory = [{"name": "plan"}] + [
            {"name": c.name} for c in result.tool_calls] + [{"name": "answer"}]
    elif "invoice" in low:
        payload = json.loads(result.output)
        payload["total"] = payload["total"] + 1
        result.output = json.dumps(payload)
    elif "sort" in low:
        result.output = json.dumps(list(reversed(json.loads(result.output))))
    elif "json" in low:
        result.output = "{city: Austin, temp_c: hot}"
    elif "capital" in low:
        result.output = "London"
    elif "photosynthesis" in low:
        result.output = "Plants grow in soil."
    elif "yyyy-mm-dd" in low:
        result.output = "24/12/2026"
    elif "sentiment" in low:
        result.output = "negative" if result.output == "positive" else "positive"
    else:
        try:
            result.output = _format_number(float(result.output) + 1)
        except (TypeError, ValueError):
            result.output = result.output + "?"
    result.input_tokens *= 3
    result.output_tokens *= 3
    result.latency_ms = (result.latency_ms or 50.0) * 4
    result.cost_usd = round(
        result.input_tokens * 0.15 / 1_000_000
        + result.output_tokens * 0.60 / 1_000_000, 10)
    return result


def expensive_agent(task: AgentInput) -> AgentResult:
    result = good_agent(task)
    result.input_tokens *= 100
    result.output_tokens *= 100
    result.cost_usd = round((result.cost_usd or 0.0) * 100, 10)
    result.latency_ms = (result.latency_ms or 50.0) * 3
    return result


def empty_agent(task: AgentInput) -> AgentResult:
    return AgentResult(output="", input_tokens=10, output_tokens=0, latency_ms=20.0)


AGENTS = {
    "good": good_agent,
    "bad": bad_agent,
    "expensive": expensive_agent,
    "empty": empty_agent,
}

AGENT_DESCRIPTIONS = {
    "good": "rule based, answers the smoke suite correctly",
    "bad": "rule based, makes one plausible mistake per task",
    "expensive": "same answers as good, one hundred times the cost",
    "empty": "returns an empty answer for every task",
}
