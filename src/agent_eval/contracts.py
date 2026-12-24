"""Contract invariants for agent outputs.

This module is self-contained. It borrows one idea from contract testing
for data code: state what an output must satisfy, check it exactly, and
report a concrete counterexample when it does not. A contract that
accepts every perturbed wrong output is vacuous, and the probe below
says so instead of passing quietly.

Declarative invariants are plain dicts, so they can live in a JSON suite:

    {"kind": "field_range", "field": "score", "min": 0, "max": 1}
    {"kind": "keys_required", "keys": ["id", "total"]}
    {"kind": "sorted_ascending", "field": "prices"}

Programmatic invariants are callables taking the parsed output and
returning True, False, or a string explaining the failure.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class InvariantResult:
    kind: str
    passed: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "passed": self.passed, "reason": self.reason}


def parse_output(output: Any) -> Any:
    """Parse JSON-looking text, otherwise return the value unchanged."""
    if isinstance(output, str):
        text = output.strip()
        if text[:1] in "{[":
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return output
    return output


def _get_field(value: Any, path: str) -> tuple[bool, Any]:
    current = value
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return False, None
    return True, current


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "number": _is_number,
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def check_invariant(spec: dict[str, Any], output: Any, context: dict[str, Any] | None = None) -> InvariantResult:
    """Check one declarative invariant against an output.

    ``context`` carries run-level facts an invariant may bound, such as
    ``cost_usd``, ``latency_ms``, and ``tool_calls`` (a list of names).
    """
    context = context or {}
    kind = str(spec.get("kind", ""))
    value = parse_output(output)

    def fail(reason: str) -> InvariantResult:
        return InvariantResult(kind, False, reason)

    def ok() -> InvariantResult:
        return InvariantResult(kind, True, "ok")

    if kind == "is_json":
        if isinstance(output, (dict, list)):
            return ok()
        if isinstance(output, str):
            try:
                json.loads(output.strip())
                return ok()
            except (json.JSONDecodeError, ValueError):
                return fail("output is not valid JSON")
        return fail("output is not JSON")
    if kind == "type_is":
        check = _TYPE_CHECKS.get(str(spec.get("type", "")))
        if check is None:
            return fail(f"unknown type {spec.get('type')!r}")
        return ok() if check(value) else fail(f"expected type {spec.get('type')}, got {type(value).__name__}")
    if kind in ("keys_required", "keys_exact"):
        if not isinstance(value, dict):
            return fail("output is not an object")
        keys = list(spec.get("keys") or [])
        missing = [k for k in keys if k not in value]
        if missing:
            return fail(f"missing keys: {missing}")
        if kind == "keys_exact":
            extra = [k for k in value if k not in keys]
            if extra:
                return fail(f"unexpected keys: {extra}")
        return ok()
    if kind == "field_range":
        found, field_value = _get_field(value, str(spec.get("field", "")))
        if not found:
            return fail(f"field {spec.get('field')!r} is missing")
        if not _is_number(field_value):
            return fail(f"field {spec.get('field')!r} is not a number")
        low, high = spec.get("min"), spec.get("max")
        if low is not None and field_value < low:
            return fail(f"{spec['field']}={field_value} is below min {low}")
        if high is not None and field_value > high:
            return fail(f"{spec['field']}={field_value} is above max {high}")
        return ok()
    if kind == "field_type":
        found, field_value = _get_field(value, str(spec.get("field", "")))
        if not found:
            return fail(f"field {spec.get('field')!r} is missing")
        check = _TYPE_CHECKS.get(str(spec.get("type", "")))
        if check is None:
            return fail(f"unknown type {spec.get('type')!r}")
        return ok() if check(field_value) else fail(
            f"field {spec['field']} should be {spec.get('type')}, got {type(field_value).__name__}")
    if kind == "field_in":
        found, field_value = _get_field(value, str(spec.get("field", "")))
        if not found:
            return fail(f"field {spec.get('field')!r} is missing")
        allowed = list(spec.get("values") or [])
        return ok() if field_value in allowed else fail(
            f"{spec['field']}={field_value!r} not in {allowed!r}")
    if kind == "field_matches":
        found, field_value = _get_field(value, str(spec.get("field", "")))
        if not found:
            return fail(f"field {spec.get('field')!r} is missing")
        pattern = str(spec.get("pattern", ""))
        try:
            matched = re.search(pattern, str(field_value)) is not None
        except re.error as exc:
            return fail(f"invalid pattern: {exc}")
        return ok() if matched else fail(f"{spec['field']}={field_value!r} does not match {pattern!r}")
    if kind == "non_empty":
        if value in ("", None, [], {}):
            return fail("output is empty")
        return ok()
    if kind == "max_length":
        limit = spec.get("value")
        length = len(value) if hasattr(value, "__len__") else len(str(value))
        return ok() if limit is None or length <= limit else fail(f"length {length} exceeds {limit}")
    if kind == "min_length":
        limit = spec.get("value", 0)
        length = len(value) if hasattr(value, "__len__") else len(str(value))
        return ok() if length >= limit else fail(f"length {length} below {limit}")
    if kind == "forbidden_substring":
        text = output if isinstance(output, str) else json.dumps(output, default=str)
        needle = str(spec.get("value", ""))
        if needle and needle.lower() in text.lower():
            return fail(f"output contains forbidden text {needle!r}")
        return ok()
    if kind == "required_substring":
        text = output if isinstance(output, str) else json.dumps(output, default=str)
        needle = str(spec.get("value", ""))
        return ok() if needle.lower() in text.lower() else fail(f"output lacks required text {needle!r}")
    if kind == "sorted_ascending":
        found, field_value = _get_field(value, str(spec.get("field", ""))) if spec.get("field") else (True, value)
        if not found or not isinstance(field_value, list):
            return fail("sorted_ascending needs a list")
        try:
            return ok() if field_value == sorted(field_value) else fail("list is not sorted ascending")
        except TypeError:
            return fail("list items are not comparable")
    if kind == "unique_items":
        found, field_value = _get_field(value, str(spec.get("field", ""))) if spec.get("field") else (True, value)
        if not found or not isinstance(field_value, list):
            return fail("unique_items needs a list")
        seen: list[Any] = []
        for item in field_value:
            if item in seen:
                return fail(f"duplicate item {item!r}")
            seen.append(item)
        return ok()
    if kind == "sum_equals":
        # Conservation check: parts must add up to the stated total.
        found_parts, parts = _get_field(value, str(spec.get("field", "")))
        found_total, total = _get_field(value, str(spec.get("total_field", "")))
        if not found_parts or not found_total:
            return fail("sum_equals needs both the parts field and the total field")
        if not isinstance(parts, list) or not all(_is_number(p) for p in parts) or not _is_number(total):
            return fail("sum_equals needs numeric parts and a numeric total")
        tolerance = float(spec.get("tolerance", 1e-9))
        actual = sum(parts)
        return ok() if abs(actual - total) <= tolerance else fail(
            f"parts sum to {actual}, total says {total}")
    if kind == "cost_budget":
        cost = context.get("cost_usd")
        if cost is None:
            return fail("cost is unknown, budget cannot be checked")
        limit = float(spec.get("max_usd", 0.0))
        return ok() if cost <= limit else fail(f"cost {cost:.6f} exceeds budget {limit:.6f}")
    if kind == "latency_budget":
        latency = context.get("latency_ms")
        if latency is None:
            return fail("latency is unknown, budget cannot be checked")
        limit = float(spec.get("max_ms", 0.0))
        return ok() if latency <= limit else fail(f"latency {latency:.1f}ms exceeds budget {limit:.1f}ms")
    if kind == "tool_budget":
        calls = context.get("tool_calls") or []
        limit = int(spec.get("max_calls", 0))
        return ok() if len(calls) <= limit else fail(f"{len(calls)} tool calls exceeds budget {limit}")
    if kind == "no_forbidden_tools":
        calls = context.get("tool_calls") or []
        forbidden = [str(x) for x in spec.get("tools") or []]
        used = [c for c in calls if c in forbidden]
        return ok() if not used else fail(f"forbidden tools used: {used}")
    return fail(f"unknown invariant kind {kind!r}")


INVARIANT_KINDS = (
    "is_json", "type_is", "keys_required", "keys_exact", "field_range",
    "field_type", "field_in", "field_matches", "non_empty", "max_length",
    "min_length", "forbidden_substring", "required_substring",
    "sorted_ascending", "unique_items", "sum_equals", "cost_budget",
    "latency_budget", "tool_budget", "no_forbidden_tools",
)


@dataclass
class Contract:
    """A named set of invariants, declarative or programmatic."""

    name: str
    invariants: list[dict[str, Any]] = field(default_factory=list)
    checks: list[Callable[[Any], Any]] = field(default_factory=list)

    def check(self, output: Any, context: dict[str, Any] | None = None) -> list[InvariantResult]:
        results = [check_invariant(spec, output, context) for spec in self.invariants]
        parsed = parse_output(output)
        for fn in self.checks:
            name = getattr(fn, "__name__", "check")
            try:
                outcome = fn(parsed)
            except Exception as exc:  # a raising check is a failed check
                results.append(InvariantResult(name, False, f"check raised {type(exc).__name__}: {exc}"))
                continue
            if outcome is True:
                results.append(InvariantResult(name, True, "ok"))
            elif isinstance(outcome, str):
                results.append(InvariantResult(name, False, outcome))
            else:
                results.append(InvariantResult(name, bool(outcome), "ok" if outcome else "check returned false"))
        return results

    def holds(self, output: Any, context: dict[str, Any] | None = None) -> bool:
        return all(r.passed for r in self.check(output, context))

    def vacuity_probe(self, good_output: Any, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Perturb a passing output and see whether the contract notices.

        Returns ``{"vacuous": bool, "perturbations": n, "caught": n}``.
        A contract that catches none of the perturbations proves nothing,
        however green its checks look.
        """
        perturbations = _perturbations(parse_output(good_output))
        caught = 0
        for candidate in perturbations:
            if not self.holds(candidate, context):
                caught += 1
        return {
            "vacuous": bool(perturbations) and caught == 0,
            "perturbations": len(perturbations),
            "caught": caught,
        }


def _perturbations(value: Any) -> list[Any]:
    out: list[Any] = []
    if isinstance(value, dict):
        for key in list(value)[:6]:
            broken = copy.deepcopy(value)
            del broken[key]
            out.append(broken)
            broken = copy.deepcopy(value)
            broken[key] = None
            out.append(broken)
            if _is_number(value[key]):
                broken = copy.deepcopy(value)
                broken[key] = value[key] + 10**6
                out.append(broken)
        out.append({})
    elif isinstance(value, list):
        out.extend([[], list(reversed(value)), value + [None]])
    elif isinstance(value, str):
        out.extend(["", value + " CORRUPTED", value[::-1]])
    elif _is_number(value):
        out.extend([value + 10**6, -value - 1, 0])
    elif isinstance(value, bool):
        out.append(not value)
    return out
