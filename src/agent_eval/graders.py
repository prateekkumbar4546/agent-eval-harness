"""Graders: turn an agent result into a pass or fail with a score.

Every grader is a function of ``(spec, task, result)`` returning a
``GradeResult``. Specs are plain dicts from the suite file, for example
``{"type": "numeric", "tolerance": 0.01}``. Scores are in [0, 1] and
partial credit is only given where it means something (contains,
tool-call sequence, trajectory, contract). Exact and regex are binary.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .contracts import Contract, parse_output
from .models import AgentResult, GradeResult, Task

GraderFn = Callable[[dict[str, Any], Task, AgentResult], GradeResult]


def _normalise(text: str, spec: dict[str, Any]) -> str:
    if spec.get("strip", True):
        text = text.strip()
    if spec.get("collapse_whitespace"):
        text = re.sub(r"\s+", " ", text)
    if spec.get("case_insensitive"):
        text = text.lower()
    if spec.get("strip_punctuation"):
        text = text.strip(" .!?,;:")
    return text


def _expected_text(spec: dict[str, Any], task: Task) -> str:
    value = spec.get("expected", task.expected)
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True)


def grade_exact(spec: dict[str, Any], task: Task, result: AgentResult) -> GradeResult:
    expected = _expected_text(spec, task)
    actual = result.output_text()
    passed = _normalise(actual, spec) == _normalise(expected, spec)
    return GradeResult(
        passed, 1.0 if passed else 0.0, "exact",
        "exact match" if passed else f"expected {expected!r}, got {actual!r}",
        {"expected": expected, "actual": actual},
    )


def grade_contains(spec: dict[str, Any], task: Task, result: AgentResult) -> GradeResult:
    needles = spec.get("contains", spec.get("expected", task.expected))
    if isinstance(needles, str):
        needles = [needles]
    needles = [str(n) for n in (needles or [])]
    if not needles:
        return GradeResult(False, 0.0, "contains", "grader spec lists nothing to contain")
    haystack = result.output_text()
    if not spec.get("case_sensitive"):
        haystack_cmp = haystack.lower()
        found = [n for n in needles if n.lower() in haystack_cmp]
    else:
        found = [n for n in needles if n in haystack]
    missing = [n for n in needles if n not in found]
    mode = spec.get("mode", "all")
    if mode == "any":
        passed = bool(found)
        score = 1.0 if passed else 0.0
    else:
        passed = not missing
        score = len(found) / len(needles)
    return GradeResult(
        passed, score, "contains",
        "all required text present" if passed else f"missing {missing!r}",
        {"found": found, "missing": missing},
    )


def grade_regex(spec: dict[str, Any], task: Task, result: AgentResult) -> GradeResult:
    pattern = str(spec.get("pattern", spec.get("expected", task.expected) or ""))
    if not pattern:
        return GradeResult(False, 0.0, "regex", "grader spec has no pattern")
    flags = 0
    if spec.get("case_insensitive"):
        flags |= re.IGNORECASE
    if spec.get("multiline"):
        flags |= re.MULTILINE
    if spec.get("dotall"):
        flags |= re.DOTALL
    try:
        compiled = re.compile(pattern, flags)
    except re.error as exc:
        return GradeResult(False, 0.0, "regex", f"invalid pattern: {exc}")
    text = result.output_text()
    match = compiled.fullmatch(text.strip()) if spec.get("fullmatch") else compiled.search(text)
    passed = match is not None
    return GradeResult(
        passed, 1.0 if passed else 0.0, "regex",
        "pattern matched" if passed else f"pattern {pattern!r} did not match",
        {"pattern": pattern, "match": match.group(0) if match else None},
    )


_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")


def extract_number(text: str) -> float | None:
    """First number in text, commas and currency signs ignored."""
    match = _NUMBER_RE.search(text.replace("$", " "))
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def grade_numeric(spec: dict[str, Any], task: Task, result: AgentResult) -> GradeResult:
    expected_raw = spec.get("expected", task.expected)
    try:
        expected = float(expected_raw)
    except (TypeError, ValueError):
        return GradeResult(False, 0.0, "numeric", f"expected value {expected_raw!r} is not numeric")
    if isinstance(result.output, (int, float)) and not isinstance(result.output, bool):
        actual: float | None = float(result.output)
    else:
        actual = extract_number(result.output_text())
    if actual is None:
        return GradeResult(False, 0.0, "numeric", "no number found in output",
                           {"expected": expected, "actual": None})
    abs_tol = float(spec.get("tolerance", spec.get("abs_tolerance", 0.0)))
    rel_tol = float(spec.get("rel_tolerance", 0.0))
    allowed = max(abs_tol, rel_tol * abs(expected))
    error = abs(actual - expected)
    passed = error <= allowed
    # Partial credit decays with relative error, capped below a pass.
    if passed:
        score = 1.0
    elif expected != 0:
        score = max(0.0, 0.5 * (1.0 - min(1.0, error / abs(expected))))
    else:
        score = 0.0
    return GradeResult(
        passed, score, "numeric",
        f"within tolerance ({error:g} <= {allowed:g})" if passed
        else f"error {error:g} exceeds tolerance {allowed:g}",
        {"expected": expected, "actual": actual, "error": error, "allowed": allowed},
    )


def _args_match(expected_args: dict[str, Any], actual_args: dict[str, Any]) -> bool:
    """Expected args are a subset pattern: every expected key must match."""
    for key, value in expected_args.items():
        if key not in actual_args:
            return False
        if isinstance(value, dict) and isinstance(actual_args[key], dict):
            if not _args_match(value, actual_args[key]):
                return False
        elif actual_args[key] != value:
            return False
    return True


def _call_matches(expected: Any, actual_name: str, actual_args: dict[str, Any]) -> bool:
    if isinstance(expected, str):
        return expected == actual_name
    if isinstance(expected, dict):
        name = expected.get("name") or expected.get("tool") or ""
        if name != actual_name:
            return False
        return _args_match(dict(expected.get("args") or {}), actual_args)
    return False


def grade_tool_calls(spec: dict[str, Any], task: Task, result: AgentResult) -> GradeResult:
    expected = spec.get("sequence", spec.get("expected", task.expected)) or []
    expected = list(expected)
    actual = result.tool_calls
    mode = spec.get("mode", "exact")
    forbidden = [str(x) for x in spec.get("forbidden") or []]
    used_forbidden = [c.name for c in actual if c.name in forbidden]

    if mode == "exact":
        matched = sum(
            1 for i, exp in enumerate(expected)
            if i < len(actual) and _call_matches(exp, actual[i].name, actual[i].args)
        )
        passed = len(actual) == len(expected) and matched == len(expected)
        score = matched / len(expected) if expected else (1.0 if not actual else 0.0)
        if len(actual) != len(expected):
            score = min(score, 0.5)
    elif mode == "subsequence":
        pos = 0
        matched = 0
        for exp in expected:
            while pos < len(actual) and not _call_matches(exp, actual[pos].name, actual[pos].args):
                pos += 1
            if pos < len(actual):
                matched += 1
                pos += 1
            else:
                break
        passed = matched == len(expected)
        score = matched / len(expected) if expected else 1.0
    elif mode == "set":
        matched = sum(
            1 for exp in expected
            if any(_call_matches(exp, c.name, c.args) for c in actual)
        )
        passed = matched == len(expected)
        score = matched / len(expected) if expected else 1.0
    else:
        return GradeResult(False, 0.0, "tool_calls", f"unknown mode {mode!r}")

    if used_forbidden:
        passed = False
        score = min(score, 0.5)
    max_calls = spec.get("max_calls")
    if max_calls is not None and len(actual) > int(max_calls):
        passed = False
        score = min(score, 0.5)
    reason = "tool sequence ok" if passed else (
        f"expected {[e if isinstance(e, str) else e.get('name') for e in expected]}, "
        f"got {[c.name for c in actual]}"
        + (f"; forbidden used {used_forbidden}" if used_forbidden else "")
    )
    return GradeResult(passed, score if not passed else 1.0, "tool_calls", reason, {
        "expected": expected,
        "actual": [c.to_dict() for c in actual],
        "matched": matched,
        "forbidden_used": used_forbidden,
        "mode": mode,
        "max_calls": max_calls,
    })


def _step_name(step: Any) -> str:
    if isinstance(step, str):
        return step
    if isinstance(step, dict):
        return str(step.get("name") or step.get("step") or step.get("action") or step.get("tool") or "")
    return str(step)


def grade_trajectory(spec: dict[str, Any], task: Task, result: AgentResult) -> GradeResult:
    steps = [_step_name(s) for s in result.trajectory]
    if not steps and result.tool_calls:
        steps = [c.name for c in result.tool_calls]
    checks: list[tuple[str, bool]] = []

    required = [str(x) for x in spec.get("required_steps") or []]
    for step in required:
        checks.append((f"required step {step!r} present", step in steps))

    order = [str(x) for x in spec.get("order") or []]
    if order:
        positions = []
        ok = True
        start = 0
        for step in order:
            found_at = None
            for i in range(start, len(steps)):
                if steps[i] == step:
                    found_at = i
                    break
            if found_at is None:
                ok = False
                break
            positions.append(found_at)
            start = found_at + 1
        checks.append((f"steps in order {order}", ok))

    forbidden = [str(x) for x in spec.get("forbidden_steps") or []]
    for step in forbidden:
        checks.append((f"forbidden step {step!r} absent", step not in steps))

    if spec.get("max_steps") is not None:
        checks.append((f"at most {spec['max_steps']} steps", len(steps) <= int(spec["max_steps"])))
    if spec.get("min_steps") is not None:
        checks.append((f"at least {spec['min_steps']} steps", len(steps) >= int(spec["min_steps"])))
    if spec.get("no_repeats"):
        checks.append(("no repeated steps", len(steps) == len(set(steps))))
    if spec.get("first_step"):
        checks.append((f"first step is {spec['first_step']!r}",
                       bool(steps) and steps[0] == str(spec["first_step"])))
    if spec.get("last_step"):
        checks.append((f"last step is {spec['last_step']!r}",
                       bool(steps) and steps[-1] == str(spec["last_step"])))
    if spec.get("must_end_with_answer", False):
        checks.append(("ends with an answer step",
                       bool(steps) and steps[-1] in ("answer", "final", "respond", "output")))

    if not checks:
        return GradeResult(False, 0.0, "trajectory", "trajectory spec has no checks",
                           {"steps": steps})
    failed = [name for name, ok in checks if not ok]
    passed = not failed
    score = (len(checks) - len(failed)) / len(checks)
    return GradeResult(
        passed, score, "trajectory",
        "trajectory ok" if passed else f"failed: {failed}",
        {"steps": steps, "checks": [{"check": n, "passed": ok} for n, ok in checks]},
    )


def grade_contract(spec: dict[str, Any], task: Task, result: AgentResult) -> GradeResult:
    invariants = list(spec.get("invariants") or [])
    if not invariants:
        return GradeResult(False, 0.0, "contract", "contract spec lists no invariants")
    context = {
        "cost_usd": result.cost_usd,
        "latency_ms": result.latency_ms,
        "tool_calls": [c.name for c in result.tool_calls],
    }
    contract = Contract(name=str(spec.get("name", task.id)), invariants=invariants)
    results = contract.check(result.output, context)
    failed = [r for r in results if not r.passed]
    passed = not failed
    score = (len(results) - len(failed)) / len(results)
    details: dict[str, Any] = {"invariants": [r.to_dict() for r in results]}
    if spec.get("probe_vacuity"):
        # Only meaningful when the output itself passes: perturb it and
        # confirm the contract would catch a corrupted version.
        details["vacuity"] = contract.vacuity_probe(result.output, context) if passed else None
        if passed and details["vacuity"] and details["vacuity"]["vacuous"]:
            return GradeResult(
                False, score, "contract",
                "contract is vacuous: it accepts every perturbed output tried",
                details,
            )
    return GradeResult(
        passed, score, "contract",
        "all invariants hold" if passed
        else "; ".join(f"{r.kind}: {r.reason}" for r in failed),
        details,
    )


def grade_json(spec: dict[str, Any], task: Task, result: AgentResult) -> GradeResult:
    """Structural JSON comparison with an optional subset mode."""
    expected = spec.get("expected", task.expected)
    actual = parse_output(result.output)
    if isinstance(result.output, str) and not isinstance(actual, (dict, list)):
        return GradeResult(False, 0.0, "json", "output is not valid JSON",
                           {"expected": expected, "actual": result.output})
    if spec.get("subset") and isinstance(expected, dict) and isinstance(actual, dict):
        missing = [k for k in expected if k not in actual]
        wrong = [k for k in expected if k in actual and actual[k] != expected[k]]
        passed = not missing and not wrong
        total = len(expected) or 1
        score = (total - len(missing) - len(wrong)) / total
        return GradeResult(passed, score, "json",
                           "json subset matches" if passed else f"missing {missing}, wrong {wrong}",
                           {"expected": expected, "actual": actual})
    passed = actual == expected
    return GradeResult(passed, 1.0 if passed else 0.0, "json",
                       "json matches" if passed else "json differs",
                       {"expected": expected, "actual": actual})


def grade_all(spec: dict[str, Any], task: Task, result: AgentResult) -> GradeResult:
    """Combine sub-graders. All must pass by default; ``mode: any`` flips it."""
    sub_specs = list(spec.get("graders") or [])
    if not sub_specs:
        return GradeResult(False, 0.0, "all", "composite spec lists no graders")
    results = [grade(sub, task, result) for sub in sub_specs]
    if spec.get("mode") == "any":
        passed = any(r.passed for r in results)
        score = max(r.score for r in results)
    else:
        passed = all(r.passed for r in results)
        weights = [float(s.get("weight", 1.0)) for s in sub_specs]
        score = sum(r.score * w for r, w in zip(results, weights)) / sum(weights)
    failed = [r.grader for r in results if not r.passed]
    return GradeResult(
        passed, score, "all",
        "all sub-graders passed" if passed else f"failed sub-graders: {failed}",
        {"sub": [r.to_dict() for r in results]},
    )


GRADERS: dict[str, GraderFn] = {
    "exact": grade_exact,
    "contains": grade_contains,
    "regex": grade_regex,
    "numeric": grade_numeric,
    "tool_calls": grade_tool_calls,
    "trajectory": grade_trajectory,
    "contract": grade_contract,
    "json": grade_json,
    "all": grade_all,
}

# Friendly aliases accepted in suite files.
ALIASES = {
    "tool_call_sequence": "tool_calls",
    "tools": "tool_calls",
    "numeric_tolerance": "numeric",
    "substring": "contains",
    "composite": "all",
}


def canonical_grader(name: str) -> str:
    return ALIASES.get(name, name)


def grade(spec: dict[str, Any], task: Task, result: AgentResult) -> GradeResult:
    name = canonical_grader(str((spec or {}).get("type", "")))
    fn = GRADERS.get(name)
    if fn is None:
        return GradeResult(False, 0.0, name or "unknown", f"unknown grader type {name!r}")
    try:
        return fn(spec, task, result)
    except Exception as exc:  # a grader bug must fail the task, not the run
        return GradeResult(False, 0.0, name, f"grader raised {type(exc).__name__}: {exc}")
