#!/usr/bin/env python3
"""Prefix cache audit, end to end.

A candidate run looks 56 percent faster than the baseline. Inside
both the cold and warm strata it is slower: most of its requests
landed on a warm prefix cache and most baseline requests did not,
so the mix shifted, not the speed. A second comparison with
matched cache state shows a genuine win the audit lets through.
All numbers are constructed for readable arithmetic; nothing here
ran a model or measured a server.

Usage: PYTHONPATH=src python3 examples/cache_audit.py
"""

from agent_eval import (
    RequestCacheRecord,
    cache_audit_markdown,
    compare_cache_runs,
)


def records(prefix, count, cached, latency):
    return [
        RequestCacheRecord(
            request_id=f"{prefix}{i}", prompt_tokens=4000,
            cached_tokens=cached, latency_ms=latency,
            ttft_ms=latency * 0.7, output_tokens=200)
        for i in range(count)
    ]


def main() -> int:
    baseline = [*records("bc", 8, 0, 800.0),
                *records("bw", 4, 3600, 300.0)]
    candidate = [*records("cc", 4, 0, 900.0),
                 *records("cw", 8, 3600, 350.0)]
    audit = compare_cache_runs(
        "baseline", baseline, "candidate", candidate,
        uncached_input_per_million=3.0,
        cached_input_per_million=0.3)
    print(cache_audit_markdown(audit))
    print(
        "candidate billed input cost "
        f"${audit.candidate.billed_input_cost_usd:.4f} against "
        f"${audit.candidate.cold_equivalent_input_cost_usd:.4f} "
        "cold-equivalent, a saving from cache state alone")

    matched = compare_cache_runs(
        "baseline", records("mb", 10, 2000, 800.0),
        "candidate", records("mc", 10, 2080, 600.0))
    print()
    print(cache_audit_markdown(matched))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
