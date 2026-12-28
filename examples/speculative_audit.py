"""Speculative decoding audit on constructed paired numbers.

Three speculative setups against the same target model, each item
run target-only and with a draft model under greedy decoding. The
first matches target-only output on every item and runs faster.
The second is faster still and its pass rate is identical, but
eight percent of its greedy outputs differ from target-only, so
the lossless claim is broken where the score cannot see it. The
third has a strong headline speedup built on chat traffic while
its code slice accepts few draft tokens and runs slower than
target-only, which is a routing decision, not a win.

The numbers are constructed to show the arithmetic. Nothing here
ran a model or drafted a token.

    PYTHONPATH=src python3 examples/speculative_audit.py
"""

from agent_eval import (
    SpeculativeProbe,
    audit_speculative,
    best_draft_length,
    speculative_markdown,
)


def build(spec, spec_ms=55.0, proposed=40, accepted=30, steps=10,
          output=36, diverged=0):
    rows = []
    i = 0
    for slice_name, both_pass, target_only, spec_only, both_fail in spec:
        for count, target, speculative in (
                (both_pass, True, True), (target_only, True, False),
                (spec_only, False, True), (both_fail, False, False)):
            for _ in range(count):
                rows.append(SpeculativeProbe(
                    f"i{i}", slice_name, target, speculative,
                    100.0, spec_ms, proposed, accepted, steps, output,
                    i >= diverged))
                i += 1
    return rows


steady = [("chat", 270, 6, 6, 18), ("code", 270, 6, 6, 18)]

chat = build([("chat", 400, 0, 0, 0)], spec_ms=50.0)
code = [
    SpeculativeProbe(f"c{i}", "code", True, True, 100.0, 120.0,
                     40, 8, 10, 16, True)
    for i in range(200)]

for name, probes in (
        ("draft-4-steady", build(steady)),
        ("draft-4-diverged", build(steady, spec_ms=45.0, diverged=48)),
        ("draft-4-mixed", chat + code)):
    print(speculative_markdown(audit_speculative(
        "target-only", name, probes)))

length, speedup = best_draft_length(0.75, 0.05)
print(f"at per-token acceptance 0.75 and a draft step costing "
      f"0.05 of a target step, the modelled best draft length is "
      f"{length} for a {speedup:.2f}x speedup; at a cost ratio of "
      f"1.0 the answer is {best_draft_length(0.75, 1.0)[0]}, do "
      f"not speculate")
