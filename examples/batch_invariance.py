"""Batch invariance audit on constructed probe numbers.

A candidate evaluated alone at batch size 1, then paired against
batch 8 and batch 32 over the same 240 tasks under greedy decoding.
Batch 8 reproduces the reference exactly. Batch 32 keeps the same
headline pass rate, but 12 outcomes flip in each direction and 48
outputs are rewritten, so a claim that scores hold up to batch 32
reads overstated even though the pass rate never moved.

The numbers are constructed to show the arithmetic. Nothing here ran
a model.

    PYTHONPATH=src python3 examples/batch_invariance.py
"""

from agent_eval import (
    BatchProbe,
    audit_batch_claim,
    batch_invariance_markdown,
    pairs_needed_for_tolerance,
)

TASKS = 240
PASSING = 192


def probes():
    out = []
    for size in (1, 8, 32):
        for i in range(TASKS):
            passed = i < PASSING
            digest = f"h{i}"
            if size == 32:
                if i < 12:
                    passed = False
                elif PASSING <= i < PASSING + 12:
                    passed = True
                if i < 48:
                    digest = f"changed{i}"
            out.append(BatchProbe(f"t{i}", size, passed,
                                  output_hash=digest))
    return out


def main() -> None:
    audit = audit_batch_claim("candidate", probes(), 32)
    print(batch_invariance_markdown(audit))
    print(f"planning: ruling out a flip rate above 0.02 takes "
          f"{pairs_needed_for_tolerance()} pairs even with zero "
          f"flips, so a 50 task suite cannot certify invariance at "
          f"that tolerance however clean it looks")


if __name__ == "__main__":
    main()
