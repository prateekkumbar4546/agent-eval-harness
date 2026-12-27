"""Effective context audit on constructed probe numbers.

A candidate advertised at 128k tokens. The probe grid places the
evidence at five depths at each length, 25 probes per cell. The
edges hold at every length; the middle collapses at 128k. A second
candidate holds everywhere it was tested, but was only tested to
64k, so its 128k claim reads unknown rather than supported.

The numbers are constructed to show the arithmetic. Nothing here
ran a model.

    PYTHONPATH=src python3 examples/context_audit.py
"""

from agent_eval import (
    ContextProbe,
    audit_context_claim,
    context_audit_markdown,
    probes_needed_for_floor,
)

STRONG = [25, 24, 24, 25, 25]
# passes per depth bucket, 25 probes each, start to end


def grid(length_passes, per=25):
    probes = []
    for tokens, passes in length_passes:
        for bucket in range(5):
            for i in range(per):
                probes.append(ContextProbe(
                    f"{tokens}-{bucket}-{i}", tokens,
                    (bucket + 0.5) / 5, i < passes[bucket]))
    return probes


def main() -> None:
    candidate = grid([
        (8000, [25, 25, 24, 25, 25]),
        (32000, STRONG),
        (64000, STRONG),
        (128000, [24, 20, 11, 19, 24]),
    ])
    audit = audit_context_claim("candidate", candidate, 128000)
    print(context_audit_markdown(audit))

    shorter = grid([(8000, STRONG), (64000, STRONG)])
    audit = audit_context_claim("untested at claim", shorter, 128000)
    print(f"untested at claim: verdict {audit.verdict}")
    for reason in audit.reasons:
        print(f"- {reason}")
    print()
    print(f"planning: a perfect cell needs "
          f"{probes_needed_for_floor()} probes before its lower bound "
          f"clears the 0.80 floor, so five buckets at one length "
          f"need at least {5 * probes_needed_for_floor()} probes "
          f"before holds is reachable")


if __name__ == "__main__":
    main()
