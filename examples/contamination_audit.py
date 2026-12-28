"""Contamination audit on constructed paired numbers.

Three models over the same 200 items, each item run as written and
once perturbed (paraphrase or entity swap). The first loses a
quarter of its passes under perturbation, almost all in one
direction. The second churns heavily in both directions and nets
to zero, which is instability, not proof of cleanliness. The third
is steady. Headline accuracy ranks the first model best; the audit
does not.

The numbers are constructed to show the arithmetic. Nothing here
ran a model.

    PYTHONPATH=src python3 examples/contamination_audit.py
"""

from agent_eval import PerturbedProbe, audit_contamination, contamination_markdown

TYPES = ("paraphrase", "entity_swap")


def build(both_pass, original_only, perturbed_only, both_fail):
    rows = []
    i = 0
    for count, original, perturbed in (
            (both_pass, True, True), (original_only, True, False),
            (perturbed_only, False, True), (both_fail, False, False)):
        for _ in range(count):
            rows.append(PerturbedProbe(f"i{i}", original, perturbed,
                                       TYPES[i % len(TYPES)]))
            i += 1
    return rows


for name, rows in (("verbatim-strong", build(120, 60, 5, 15)),
                   ("unstable", build(80, 50, 50, 20)),
                   ("steady", build(150, 10, 10, 30))):
    print(contamination_markdown(audit_contamination(name, rows)))
