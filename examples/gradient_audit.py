"""Gradient norm audit on constructed training logs.

Three runs with the same baseline norm and loss. The first is
steady. The second takes one 8x spike at step 500 and its loss
settles 30 percent higher afterwards, so the final checkpoint is
built on the damage however smooth the curve looks at a glance.
The third never spikes, but clipping rescales half its steps, so
the clip bound rather than the declared schedule is setting the
step size.

The numbers are constructed to show the arithmetic. Nothing here
trained a model.

    PYTHONPATH=src python3 examples/gradient_audit.py
"""

from agent_eval import (
    GradientStep,
    audit_gradient_norms,
    gradient_markdown,
    steps_needed_for_spike_rate,
)


def build(spike_step=None, spike_norm=8.0, loss_after=None,
          clipped_share=0.0, n=1000):
    rows = []
    for i in range(n):
        rows.append(GradientStep(
            i,
            spike_norm if i == spike_step else 1.0,
            loss_after if (loss_after is not None
                           and spike_step is not None
                           and i > spike_step) else 2.0,
            i < int(n * clipped_share)))
    return rows


for name, rows in (
        ("steady", build()),
        ("spike-damaged", build(spike_step=500, loss_after=2.6)),
        ("clip-bound", build(clipped_share=0.5))):
    print(gradient_markdown(audit_gradient_norms(name, rows)))

print(f"a spike-free log needs "
      f"{steps_needed_for_spike_rate()} judged steps to rule out "
      f"a spike rate above 0.01 at 95 percent confidence, plus "
      f"the baseline steps before judging starts")
