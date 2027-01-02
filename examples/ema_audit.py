"""EMA shadow audit on constructed update records.

A constructed manifest of 6 tensors over 40 optimiser steps at
decay 0.99 with a warmup schedule from a copy init: whether the
recorded shadow recomputes from the online values, what horizon
and initialisation weight the recipe really carries, and whether
an eval swap restored the training weights. The records are
constructed; nothing here ran a trainer.

    PYTHONPATH=src python3 examples/ema_audit.py
"""

import math
from dataclasses import replace

from agent_eval import (
    EmaSwap,
    EmaTensor,
    EmaUpdate,
    audit_ema,
    effective_decay,
)

DECAY = 0.99
SCHEDULE = "warmup"
STEPS = 40
NAMES = [f"layer{index}.weight" for index in range(6)]


def build(decay=DECAY, schedule=SCHEDULE, steps=STEPS):
    tensors = []
    updates = []
    for index, name in enumerate(NAMES):
        initial = tuple(0.1 * (index + 1) + 0.01 * j
                        for j in range(8))
        tensors.append(EmaTensor(name, 4096,
                                 initial_values=initial))
        shadow = list(initial)
        for step in range(1, steps + 1):
            online = tuple(
                value + 0.02 * math.sin(step / 5.0 + j)
                + 0.001 * step
                for j, value in enumerate(initial))
            applied = effective_decay(decay, schedule, step)
            shadow = [applied * old + (1.0 - applied) * new
                      for old, new in zip(shadow, online)]
            updates.append(EmaUpdate(
                step, name, online, tuple(shadow),
                recorded_decay=applied))
    return tensors, updates


def audit(tensors, updates, **overrides):
    kwargs = dict(decay=DECAY, schedule=SCHEDULE, init_kind="copy",
                  claimed_update_count=STEPS,
                  claimed_horizon=100.0)
    kwargs.update(overrides)
    return audit_ema("run", tensors, updates, **kwargs)


def show(label, summary):
    def shown(value):
        return "n/a" if value is None else f"{value:.6g}"
    print(f"{label}: {summary.verdict} "
          f"horizon {shown(summary.horizon)} "
          f"initial_weight {shown(summary.initial_weight)} "
          f"mismatched {summary.mismatched_updates} "
          f"max_error {shown(summary.max_shadow_error)} "
          f"final_gap_mean {shown(summary.final_gap_mean)} "
          f"swap_faults {summary.swap_faults}")


def main():
    tensors, updates = build()
    show("clean", audit(tensors, updates))

    # Shadow actually run at a constant 0.9 decay while the recipe
    # declares 0.99 warmup: every recorded shadow is wrong.
    _, wrong_decay = build(decay=0.9, schedule="constant")
    show("wrong decay run", audit(tensors, wrong_decay))

    # One update skipped for one tensor.
    skipped = [u for u in updates
               if not (u.tensor == NAMES[0] and u.step == 20)]
    show("skipped update", audit(tensors, skipped))

    # Updates also fired on micro steps: cadence every 2 declared,
    # records every step.
    show("micro step updates", audit(tensors, updates,
                                     update_every=2))

    # Debias for a zero init applied to a copy init shadow.
    debiased = []
    for update in updates:
        factor = 1.0 - DECAY ** update.step
        debiased.append(replace(
            update,
            recorded_debiased=tuple(
                value / factor
                for value in update.recorded_shadow)))
    show("debias on copy init", audit(tensors, debiased))

    # Horizon claimed from the wrong decay.
    show("horizon overclaimed", audit(tensors, updates,
                                      claimed_horizon=1000.0))

    # Eval swap that never swapped, then one that never restored.
    last = next(u for u in updates
                if u.tensor == NAMES[0] and u.step == STEPS)
    never_swapped = EmaSwap(
        STEPS, NAMES[0], last.online_values, last.recorded_shadow,
        last.online_values, last.online_values)
    show("eval on online", audit(tensors, updates,
                                 swaps=[never_swapped]))
    never_restored = EmaSwap(
        STEPS, NAMES[0], last.online_values, last.recorded_shadow,
        last.recorded_shadow, last.recorded_shadow)
    show("restore left shadow", audit(tensors, updates,
                                      swaps=[never_restored]))
    clean_swap = EmaSwap(
        STEPS, NAMES[0], last.online_values, last.recorded_shadow,
        last.recorded_shadow, last.online_values)
    show("clean swap", audit(tensors, updates, swaps=[clean_swap]))

    # Thin and undeclared records read unknown, not sound.
    show("three tensors", audit(
        tensors[:3],
        [u for u in updates if u.tensor in NAMES[:3]]))
    show("recipe undeclared", audit_ema("undeclared", tensors,
                                        updates))


if __name__ == "__main__":
    main()
