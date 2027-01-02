"""LoRA adapter merge audit on constructed merge records.

A constructed manifest of 6 targeted modules at rank 4 and alpha 8
under alpha over r scaling, plus a norm gain and a bias outside
the target set: whether the recorded merged values recompute from
the recorded base and adapter values, and which quiet recipe
change breaks them. The records are constructed; nothing here
loaded a checkpoint or ran a model.

    PYTHONPATH=src python3 examples/lora_audit.py
"""

import math

from agent_eval import LoraMerge, LoraModule, audit_lora_merge

RANK = 4
ALPHA = 8.0
SCALE = ALPHA / RANK
PROBE_ROWS = 8
PROBE_COLS = 10
TARGETED = [
    ("layer0.q_proj", 64, 64),
    ("layer0.k_proj", 32, 64),
    ("layer0.v_proj", 32, 64),
    ("layer0.o_proj", 64, 32),
    ("layer0.gate_proj", 128, 64),
    ("layer0.up_proj", 128, 64),
]
UNTOUCHED = [("norm.weight", 64, 1), ("layer0.bias", 64, 1)]


def base_value(index, i, j):
    return 0.05 * math.sin(1.7 * index + 0.9 * i + 0.4 * j) \
        + 0.01 * (j - i)


def a_value(index, k, j):
    return 0.03 * math.cos(0.8 * index + 1.3 * k + 0.5 * j) \
        + 0.011 * math.sin(0.7 * k * j + index)


def b_value(index, i, k):
    return 0.04 * math.sin(1.1 * index + 0.7 * i + 1.9 * k) \
        + 0.013 * math.cos(0.9 * i * k - index)


def delta(index, i, j, rank=RANK):
    return sum(b_value(index, i, k) * a_value(index, k, j)
               for k in range(rank))


def build(scale=SCALE, rank=RANK, drop=None, double=False,
          sign=1.0, move_untouched=False, swap=False,
          full_rank_delta=False, names=None):
    modules = []
    records = []
    targeted = [entry for entry in TARGETED
                if names is None or entry[0] in names]
    for index, (name, rows, cols) in enumerate(TARGETED):
        if names is not None and name not in names:
            continue
        modules.append(LoraModule(name, rows, cols, targeted=True))
        base = tuple(
            tuple(base_value(index, i, j) for j in range(PROBE_COLS))
            for i in range(PROBE_ROWS))
        lora_a = tuple(
            tuple(a_value(index, k, j) for j in range(PROBE_COLS))
            for k in range(rank))
        lora_b = tuple(
            tuple(b_value(index, i, k) for k in range(rank))
            for i in range(PROBE_ROWS))
        merged = []
        for i in range(PROBE_ROWS):
            row = []
            for j in range(PROBE_COLS):
                if full_rank_delta:
                    change = 0.02 * math.sin(
                        2.3 * i + 1.1 * j + index) \
                        + (0.05 if i == j else 0.0)
                else:
                    change = sign * scale * delta(index, i, j, rank)
                    if double:
                        change *= 2.0
                if drop == name:
                    change = 0.0
                row.append(base[i][j] + change)
            merged.append(tuple(row))
        if swap:
            lora_a, lora_b = lora_b, lora_a
        records.append(LoraMerge(name, base, tuple(merged),
                                 lora_a=lora_a, lora_b=lora_b,
                                 recorded_alpha=ALPHA))
    if names is None:
        for offset, (name, rows, cols) in enumerate(UNTOUCHED):
            modules.append(LoraModule(name, rows, cols,
                                      targeted=False))
            base = tuple(
                (0.5 + 0.01 * i + 0.1 * offset,)
                for i in range(PROBE_ROWS))
            merged = tuple(
                (value[0] + (0.02 if move_untouched else 0.0),)
                for value in base)
            records.append(LoraMerge(name, base, merged))
    return modules, records


def audit(modules, records, **overrides):
    kwargs = dict(rank=RANK, alpha=ALPHA,
                  scaling_mode="alpha_over_r",
                  claimed_targeted_modules=len(TARGETED))
    kwargs.update(overrides)
    return audit_lora_merge("run", modules, records, **kwargs)


def show(label, summary):
    def shown(value):
        return "n/a" if value is None else f"{value:.6g}"
    print(f"{label}: {summary.verdict} "
          f"mismatched_modules {summary.mismatched_modules} "
          f"mismatched_elements {summary.mismatched_elements} "
          f"max_error {shown(summary.max_merge_error)} "
          f"mean_abs_delta {shown(summary.mean_abs_delta)} "
          f"relative_delta {shown(summary.relative_delta_norm)} "
          f"max_delta_rank {summary.max_delta_rank} "
          f"trainable {summary.trainable_parameters}")


def main():
    modules, records = build()
    show("clean", audit(modules, records))

    # rsLoRA scaling run under an alpha over r claim: the adapter
    # lands sqrt(rank) times too strong.
    _, rslora = build(scale=ALPHA / math.sqrt(RANK))
    show("alpha over sqrt(r) under alpha over r claim",
         audit(modules, rslora))

    # Alpha dropped, so the adapter merges at unit scale.
    _, unit = build(scale=1.0)
    show("alpha dropped", audit(modules, unit))

    # Merge run twice on the already merged checkpoint.
    _, doubled = build(double=True)
    show("merged twice", audit(modules, doubled))

    # One targeted module exported without its adapter delta.
    _, dropped = build(drop="layer0.v_proj")
    show("adapter dropped on v_proj", audit(modules, dropped))

    # Modules outside the target set moved anyway.
    _, moved = build(move_untouched=True)
    show("norm and bias moved", audit(modules, moved))

    # A and B swapped in the record.
    _, swapped = build(swap=True)
    show("lora_a and lora_b swapped", audit(modules, swapped))

    # A full rank delta under a rank 4 claim: no rank 4 adapter
    # produces it, whatever A and B say.
    _, full = build(full_rank_delta=True)
    show("full rank delta", audit(modules, full))

    # Thin and undeclared records read unknown, not sound.
    thin_names = {entry[0] for entry in TARGETED[:3]}
    thin_modules, thin_records = build(names=thin_names)
    show("three targeted modules",
         audit(thin_modules, thin_records,
               claimed_targeted_modules=3))
    show("recipe undeclared",
         audit_lora_merge("undeclared", modules, records))


if __name__ == "__main__":
    main()
