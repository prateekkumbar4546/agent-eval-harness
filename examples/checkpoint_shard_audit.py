"""Checkpoint shard audit on constructed shard records.

A constructed manifest of 12 tensors sharded over 4 ranks in the
ZeRO and FSDP style, with Adam state beside the parameters:
whether the slices partition each tensor exactly once, what the
padding and balance cost, and whether the slices reconstruct the
values that were saved. The records are constructed; nothing here
read a checkpoint file or ran a trainer.

    PYTHONPATH=src python3 examples/checkpoint_shard_audit.py
"""

from dataclasses import replace

from agent_eval import (
    CheckpointShard,
    CheckpointTensor,
    audit_checkpoint_shards,
    expected_shard_bytes,
    reshard_plan,
)

WORLD = 4
SIZES = [1000, 768, 512, 257, 2048, 384, 129, 640, 96, 1536, 33, 800]
KINDS = ("parameter", "exp_avg", "exp_avg_sq")


def build():
    tensors = []
    shards = []
    for index, numel in enumerate(SIZES):
        values = tuple(((index + 1) * 100000 + i) / 1000.0
                       for i in range(numel))
        tensor = CheckpointTensor(
            f"layer{index}.weight", numel, values=values)
        tensors.append(tensor)
        for kind in KINDS:
            for rank, start, end in reshard_plan(tensor, WORLD):
                shard = CheckpointShard(
                    f"{tensor.name}:{kind}:rank{rank}", rank,
                    tensor.name, start, end, state_kind=kind,
                    values=values[start:end]
                    if kind == "parameter" else None)
                shards.append(replace(
                    shard, recorded_bytes=expected_shard_bytes(shard)))
    return tensors, shards


def show(label, summary):
    print(f"{label}: {summary.verdict} "
          f"covered {summary.covered_elements}/"
          f"{summary.total_elements} gap {summary.gap_elements} "
          f"overlap {summary.overlap_elements} "
          f"padding {summary.padding_fraction:.4f} "
          f"balance {summary.balance_ratio} "
          f"bytes {summary.stored_bytes} "
          f"mismatches {summary.reconstruction_mismatches}")


def main():
    tensors, shards = build()
    clean = audit_checkpoint_shards(
        "clean", tensors, shards, world_size=WORLD,
        required_state_kinds=("exp_avg", "exp_avg_sq"),
        claimed_complete=True,
        claimed_total_bytes=sum(
            expected_shard_bytes(s) for s in shards),
        max_padding_fraction=0.05, max_balance_ratio=1.5)
    show("clean", clean)

    # One rank wrote a stale slice from the previous save: its range
    # repeats the neighbour range, leaving a gap and an overlap.
    stale = list(shards)
    target = next(s for s in stale
                  if s.tensor == "layer0.weight"
                  and s.state_kind == "parameter" and s.rank == 2)
    neighbour = next(s for s in stale
                     if s.tensor == "layer0.weight"
                     and s.state_kind == "parameter" and s.rank == 1)
    stale[stale.index(target)] = replace(
        target, start=neighbour.start, end=neighbour.end,
        values=neighbour.values,
        recorded_bytes=expected_shard_bytes(neighbour))
    show("stale shard", audit_checkpoint_shards(
        "stale", tensors, stale, world_size=WORLD,
        required_state_kinds=("exp_avg", "exp_avg_sq"),
        claimed_complete=True))

    # Padding saved as real data: the last slice of a tensor whose
    # size is not divisible by the world reaches past the end.
    padded = list(shards)
    last = next(s for s in padded
                if s.tensor == "layer3.weight"
                and s.state_kind == "parameter" and s.rank == 3)
    padded[padded.index(last)] = replace(
        last, end=last.end + 3,
        values=last.values + (0.0, 0.0, 0.0),
        recorded_bytes=None)
    show("padding as data", audit_checkpoint_shards(
        "padded", tensors, padded, world_size=WORLD,
        required_state_kinds=("exp_avg", "exp_avg_sq")))

    # Adam second moment never saved for two tensors.
    no_moment = [s for s in shards
                 if not (s.state_kind == "exp_avg_sq"
                         and s.tensor in ("layer1.weight",
                                          "layer4.weight"))]
    show("missing exp_avg_sq", audit_checkpoint_shards(
        "no-moment", tensors, no_moment, world_size=WORLD,
        required_state_kinds=("exp_avg", "exp_avg_sq"),
        claimed_complete=True))

    # Total bytes claimed for parameters only, next to a checkpoint
    # that also stores two optimiser moments.
    parameter_bytes = sum(expected_shard_bytes(s) for s in shards
                          if s.state_kind == "parameter")
    show("bytes underclaimed", audit_checkpoint_shards(
        "bytes", tensors, shards, world_size=WORLD,
        required_state_kinds=("exp_avg", "exp_avg_sq"),
        claimed_total_bytes=parameter_bytes))

    # A shifted slice: ranges partition cleanly, values do not
    # reconstruct, because one slice holds its neighbour values.
    shifted = list(shards)
    first = next(s for s in shifted
                 if s.tensor == "layer2.weight"
                 and s.state_kind == "parameter" and s.rank == 0)
    second = next(s for s in shifted
                  if s.tensor == "layer2.weight"
                  and s.state_kind == "parameter" and s.rank == 1)
    shifted[shifted.index(first)] = replace(
        first, values=tuple(v + 1.0 for v in first.values))
    show("shifted values", audit_checkpoint_shards(
        "shifted", tensors, shifted, world_size=WORLD,
        required_state_kinds=("exp_avg", "exp_avg_sq")))

    # Thin and undeclared records read unknown, not sound.
    show("three tensors", audit_checkpoint_shards(
        "thin", tensors[:3],
        [s for s in shards
         if s.tensor in {t.name for t in tensors[:3]}],
        world_size=WORLD,
        required_state_kinds=("exp_avg", "exp_avg_sq")))
    show("no world size", audit_checkpoint_shards(
        "undeclared", tensors, shards,
        required_state_kinds=("exp_avg", "exp_avg_sq")))
    show("complete, state undeclared", audit_checkpoint_shards(
        "state-undeclared", tensors, shards, world_size=WORLD,
        claimed_complete=True))

    # Reshard plan for a resume at a different world size.
    plan = reshard_plan(tensors[3], 8)
    print(f"reshard layer3.weight ({tensors[3].numel} elements) "
          f"to 8 ranks: {plan}")


if __name__ == "__main__":
    main()
