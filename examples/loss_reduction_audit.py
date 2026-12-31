"""Loss reduction audit on constructed fine-tuning batches.

Seeded sequence lengths and per token losses, reduced five ways.
The counts are constructed; nothing here trained a model. The
question is only which denominator implements which objective, and
where the evidence cannot tell the policies apart.

    PYTHONPATH=src python3 examples/loss_reduction_audit.py
"""

import random

from agent_eval import (
    LossBatch,
    LossSequence,
    audit_loss_reduction,
    expected_reduced_loss,
)

rng = random.Random(7)


def make_batches(lengths, batch_size=8, pad_to=None):
    sequences = []
    for index, length in enumerate(lengths):
        mean_loss = 1.2 + rng.random()
        sequences.append(LossSequence(
            sequence_id=f"s{index}",
            supervised_tokens=length,
            token_loss_sum=round(length * mean_loss, 6),
            padded_tokens=pad_to,
            slice="short" if length <= 16 else "long"))
    return tuple(
        LossBatch(batch_id=f"micro-{start // batch_size}",
                  sequences=tuple(sequences[start:start + batch_size]))
        for start in range(0, len(sequences), batch_size))


# Mixed lengths: half short answers, half long ones.
lengths = [rng.choice([8, 12, 16]) for _ in range(16)] + \
    [rng.choice([128, 192, 256]) for _ in range(16)]
rng.shuffle(lengths)
batches = make_batches(lengths, pad_to=256)
# Uneven microbatches for the accumulation case: one full of long
# sequences, the rest short, averaged with equal weight.
uneven = make_batches([256] * 8 + [12] * 24)
equal = make_batches([64] * 16)
thin = make_batches([8, 256, 12])

scenarios = [
    ("token mean, token objective", batches, "token", "token_mean",
     float(expected_reduced_loss(batches, "token_mean"))),
    ("sequence mean, token objective", batches, "token",
     "sequence_mean", None),
    ("sequence mean, sequence objective", batches, "sequence",
     "sequence_mean", None),
    ("microbatch mean, token objective", uneven, "token",
     "microbatch_mean", None),
    ("padded token mean, token objective", batches, "token",
     "padded_token_mean", None),
    ("sequence sum mean, token objective", batches, "token",
     "sequence_sum_mean", None),
    ("claimed token, reported sequence", batches, "token",
     "token_mean",
     float(expected_reduced_loss(batches, "sequence_mean"))),
    ("equal lengths, token objective", equal, "token", "token_mean",
     float(expected_reduced_loss(equal, "token_mean"))),
    ("three sequences, token objective", thin, "token", "token_mean",
     None),
]

for name, rows, objective, policy, reported in scenarios:
    summary = audit_loss_reduction(
        name, rows, objective=objective, policy=policy,
        reported_loss=reported)
    print(f"{name:<38} {summary.verdict:<9} "
          f"skew {summary.weight_tv:.4f}, token ratio "
          f"{summary.token_weight_ratio:.2f}, scale "
          f"{summary.gradient_scale:.4f}")
    for reason in summary.reasons[:1]:
        print(f"    {reason}")
    for slice_row in summary.slices:
        print(f"    slice {slice_row.slice:<6} weight share "
              f"{slice_row.weight_share:.4f} against ideal "
              f"{slice_row.ideal_share:.4f} "
              f"(ratio {slice_row.share_ratio:.2f})")
