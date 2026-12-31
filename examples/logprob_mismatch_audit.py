"""Logprob mismatch audit on constructed RL rollout batches.

Seeded paired logprobs: what the rollout engine reported against
what the trainer recomputed for the same sampled tokens. The
logprobs are constructed; nothing here ran a model or trained one.
The question is only whether the two streams, the policy versions,
and the sampling config agree closely enough for the ratios built
from them to mean what the algorithm thinks they mean.

    PYTHONPATH=src python3 examples/logprob_mismatch_audit.py
"""

import math
import random

from agent_eval import RolloutSequence, audit_logprob_mismatch

rng = random.Random(11)
SEQUENCES = 32
TOKENS = 64


def make_batch(delta_fn, version="policy-v42", step=420,
               temperature=1.0, top_p=0.95):
    rows = []
    for index in range(SEQUENCES):
        rollout = tuple(-rng.expovariate(1.0) for _ in range(TOKENS))
        trainer = tuple(
            min(0.0, value + delta_fn(index, position))
            for position, value in enumerate(rollout))
        rows.append(RolloutSequence(
            sequence_id=f"seq-{index}",
            rollout_logprobs=rollout,
            trainer_logprobs=trainer,
            policy_version=version,
            policy_step=step,
            temperature=temperature,
            top_p=top_p))
    return rows


def noise(scale):
    return lambda index, position: rng.gauss(0.0, scale)


scenarios = [
    # Clean near miss: small symmetric numeric noise between engines.
    ("clean engines, small numeric noise", make_batch(noise(0.008)),
     {}),
    # Systematic shift: trainer logprobs sit above rollout logprobs,
    # as when the sampler temperature differs from the trainer view.
    ("systematic shift of 0.15 nats",
     make_batch(lambda i, p: 0.15 + rng.gauss(0.0, 0.01)), {}),
    # Heavy tail: most tokens agree, a slice clips hard.
    ("heavy tail, 8 percent of tokens off by 0.6",
     make_batch(lambda i, p: (0.6 if rng.random() < 0.08
                              else rng.gauss(0.0, 0.008))), {}),
    # Half the sequences shifted up, half down: the signed mean
    # cancels, sequence drift does not.
    ("half shifted up, half down",
     make_batch(lambda i, p: (0.12 if i % 2 == 0 else -0.12)
                + rng.gauss(0.0, 0.01)), {}),
    # Logprobs agree but the data is stale.
    ("agreeing logprobs, stale policy version",
     make_batch(noise(0.008), version="policy-v39", step=390), {}),
    # Logprobs agree but sampling config disagrees.
    ("agreeing logprobs, temperature mismatch",
     make_batch(noise(0.008), temperature=0.7), {}),
    ("agreeing logprobs, top-p mismatch",
     make_batch(noise(0.008), top_p=1.0), {}),
    # Thin evidence and missing provenance read unknown.
    ("three sequences only", make_batch(noise(0.008))[:3], {}),
    ("no version or config recorded",
     [RolloutSequence(
         sequence_id=row.sequence_id,
         rollout_logprobs=row.rollout_logprobs,
         trainer_logprobs=row.trainer_logprobs)
      for row in make_batch(noise(0.008))], {}),
]

for name, rows, overrides in scenarios:
    summary = audit_logprob_mismatch(
        name, rows,
        trainer_policy_version="policy-v42",
        trainer_policy_step=420,
        assumed_temperature=1.0,
        assumed_top_p=0.95,
        **overrides)
    print(f"{name:<42} {summary.verdict:<11} "
          f"mean|delta| {summary.mean_abs_delta:.4f}, "
          f"p95 {summary.p95_abs_delta:.4f}, "
          f"k3 {summary.mean_kl_k3:.6f}, "
          f"clip {summary.clipping_fraction:.4f}, "
          f"drifted {summary.drifted_sequence_fraction:.4f}")
    for reason in summary.reasons[:2]:
        print(f"    {reason}")

print()
print("ratio band at epsilon 0.2 is "
      f"[{math.exp(math.log1p(-0.2)):.2f}, "
      f"{math.exp(math.log1p(0.2)):.2f}] on exp(delta)")
