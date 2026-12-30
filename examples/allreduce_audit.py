"""Gradient all-reduce audit on constructed per rank telemetry.

Three synchronised steps over two uneven shards, 100 samples on
rank 0 and 50 on rank 1, so the sample weighted mean and the
rank mean genuinely differ. The first step reduces correctly
and is equivalent to the single device step. The second
averages the rank means, which upweights every sample on the
small shard two to one; the audit names the reduction that
actually ran. The third drops rank 1 from the collective
entirely. A short sharding audit follows.

The numbers are constructed to show the checks. Nothing here
ran a collective or trained a model.

    PYTHONPATH=src python3 examples/allreduce_audit.py
"""

from agent_eval import (
    RankGradient,
    ShardAssignment,
    allreduce_markdown,
    audit_allreduce,
    audit_sharding,
    sharding_markdown,
)

LOCAL = {0: (1.0, 2.0), 1: (3.0, -1.0)}
SAMPLES = {0: 100, 1: 50}


def step(reduced):
    return [
        RankGradient(rank=rank, samples=SAMPLES[rank],
                     local_gradient=LOCAL[rank],
                     reduced_gradient=reduced)
        for rank in (0, 1)
    ]


for name, reduced in (
        ("weighted-mean", (5.0 / 3.0, 1.0)),
        ("rank-mean", (2.0, 0.5)),
        ("rank-1-dropped", (1.0, 2.0))):
    print(allreduce_markdown(
        audit_allreduce(name, step(reduced), world_size=2)))

shards = [
    ShardAssignment("embed", 1000, 0),
    ShardAssignment("layer0", 900, 1),
    ShardAssignment("layer1", 950, 0),
    ShardAssignment("head", 1000, 1),
]
print(sharding_markdown(audit_sharding(
    "partition", shards, world_size=2,
    expected_tensors=["embed", "layer0", "layer1", "head"])))
