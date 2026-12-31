"""Paged KV block table audit on constructed serving snapshots.

Seeded snapshots of 32 requests sharing a twelve block prompt prefix:
what the block tables claim against the isolation and pool
accounting a paged KV cache promises. The snapshots are constructed;
nothing here ran a model or a server. The question is only whether
shared blocks are protected, reference counts match the tables, and
every pool block is accounted for.

    PYTHONPATH=src python3 examples/paged_kv_audit.py
"""

import random
from collections import Counter
from dataclasses import replace

from agent_eval import BlockTable, PagedKVThresholds, audit_paged_kv

rng = random.Random(11)
BLOCK_SIZE = 16
REQUESTS = 32
PREFIX_BLOCKS = 12
FREE_BLOCKS = 64


def make_snapshot(requests=REQUESTS, shared_prefix=True):
    tables = []
    next_block = PREFIX_BLOCKS if shared_prefix else 0
    for index in range(requests):
        suffix_tokens = rng.randint(20, 180)
        tokens = PREFIX_BLOCKS * BLOCK_SIZE + suffix_tokens
        blocks_needed = -(-tokens // BLOCK_SIZE)
        private_count = (blocks_needed - PREFIX_BLOCKS
                         if shared_prefix else blocks_needed)
        private = list(range(next_block, next_block + private_count))
        next_block += len(private)
        if shared_prefix:
            block_ids = list(range(PREFIX_BLOCKS)) + private
            hashes = [f"prefix-{i}" for i in range(PREFIX_BLOCKS)]
        else:
            block_ids = private
            hashes = []
        for position in range(len(hashes), blocks_needed):
            full = (position + 1) * BLOCK_SIZE <= tokens
            hashes.append(f"request-{index}-block-{position}"
                          if full else None)
        writable = [False] * blocks_needed
        if tokens % BLOCK_SIZE:
            writable[-1] = True
        tables.append(BlockTable(
            request_id=f"request-{index}",
            token_count=tokens,
            block_ids=tuple(block_ids),
            content_hashes=tuple(hashes),
            writable=tuple(writable)))
    return tables


def artifacts(tables):
    references = Counter()
    for table in tables:
        references.update(table.block_ids)
    distinct = set(references)
    total = max(distinct) + 1 + FREE_BLOCKS
    free = [block for block in range(total) if block not in distinct]
    return total, free, dict(references)


def run(name, tables, **overrides):
    total, free, refcounts = artifacts(tables)
    kwargs = dict(block_size=BLOCK_SIZE, total_blocks=total,
                  free_block_ids=free, refcounts=refcounts,
                  require_sharing=True, claim_prefix_sharing=True)
    kwargs.update(overrides)
    summary = audit_paged_kv(name, tables, **kwargs)
    print(f"{name:<42} {summary.verdict:<8} "
          f"shared {summary.shared_blocks}, "
          f"distinct {summary.distinct_blocks}, "
          f"utilisation {summary.pool_utilisation:.4f}, "
          f"fragmentation "
          f"{summary.internal_fragmentation_fraction:.4f}")
    for reason in summary.reasons[:1]:
        print(f"    {reason}")
    return summary


clean = make_snapshot()
total, free, refcounts = artifacts(clean)

# Clean near misses: shared prefix protected, then the same traffic
# with no sharing at all, which is sound but tests no copy-on-write.
run("clean shared prefix", clean)
run("clean, no sharing, none claimed", make_snapshot(shared_prefix=False),
    require_sharing=False, claim_prefix_sharing=False)

# Planted faults, one invariant at a time.
writable = [replace(table, writable=tuple(
    [True] * PREFIX_BLOCKS + list(table.writable[PREFIX_BLOCKS:])))
    for table in clean]
run("shared prefix left writable", writable)

drifted = dict(refcounts)
drifted[0] = 1
run("shared block reference count drifted", clean, refcounts=drifted)
run("live block on the free list", clean, free_block_ids=free + [0])
run("pool blocks leaked", clean, free_block_ids=free[:-10])

duplicated = list(clean)
first = duplicated[0]
block_ids = list(first.block_ids)
hashes = list(first.content_hashes)
block_ids[-2] = block_ids[-3]
hashes[-2] = hashes[-3]
duplicated[0] = replace(first, block_ids=tuple(block_ids),
                        content_hashes=tuple(hashes))
run("one block named twice in a table", duplicated)

overlong = list(clean)
extra = max(block for table in clean for block in table.block_ids) + 1
overlong[0] = replace(
    overlong[0],
    block_ids=overlong[0].block_ids + (extra,),
    content_hashes=overlong[0].content_hashes + (None,),
    writable=overlong[0].writable + (False,))
run("table longer than its token count", overlong)

conflicting = list(clean)
hashes = list(conflicting[0].content_hashes)
hashes[1] = "some-other-prefix"
conflicting[0] = replace(conflicting[0], content_hashes=tuple(hashes))
run("shared block, two content hashes", conflicting)

copied = list(clean)
fresh = max(block for table in clean for block in table.block_ids) + 1
copied[0] = replace(
    copied[0],
    block_ids=(fresh,) + copied[0].block_ids[1:])
run("prefix copied instead of shared", copied)

# Evidence that proves nothing reads unknown.
run("four requests only", clean[:4])
run("sharing claimed, none observed",
    make_snapshot(shared_prefix=False))
run("reference counts and free list missing", clean,
    refcounts=None, free_block_ids=None)
run("fragmentation bound claimed and missed", clean,
    thresholds=PagedKVThresholds(
        max_internal_fragmentation_fraction=0.01))
