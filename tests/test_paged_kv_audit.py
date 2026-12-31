"""Tests for the paged KV block table audit."""

import unittest
from collections import Counter
from dataclasses import replace

from agent_eval import (
    BlockTable,
    PagedKVThresholds,
    audit_paged_kv,
    blocks_needed,
    paged_kv_markdown,
    shared_blocks_needed_for_fault_tolerance,
)

BLOCK_SIZE = 16
PREFIX_BLOCKS = 12
FREE_BLOCKS = 64


def make_snapshot(requests=32, shared_prefix=True):
    tables = []
    next_block = PREFIX_BLOCKS if shared_prefix else 0
    for index in range(requests):
        tokens = PREFIX_BLOCKS * BLOCK_SIZE + 20 + (index * 37) % 160
        needed = blocks_needed(tokens, BLOCK_SIZE)
        private_count = needed - PREFIX_BLOCKS if shared_prefix else needed
        private = list(range(next_block, next_block + private_count))
        next_block += private_count
        if shared_prefix:
            block_ids = list(range(PREFIX_BLOCKS)) + private
            hashes = [f"prefix-{i}" for i in range(PREFIX_BLOCKS)]
        else:
            block_ids = private
            hashes = []
        for position in range(len(hashes), needed):
            full = (position + 1) * BLOCK_SIZE <= tokens
            hashes.append(f"request-{index}-block-{position}"
                          if full else None)
        writable = [False] * needed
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


def audit(tables, **overrides):
    total, free, refcounts = artifacts(tables)
    kwargs = dict(block_size=BLOCK_SIZE, total_blocks=total,
                  free_block_ids=free, refcounts=refcounts,
                  require_sharing=True, claim_prefix_sharing=True)
    kwargs.update(overrides)
    return audit_paged_kv("run", tables, **kwargs)


class CleanSnapshotTests(unittest.TestCase):
    def test_clean_shared_prefix_reads_sound(self):
        summary = audit(make_snapshot())
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.requests, 32)
        self.assertEqual(summary.shared_blocks, PREFIX_BLOCKS)
        self.assertEqual(summary.max_refcount, 32)
        self.assertEqual(summary.shared_references, 32 * PREFIX_BLOCKS)
        self.assertEqual(summary.requests_with_faults, 0)
        self.assertEqual(summary.unaccounted_blocks, 0)
        self.assertGreater(summary.pool_utilisation, 0)
        self.assertLess(summary.pool_utilisation, 1)

    def test_no_sharing_is_sound_when_none_claimed(self):
        summary = audit(make_snapshot(shared_prefix=False),
                        require_sharing=False,
                        claim_prefix_sharing=False)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.shared_blocks, 0)

    def test_zero_token_request_is_not_a_fault(self):
        tables = make_snapshot() + [BlockTable("empty", 0, ())]
        summary = audit(tables)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.requests, 33)

    def test_fragmentation_reported_but_ungated_by_default(self):
        summary = audit(make_snapshot())
        self.assertGreater(summary.internal_fragmentation_fraction, 0.01)
        self.assertEqual(summary.verdict, "sound")

    def test_scoped_out_artifacts_still_read_sound(self):
        summary = audit(make_snapshot(), refcounts=None,
                        free_block_ids=None, require_refcounts=False,
                        require_free_list=False)
        self.assertEqual(summary.verdict, "sound")
        self.assertIn("out of scope", summary.reasons[0])


class FaultTests(unittest.TestCase):
    def test_writable_shared_prefix_reads_unsound(self):
        tables = [replace(table, writable=tuple(
            [True] * PREFIX_BLOCKS + list(table.writable[PREFIX_BLOCKS:])))
            for table in make_snapshot()]
        summary = audit(tables)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.writable_shared_blocks,
                         32 * PREFIX_BLOCKS)
        self.assertEqual(summary.writable_sealed_blocks,
                         32 * PREFIX_BLOCKS)

    def test_writable_shared_partial_block_reads_unsound(self):
        tables = [BlockTable(f"request-{i}", 20, (0, 1),
                             content_hashes=("prefix-0", None),
                             writable=(False, True))
                  for i in range(2)]
        summary = audit_paged_kv(
            "run", tables, block_size=BLOCK_SIZE, total_blocks=10,
            free_block_ids=list(range(2, 10)), refcounts={0: 2, 1: 2},
            thresholds=PagedKVThresholds(min_requests=2,
                                         min_shared_blocks=1))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.writable_shared_blocks, 2)
        self.assertEqual(summary.writable_sealed_blocks, 0)

    def test_writable_sealed_private_block_reads_unsound(self):
        tables = make_snapshot()
        writable = list(tables[0].writable)
        writable[PREFIX_BLOCKS] = True
        tables[0] = replace(tables[0], writable=tuple(writable))
        summary = audit(tables)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.writable_sealed_blocks, 1)
        self.assertEqual(summary.writable_shared_blocks, 0)

    def test_refcount_drift_reads_unsound(self):
        tables = make_snapshot()
        _total, _free, refcounts = artifacts(tables)
        refcounts[0] = 1
        summary = audit(tables, refcounts=refcounts)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.refcount_mismatches, 1)
        self.assertEqual(summary.max_refcount_error, 31)

    def test_refcount_on_unallocated_block_reads_unsound(self):
        tables = make_snapshot()
        _total, free, refcounts = artifacts(tables)
        refcounts[free[0]] = 2
        summary = audit(tables, refcounts=refcounts)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.refcount_mismatches, 1)

    def test_live_block_on_free_list_reads_unsound(self):
        tables = make_snapshot()
        _total, free, _refcounts = artifacts(tables)
        summary = audit(tables, free_block_ids=free + [0])
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.free_allocated_overlap, 1)

    def test_repeated_free_block_reads_unsound(self):
        tables = make_snapshot()
        _total, free, _refcounts = artifacts(tables)
        summary = audit(tables, free_block_ids=free + [free[0]])
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.free_duplicate_blocks, 1)

    def test_leaked_pool_blocks_read_unsound(self):
        tables = make_snapshot()
        _total, free, _refcounts = artifacts(tables)
        summary = audit(tables, free_block_ids=free[:-10])
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.unaccounted_blocks, 10)

    def test_duplicate_block_in_table_reads_unsound(self):
        tables = make_snapshot()
        block_ids = list(tables[0].block_ids)
        hashes = list(tables[0].content_hashes)
        block_ids[-2] = block_ids[-3]
        hashes[-2] = hashes[-3]
        tables[0] = replace(tables[0], block_ids=tuple(block_ids),
                            content_hashes=tuple(hashes))
        summary = audit(tables)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.duplicate_blocks, 1)
        self.assertEqual(summary.shared_blocks, PREFIX_BLOCKS)

    def test_table_length_mismatch_reads_unsound(self):
        tables = make_snapshot()
        extra = max(block for table in tables
                    for block in table.block_ids) + 1
        tables[0] = replace(
            tables[0],
            block_ids=tables[0].block_ids + (extra,),
            content_hashes=tables[0].content_hashes + (None,),
            writable=tables[0].writable + (False,))
        summary = audit(tables)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.length_mismatches, 1)

    def test_out_of_range_block_reads_unsound(self):
        tables = make_snapshot()
        total, free, refcounts = artifacts(tables)
        block_ids = list(tables[0].block_ids)
        block_ids[-1] = total
        tables[0] = replace(tables[0], block_ids=tuple(block_ids))
        summary = audit(tables, total_blocks=total,
                        free_block_ids=free, refcounts=refcounts)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.out_of_range_blocks, 1)

    def test_content_hash_conflict_reads_unsound(self):
        tables = make_snapshot()
        hashes = list(tables[0].content_hashes)
        hashes[1] = "some-other-prefix"
        tables[0] = replace(tables[0], content_hashes=tuple(hashes))
        summary = audit(tables)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.content_hash_conflicts, 1)

    def test_copied_prefix_breaks_sharing_claim(self):
        tables = make_snapshot()
        fresh = max(block for table in tables
                    for block in table.block_ids) + 1
        tables[0] = replace(
            tables[0], block_ids=(fresh,) + tables[0].block_ids[1:])
        summary = audit(tables)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.unshared_duplicate_hashes, 1)

    def test_copied_prefix_without_claim_is_only_reported(self):
        tables = make_snapshot()
        fresh = max(block for table in tables
                    for block in table.block_ids) + 1
        tables[0] = replace(
            tables[0], block_ids=(fresh,) + tables[0].block_ids[1:])
        summary = audit(tables, claim_prefix_sharing=False)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.unshared_duplicate_hashes, 1)

    def test_fragmentation_bound_missed_reads_unsound(self):
        summary = audit(make_snapshot(), thresholds=PagedKVThresholds(
            max_internal_fragmentation_fraction=0.01))
        self.assertEqual(summary.verdict, "unsound")

    def test_proven_fault_reads_unsound_on_thin_evidence(self):
        tables = [replace(table, writable=tuple(
            [True] * PREFIX_BLOCKS + list(table.writable[PREFIX_BLOCKS:])))
            for table in make_snapshot()[:4]]
        summary = audit(tables)
        self.assertEqual(summary.verdict, "unsound")


class UnknownTests(unittest.TestCase):
    def test_too_few_requests_reads_unknown(self):
        summary = audit(make_snapshot()[:4])
        self.assertEqual(summary.verdict, "unknown")

    def test_sharing_claimed_but_none_observed_reads_unknown(self):
        summary = audit(make_snapshot(shared_prefix=False))
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.shared_blocks, 0)

    def test_missing_refcounts_and_free_list_read_unknown(self):
        summary = audit(make_snapshot(), refcounts=None,
                        free_block_ids=None)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(len(summary.reasons), 2)

    def test_missing_refcount_entry_reads_unknown(self):
        tables = make_snapshot()
        _total, _free, refcounts = artifacts(tables)
        del refcounts[0]
        summary = audit(tables, refcounts=refcounts)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.refcount_mismatches, 0)

    def test_missing_full_block_hash_under_claim_reads_unknown(self):
        tables = make_snapshot()
        hashes = list(tables[0].content_hashes)
        hashes[PREFIX_BLOCKS] = None
        tables[0] = replace(tables[0], content_hashes=tuple(hashes))
        summary = audit(tables)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.missing_full_block_hashes, 1)

    def test_undeclared_geometry_reads_unknown(self):
        summary = audit(make_snapshot(), block_size=None,
                        total_blocks=None)
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.internal_fragmentation_fraction)
        self.assertIsNone(summary.pool_utilisation)


class HelperAndValidationTests(unittest.TestCase):
    def test_blocks_needed_rounds_up(self):
        self.assertEqual(blocks_needed(0, 16), 0)
        self.assertEqual(blocks_needed(16, 16), 1)
        self.assertEqual(blocks_needed(17, 16), 2)

    def test_shared_blocks_needed_for_tolerance(self):
        self.assertEqual(
            shared_blocks_needed_for_fault_tolerance(0.02), 149)
        self.assertGreater(
            shared_blocks_needed_for_fault_tolerance(0.01),
            shared_blocks_needed_for_fault_tolerance(0.02))

    def test_markdown_names_verdict_and_counts(self):
        summary = audit(make_snapshot())
        text = paged_kv_markdown(summary)
        self.assertIn("**sound**", text)
        self.assertIn("| Shared blocks | 12 ", text)
        self.assertIn(summary.reasons[0], text)

    def test_worst_requests_rank_faults_first(self):
        tables = make_snapshot()
        writable = list(tables[3].writable)
        writable[PREFIX_BLOCKS] = True
        tables[3] = replace(tables[3], writable=tuple(writable))
        summary = audit(tables)
        self.assertEqual(summary.worst_requests[0].request_id,
                         "request-3")
        self.assertEqual(summary.requests_with_faults, 1)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            BlockTable("", 10, (0,))
        with self.assertRaises(ValueError):
            BlockTable("r", -1, ())
        with self.assertRaises(ValueError):
            BlockTable("r", 10, (-1,))
        with self.assertRaises(ValueError):
            BlockTable("r", 10, (0, 1), content_hashes=("only-one",))
        with self.assertRaises(ValueError):
            BlockTable("r", 10, (0,), writable=(1,))
        with self.assertRaises(ValueError):
            PagedKVThresholds(max_internal_fragmentation_fraction=1.5)
        with self.assertRaises(ValueError):
            PagedKVThresholds(min_requests=0)
        with self.assertRaises(ValueError):
            audit_paged_kv("run", [])
        with self.assertRaises(ValueError):
            audit_paged_kv("run", make_snapshot(), block_size=0)
        with self.assertRaises(ValueError):
            blocks_needed(10, 0)
        with self.assertRaises(ValueError):
            shared_blocks_needed_for_fault_tolerance(1.0)
        tables = make_snapshot()
        tables[1] = replace(tables[1], request_id=tables[0].request_id)
        with self.assertRaises(ValueError):
            audit(tables)


if __name__ == "__main__":
    unittest.main()
