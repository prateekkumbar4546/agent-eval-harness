"""Paged KV block table audit for inference serving.

Paged attention stores each request key-value cache in fixed size
physical blocks named by a per request block table, the way virtual
memory names pages. Sharing a prompt prefix then means several tables
name the same physical blocks, copy-on-write protects a shared block
that one request wants to extend, reference counts decide when a
block returns to the free list, and the free list plus the tables
must account for every block in the pool.

Each piece fails quietly. A block freed while another request still
names it gets handed to a new request, and the first request attends
over a stranger cache. A shared block left writable is appended to in
place, so one request rewrites the prefix every other request reads.
A reference count that drifts up leaks blocks until the pool starves
under load it should carry; a count that drifts down frees live
cache. None of this raises. Answers just get worse, or capacity just
shrinks, and the logs still show a healthy server.

This module audits the claim from a caller supplied snapshot of
block tables. Nothing here runs a model or talks to a server.

- Each ``BlockTable`` carries a request id, the token count the
  table holds, the physical ``block_ids`` in logical order, and
  optionally a content hash and a writable flag per logical block.
  A content hash names the tokens in a full block, the key a prefix
  cache looks up. Writable means the block may be written in place;
  only the final partial block of a request may be writable, and
  only while no other request names it.
- Table length must match the token count at the declared block
  size. A physical block named twice inside one table, or named by
  several requests while marked writable, is aliasing. The same
  physical block recorded with two different content hashes is two
  different token spans claiming one storage slot.
- Recorded reference counts must equal the number of table
  references to each block, and a block no table names must carry a
  count of zero. The recorded free list must not overlap the tables,
  must not repeat a block, and together with the tables must
  account for the whole declared pool; blocks in neither place are
  leaked, and blocks in both are one allocation away from being
  handed out twice.
- With ``claim_prefix_sharing``, one content hash on full blocks
  must resolve to one physical block. The same hash stored in
  several blocks is prefix sharing that was claimed and not done,
  paid for in pool capacity. Without the claim it is only reported.
- Internal fragmentation, the unused slots in final blocks, is
  always reported and gated only when the caller sets a bound,
  because it is an efficiency claim, not a soundness one. It is
  logical waste summed over tables; a shared final block would be
  counted once per table that names it.
- Thin evidence reads ``unknown``: too few requests, sharing claimed
  but too few shared blocks observed, or a missing artifact the
  claim needs (block size, pool size, reference counts, free list,
  or content hashes on full blocks under a sharing claim). A proven
  fault reads ``unsound`` at any sample size; the floors only gate
  a clean verdict.

Verdicts: ``sound`` when every invariant holds on enough requests
with the needed artifacts recorded; ``unsound`` when any invariant
breaks; ``unknown`` on thin evidence or a missing artifact.

Limits, stated plainly: the audit checks one recorded snapshot, not
the allocator. A race that frees and reallocates a block between
snapshots, a kernel that writes outside the table it was handed, or
a content hash computed over the wrong tokens all pass here. The
reference count model assumes the tables are every holder and that
cached but unreferenced blocks sit on the free list with a count of
zero; a stack that counts a cache index as a holder must record
counts on that basis or scope the claim with
``require_refcounts=False``. One snapshot also says nothing about
whether the scheduler admits requests fairly or preempts them
safely.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

__all__ = [
    "BlockTable",
    "BlockTableSummary",
    "PagedKVSummary",
    "PagedKVThresholds",
    "audit_paged_kv",
    "blocks_needed",
    "paged_kv_markdown",
    "shared_blocks_needed_for_fault_tolerance",
]

VERDICTS = ("sound", "unsound", "unknown")


def _check_block_ids(name: str, values: Any) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of ints")
    out = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} entries must be ints, got {value!r}")
        if value < 0:
            raise ValueError(
                f"{name} entries must be at least 0, got {value}")
        out.append(value)
    return tuple(out)


def _plural(count: int, singular: str, plural: str) -> str:
    return singular if count == 1 else plural


def _check_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


@dataclass(frozen=True)
class BlockTable:
    """One request block table in a recorded snapshot.

    ``block_ids`` names physical blocks in logical order, so entry
    ``i`` holds tokens ``i * block_size`` onwards. ``content_hashes``
    and ``writable`` align with ``block_ids`` when supplied; a hash
    may be ``None`` where none was recorded, which is normal for a
    final partial block. ``slice`` names the traffic slice; the
    default is the whole snapshot.
    """

    request_id: str
    token_count: int
    block_ids: tuple[int, ...]
    content_hashes: Optional[tuple[Optional[str], ...]] = None
    writable: Optional[tuple[bool, ...]] = None
    slice: str = "all"

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(self.slice, str) or not self.slice:
            raise ValueError("slice must be a non-empty string")
        if isinstance(self.token_count, bool) or not isinstance(
                self.token_count, int):
            raise ValueError("token_count must be an int")
        if self.token_count < 0:
            raise ValueError("token_count must be at least 0")
        blocks = _check_block_ids("block_ids", self.block_ids)
        object.__setattr__(self, "block_ids", blocks)
        if self.content_hashes is not None:
            if isinstance(self.content_hashes, (str, bytes)) or not isinstance(
                    self.content_hashes, Sequence):
                raise ValueError(
                    "content_hashes must be a sequence of strings or None")
            hashes = tuple(self.content_hashes)
            for value in hashes:
                if value is not None and (
                        not isinstance(value, str) or not value):
                    raise ValueError(
                        "content_hashes entries must be non-empty "
                        f"strings or None, got {value!r}")
            if len(hashes) != len(blocks):
                raise ValueError(
                    "content_hashes must align with block_ids, got "
                    f"{len(hashes)} and {len(blocks)}")
            object.__setattr__(self, "content_hashes", hashes)
        if self.writable is not None:
            if isinstance(self.writable, (str, bytes)) or not isinstance(
                    self.writable, Sequence):
                raise ValueError("writable must be a sequence of bools")
            flags = tuple(self.writable)
            for value in flags:
                if not isinstance(value, bool):
                    raise ValueError(
                        f"writable entries must be bools, got {value!r}")
            if len(flags) != len(blocks):
                raise ValueError(
                    "writable must align with block_ids, got "
                    f"{len(flags)} and {len(blocks)}")
            object.__setattr__(self, "writable", flags)


@dataclass(frozen=True)
class PagedKVThresholds:
    """Bounds for calling a block table snapshot sound.

    ``max_internal_fragmentation_fraction`` is unset by default, so
    final block waste is reported but not gated unless the caller
    claims it. ``min_requests`` and ``min_shared_blocks`` are the
    evidence floors for a clean verdict; shared blocks are the unit
    of evidence for a sharing claim, since tables that share nothing
    test no copy-on-write or reference counting at all.
    """

    max_internal_fragmentation_fraction: Optional[float] = None
    min_requests: int = 16
    min_shared_blocks: int = 8

    def __post_init__(self) -> None:
        value = self.max_internal_fragmentation_fraction
        if value is not None:
            if isinstance(value, bool) or not isinstance(
                    value, (int, float)):
                raise ValueError(
                    "max_internal_fragmentation_fraction must be a "
                    f"number, got {value!r}")
            if not math.isfinite(float(value)) or not 0 <= value <= 1:
                raise ValueError(
                    "max_internal_fragmentation_fraction must be in "
                    f"[0, 1], got {value!r}")
            object.__setattr__(
                self, "max_internal_fragmentation_fraction", float(value))
        for name in ("min_requests", "min_shared_blocks"):
            _check_positive_int(name, getattr(self, name))


@dataclass(frozen=True)
class BlockTableSummary:
    """Accounting for one request block table."""

    request_id: str
    slice: str
    tokens: int
    blocks: int
    expected_blocks: Optional[int]
    wasted_slots: Optional[int]
    duplicate_blocks: int
    shared_blocks: int
    writable_shared_blocks: int
    writable_sealed_blocks: int
    length_mismatch: bool

    @property
    def faults(self) -> int:
        return (self.duplicate_blocks + self.writable_shared_blocks
                + self.writable_sealed_blocks
                + (1 if self.length_mismatch else 0))


@dataclass(frozen=True)
class PagedKVSummary:
    name: str
    verdict: str
    block_size: Optional[int]
    total_blocks: Optional[int]
    requests: int
    tokens: int
    block_references: int
    distinct_blocks: int
    shared_blocks: int
    shared_references: int
    max_refcount: int
    pool_utilisation: Optional[float]
    wasted_slots: Optional[int]
    internal_fragmentation_fraction: Optional[float]
    duplicate_blocks: int
    out_of_range_blocks: int
    length_mismatches: int
    writable_shared_blocks: int
    writable_sealed_blocks: int
    content_hash_conflicts: int
    unshared_duplicate_hashes: int
    missing_full_block_hashes: int
    refcount_mismatches: int
    max_refcount_error: int
    free_blocks: Optional[int]
    free_duplicate_blocks: int
    free_allocated_overlap: int
    unaccounted_blocks: Optional[int]
    requests_with_faults: int
    worst_requests: tuple[BlockTableSummary, ...]
    reasons: tuple[str, ...]


def blocks_needed(token_count: int, block_size: int) -> int:
    """Physical blocks a request of ``token_count`` tokens occupies."""
    if isinstance(token_count, bool) or not isinstance(token_count, int):
        raise ValueError("token_count must be an int")
    if token_count < 0:
        raise ValueError("token_count must be at least 0")
    _check_positive_int("block_size", block_size)
    return -(-token_count // block_size)


def shared_blocks_needed_for_fault_tolerance(
        tolerance: float, confidence: float = 0.95) -> int:
    """Shared blocks to inspect with zero faults to bound the fault rate.

    With no faults in ``n`` independent shared blocks, the fault rate
    is below ``tolerance`` at the stated confidence when
    ``(1 - tolerance) ** n <= 1 - confidence``. Shared blocks inside
    one snapshot share an allocator, so treat the result as a floor
    across snapshots, not a guarantee within one.
    """
    for name, value in (("tolerance", tolerance),
                        ("confidence", confidence)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number, got {value!r}")
        if not math.isfinite(float(value)) or not 0 < value < 1:
            raise ValueError(f"{name} must be in (0, 1), got {value!r}")
    return math.ceil(math.log(1.0 - confidence) / math.log(1.0 - tolerance))


def _is_full_block(table: BlockTable, index: int,
                   block_size: Optional[int]) -> bool:
    if block_size is None:
        return index < len(table.block_ids) - 1
    return (index + 1) * block_size <= table.token_count


def audit_paged_kv(
        name: str,
        tables: Sequence[BlockTable],
        block_size: Optional[int] = None,
        total_blocks: Optional[int] = None,
        free_block_ids: Optional[Sequence[int]] = None,
        refcounts: Optional[Mapping[int, int]] = None,
        require_sharing: bool = False,
        claim_prefix_sharing: bool = False,
        require_refcounts: bool = True,
        require_free_list: bool = True,
        thresholds: Optional[PagedKVThresholds] = None,
) -> PagedKVSummary:
    """Audit whether a paged KV snapshot keeps requests isolated.

    ``block_size`` and ``total_blocks`` declare the pool geometry.
    Leaving either unset reads ``unknown`` on otherwise clean tables,
    because table lengths and pool accounting cannot be checked
    against a geometry nobody stated. ``require_refcounts`` and
    ``require_free_list`` scope the claim the same way: a caller who
    cannot record those artifacts sets them false and gets a verdict
    on the tables alone, named as such in the reasons.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    if block_size is not None:
        _check_positive_int("block_size", block_size)
    if total_blocks is not None:
        _check_positive_int("total_blocks", total_blocks)
    if isinstance(tables, (str, bytes)) or not tables:
        raise ValueError("tables must be a non-empty sequence")
    rows = list(tables)
    for row in rows:
        if not isinstance(row, BlockTable):
            raise ValueError("tables must hold BlockTable rows")
    ids = [row.request_id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("request_id values must be unique")
    bounds = thresholds if thresholds is not None else PagedKVThresholds()
    if not isinstance(bounds, PagedKVThresholds):
        raise ValueError("thresholds must be a PagedKVThresholds")
    free_ids = None
    if free_block_ids is not None:
        free_ids = _check_block_ids("free_block_ids", free_block_ids)
    recorded_refcounts: Optional[dict[int, int]] = None
    if refcounts is not None:
        if not isinstance(refcounts, Mapping):
            raise ValueError("refcounts must be a mapping of block to int")
        recorded_refcounts = {}
        for block, count in refcounts.items():
            if isinstance(block, bool) or not isinstance(block, int) \
                    or block < 0:
                raise ValueError(
                    f"refcounts keys must be block ids, got {block!r}")
            if isinstance(count, bool) or not isinstance(count, int) \
                    or count < 0:
                raise ValueError(
                    f"refcounts values must be counts, got {count!r}")
            recorded_refcounts[block] = count

    references: Counter[int] = Counter()
    holders: Counter[int] = Counter()
    for row in rows:
        references.update(row.block_ids)
        holders.update(set(row.block_ids))
    distinct = set(references)
    shared = {block for block, count in holders.items() if count > 1}
    tokens = sum(row.token_count for row in rows)
    block_references = sum(len(row.block_ids) for row in rows)

    per_request: list[BlockTableSummary] = []
    writable_shared = 0
    writable_sealed = 0
    for row in rows:
        duplicates = len(row.block_ids) - len(set(row.block_ids))
        expected = (blocks_needed(row.token_count, block_size)
                    if block_size is not None else None)
        wasted = (len(row.block_ids) * block_size - row.token_count
                  if block_size is not None else None)
        row_writable_shared = 0
        row_writable_sealed = 0
        if row.writable is not None:
            for index, (block, flag) in enumerate(
                    zip(row.block_ids, row.writable)):
                if not flag:
                    continue
                if holders[block] > 1:
                    row_writable_shared += 1
                if _is_full_block(row, index, block_size):
                    row_writable_sealed += 1
        writable_shared += row_writable_shared
        writable_sealed += row_writable_sealed
        per_request.append(BlockTableSummary(
            request_id=row.request_id,
            slice=row.slice,
            tokens=row.token_count,
            blocks=len(row.block_ids),
            expected_blocks=expected,
            wasted_slots=wasted,
            duplicate_blocks=duplicates,
            shared_blocks=sum(1 for block in row.block_ids
                              if block in shared),
            writable_shared_blocks=row_writable_shared,
            writable_sealed_blocks=row_writable_sealed,
            length_mismatch=(expected is not None
                             and expected != len(row.block_ids))))

    duplicate_blocks = sum(item.duplicate_blocks for item in per_request)
    length_mismatches = sum(1 for item in per_request
                            if item.length_mismatch)
    out_of_range = (sum(1 for block in distinct if block >= total_blocks)
                    if total_blocks is not None else 0)
    wasted_slots = (sum(item.wasted_slots or 0 for item in per_request)
                    if block_size is not None else None)
    capacity_slots = block_references * block_size \
        if block_size is not None else None
    fragmentation = (wasted_slots / capacity_slots
                     if wasted_slots is not None and capacity_slots
                     else None)

    hashes_by_block: dict[int, set[str]] = {}
    blocks_by_hash: dict[str, set[int]] = {}
    missing_hashes = 0
    for row in rows:
        for index, block in enumerate(row.block_ids):
            value = (row.content_hashes[index]
                     if row.content_hashes is not None else None)
            if value is None:
                if _is_full_block(row, index, block_size):
                    missing_hashes += 1
                continue
            hashes_by_block.setdefault(block, set()).add(value)
            if _is_full_block(row, index, block_size):
                blocks_by_hash.setdefault(value, set()).add(block)
    hash_conflicts = sum(1 for values in hashes_by_block.values()
                         if len(values) > 1)
    unshared_duplicate_hashes = sum(
        len(blocks) - 1 for blocks in blocks_by_hash.values()
        if len(blocks) > 1)

    refcount_mismatches = 0
    max_refcount_error = 0
    missing_refcounts = 0
    if recorded_refcounts is not None:
        for block in distinct:
            if block not in recorded_refcounts:
                missing_refcounts += 1
                continue
            error = abs(recorded_refcounts[block] - references[block])
            if error:
                refcount_mismatches += 1
                max_refcount_error = max(max_refcount_error, error)
        for block, count in recorded_refcounts.items():
            if block not in distinct and count:
                refcount_mismatches += 1
                max_refcount_error = max(max_refcount_error, count)

    free_duplicates = 0
    free_overlap = 0
    unaccounted: Optional[int] = None
    if free_ids is not None:
        free_duplicates = len(free_ids) - len(set(free_ids))
        free_overlap = len(set(free_ids) & distinct)
        if total_blocks is not None:
            unaccounted = total_blocks - len(set(free_ids) | distinct)

    faults: list[str] = []
    if duplicate_blocks:
        faults.append(
            f"{duplicate_blocks} physical "
            f"{_plural(duplicate_blocks, 'block is', 'blocks are')} "
            f"named twice "
            f"inside one table, so two logical spans alias one "
            f"storage slot")
    if length_mismatches:
        faults.append(
            f"{length_mismatches} of {len(rows)} tables hold a block "
            f"count that does not match their token count at block "
            f"size {block_size}, so tokens are missing storage or "
            f"storage is held for tokens that do not exist")
    if out_of_range:
        faults.append(
            f"{out_of_range} named "
            f"{_plural(out_of_range, 'block sits', 'blocks sit')} "
            f"outside the declared "
            f"pool of {total_blocks} blocks")
    if writable_shared:
        faults.append(
            f"{writable_shared} writable block "
            f"{_plural(writable_shared, 'reference', 'references')} "
            f"{_plural(writable_shared, 'names', 'name')} "
            f"blocks "
            f"other requests also hold, so copy-on-write is not "
            f"protecting the shared prefix from in place appends")
    if writable_sealed:
        faults.append(
            f"{writable_sealed} full "
            f"{_plural(writable_sealed, 'block is', 'blocks are')} "
            f"marked writable, "
            f"although only a final partial block may be written in "
            f"place")
    if hash_conflicts:
        faults.append(
            f"{hash_conflicts} physical "
            f"{_plural(hash_conflicts, 'block carries', 'blocks carry')} "
            f"two different "
            f"content hashes, so different token spans claim the "
            f"same storage")
    if claim_prefix_sharing and unshared_duplicate_hashes:
        faults.append(
            f"prefix sharing is claimed but "
            f"{unshared_duplicate_hashes} duplicate full block "
            f"{_plural(unshared_duplicate_hashes, 'copy', 'copies')} "
            f"{_plural(unshared_duplicate_hashes, 'stores', 'store')} "
            f"a content hash another block already "
            f"holds, paid for in pool capacity")
    if refcount_mismatches:
        faults.append(
            f"recorded reference counts disagree with the tables on "
            f"{refcount_mismatches} "
            f"{_plural(refcount_mismatches, 'block', 'blocks')}, "
            f"largest error "
            f"{max_refcount_error}; a count that drifts down frees "
            f"live cache and a count that drifts up leaks the pool")
    if free_duplicates:
        faults.append(
            f"the free list repeats "
            f"{free_duplicates} "
            f"{_plural(free_duplicates, 'block', 'blocks')}, so "
            f"one block can be handed out twice")
    if free_overlap:
        faults.append(
            f"{free_overlap} "
            f"{_plural(free_overlap, 'block sits', 'blocks sit')} "
            f"on the free list while still named by a table, "
            f"so the next allocation "
            f"overwrites live cache")
    if unaccounted is not None and unaccounted > 0:
        faults.append(
            f"{unaccounted} of {total_blocks} pool blocks are in "
            f"neither a table nor the free list, so they are leaked "
            f"out of the pool")
    if (bounds.max_internal_fragmentation_fraction is not None
            and fragmentation is not None
            and fragmentation
            > bounds.max_internal_fragmentation_fraction):
        faults.append(
            f"internal fragmentation {fragmentation:.4f} exceeds "
            f"the claimed bound "
            f"{bounds.max_internal_fragmentation_fraction:.4f}")

    unknown: list[str] = []
    if len(rows) < bounds.min_requests:
        unknown.append(
            f"only {len(rows)} requests in the snapshot, below the "
            f"evidence floor of {bounds.min_requests}")
    if require_sharing and len(shared) < bounds.min_shared_blocks:
        unknown.append(
            f"sharing is claimed but only {len(shared)} blocks are "
            f"shared, below the evidence floor of "
            f"{bounds.min_shared_blocks}; tables that share nothing "
            f"test no copy-on-write at all")
    if block_size is None:
        unknown.append(
            "block size is not declared, so table lengths cannot "
            "be checked against token counts")
    if total_blocks is None:
        unknown.append(
            "pool size is not declared, so named blocks cannot be "
            "checked against the pool")
    if require_refcounts and recorded_refcounts is None:
        unknown.append(
            "reference counts are not recorded, so nothing proves "
            "a shared block survives until its last holder leaves")
    elif recorded_refcounts is not None and missing_refcounts:
        unknown.append(
            f"reference counts are missing on {missing_refcounts} "
            f"of {len(distinct)} named blocks")
    if require_free_list and free_ids is None:
        unknown.append(
            "the free list is not recorded, so leaked blocks "
            "cannot be told from free ones")
    if claim_prefix_sharing and missing_hashes:
        unknown.append(
            f"prefix sharing is claimed but content hashes are "
            f"missing on {missing_hashes} full block references, "
            f"so sharing cannot be checked there")

    if faults:
        verdict = "unsound"
        reasons = tuple(faults + unknown)
    elif unknown:
        verdict = "unknown"
        reasons = tuple(unknown)
    else:
        verdict = "sound"
        scope = []
        if not require_refcounts:
            scope.append("reference counts out of scope")
        if not require_free_list:
            scope.append("free list out of scope")
        suffix = f" ({', '.join(scope)})" if scope else ""
        reasons = (
            f"{len(rows)} tables name {len(distinct)} distinct "
            f"blocks with {len(shared)} shared, reference counts "
            f"and pool accounting match the tables, and no shared "
            f"or sealed block is writable{suffix}",)

    worst = tuple(sorted(
        per_request,
        key=lambda item: (-item.faults, item.request_id))[:5])
    return PagedKVSummary(
        name=name,
        verdict=verdict,
        block_size=block_size,
        total_blocks=total_blocks,
        requests=len(rows),
        tokens=tokens,
        block_references=block_references,
        distinct_blocks=len(distinct),
        shared_blocks=len(shared),
        shared_references=sum(references[block] for block in shared),
        max_refcount=max(references.values(), default=0),
        pool_utilisation=(len(distinct) / total_blocks
                          if total_blocks else None),
        wasted_slots=wasted_slots,
        internal_fragmentation_fraction=fragmentation,
        duplicate_blocks=duplicate_blocks,
        out_of_range_blocks=out_of_range,
        length_mismatches=length_mismatches,
        writable_shared_blocks=writable_shared,
        writable_sealed_blocks=writable_sealed,
        content_hash_conflicts=hash_conflicts,
        unshared_duplicate_hashes=unshared_duplicate_hashes,
        missing_full_block_hashes=missing_hashes,
        refcount_mismatches=refcount_mismatches,
        max_refcount_error=max_refcount_error,
        free_blocks=len(free_ids) if free_ids is not None else None,
        free_duplicate_blocks=free_duplicates,
        free_allocated_overlap=free_overlap,
        unaccounted_blocks=unaccounted,
        requests_with_faults=sum(1 for item in per_request if item.faults),
        worst_requests=worst,
        reasons=reasons)


def paged_kv_markdown(summary: PagedKVSummary) -> str:
    """Markdown table for one paged KV block table audit."""
    if not isinstance(summary, PagedKVSummary):
        raise ValueError("summary must be a PagedKVSummary")
    fragmentation = summary.internal_fragmentation_fraction
    utilisation = summary.pool_utilisation
    lines = [
        f"## Paged KV block tables: {summary.name}",
        "",
        f"Verdict: **{summary.verdict}** "
        f"(block size: {summary.block_size or 'not declared'}, "
        f"pool: {summary.total_blocks or 'not declared'} blocks)",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Requests | {summary.requests} |",
        f"| Tokens | {summary.tokens} |",
        f"| Block references | {summary.block_references} |",
        f"| Distinct blocks | {summary.distinct_blocks} |",
        f"| Shared blocks | {summary.shared_blocks} "
        f"({summary.shared_references} references, largest "
        f"reference count {summary.max_refcount}) |",
        (f"| Pool utilisation | {utilisation:.4f} |"
         if utilisation is not None
         else "| Pool utilisation | unknown |"),
        (f"| Internal fragmentation | {fragmentation:.4f} |"
         if fragmentation is not None
         else "| Internal fragmentation | unknown |"),
        f"| Duplicate blocks in a table | {summary.duplicate_blocks} |",
        f"| Length mismatches | {summary.length_mismatches} |",
        f"| Writable shared references | "
        f"{summary.writable_shared_blocks} |",
        f"| Writable sealed blocks | {summary.writable_sealed_blocks} |",
        f"| Content hash conflicts | "
        f"{summary.content_hash_conflicts} |",
        f"| Unshared duplicate hashes | "
        f"{summary.unshared_duplicate_hashes} |",
        f"| Reference count mismatches | "
        f"{summary.refcount_mismatches} |",
        f"| Free list overlap | {summary.free_allocated_overlap} |",
        (f"| Unaccounted pool blocks | {summary.unaccounted_blocks} |"
         if summary.unaccounted_blocks is not None
         else "| Unaccounted pool blocks | unknown |"),
        "",
    ]
    lines.extend(f"- {reason}" for reason in summary.reasons)
    return "\n".join(lines) + "\n"
