import random
import unittest
from dataclasses import replace

from agent_eval import (
    CheckpointShard,
    CheckpointShardThresholds,
    CheckpointTensor,
    audit_checkpoint_shards,
    checkpoint_shard_markdown,
    coverage_gaps,
    expected_shard_bytes,
    reconstruct_values,
    reshard_plan,
    slices_overlap_elements,
    tensors_needed_for_floor,
)

WORLD = 4
SIZES = [1000, 768, 512, 257, 2048, 384, 129, 640, 96, 1536, 33, 800]
KINDS = ("parameter", "exp_avg", "exp_avg_sq")


def build(sizes=SIZES, world=WORLD, kinds=KINDS, seed=0):
    rng = random.Random(seed)
    tensors = []
    shards = []
    for index, numel in enumerate(sizes):
        values = tuple(rng.uniform(-1.0, 1.0) for _ in range(numel))
        tensor = CheckpointTensor(
            f"layer{index}.weight", numel, values=values)
        tensors.append(tensor)
        for kind in kinds:
            for rank, start, end in reshard_plan(tensor, world):
                shard = CheckpointShard(
                    f"{tensor.name}:{kind}:rank{rank}", rank,
                    tensor.name, start, end, state_kind=kind,
                    values=values[start:end]
                    if kind == "parameter" else None)
                shards.append(replace(
                    shard,
                    recorded_bytes=expected_shard_bytes(shard)))
    return tensors, shards


def audit(tensors, shards, **overrides):
    kwargs = dict(
        world_size=WORLD,
        required_state_kinds=("exp_avg", "exp_avg_sq"))
    kwargs.update(overrides)
    return audit_checkpoint_shards("run", tensors, shards, **kwargs)


def find(shards, tensor, kind, rank):
    return next(s for s in shards if s.tensor == tensor
                and s.state_kind == kind and s.rank == rank)


class CleanPartitionTest(unittest.TestCase):
    def test_clean_checkpoint_reads_sound(self):
        tensors, shards = build()
        summary = audit(tensors, shards, claimed_complete=True)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.gap_elements, 0)
        self.assertEqual(summary.overlap_elements, 0)
        self.assertEqual(summary.covered_elements,
                         summary.total_elements)
        self.assertEqual(summary.reconstruction_mismatches, 0)

    def test_claimed_total_bytes_matching_reads_sound(self):
        tensors, shards = build()
        total = sum(expected_shard_bytes(s) for s in shards)
        summary = audit(tensors, shards, claimed_total_bytes=total)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.stored_bytes, total)

    def test_balance_ratio_near_one_for_balanced_plan(self):
        tensors, shards = build()
        summary = audit(tensors, shards, max_balance_ratio=1.5)
        self.assertEqual(summary.verdict, "sound")
        self.assertLess(summary.balance_ratio, 1.01)
        self.assertEqual(len(summary.rank_stored_elements), WORLD)

    def test_padding_within_bound_reads_sound(self):
        tensors, shards = build()
        padded = [replace(s, padded_elements=2, recorded_bytes=None)
                  if s.rank == WORLD - 1 else s for s in shards]
        summary = audit(tensors, padded, max_padding_fraction=0.05)
        self.assertEqual(summary.verdict, "sound")
        self.assertGreater(summary.padding_fraction, 0.0)
        self.assertLess(summary.padding_fraction, 0.05)

    def test_reshard_to_other_world_sizes_reads_sound(self):
        for world in (1, 2, 3, 8, 16):
            tensors, shards = build(world=world)
            summary = audit(tensors, shards, world_size=world)
            self.assertEqual(summary.verdict, "sound", world)

    def test_markdown_and_dict_render(self):
        tensors, shards = build()
        summary = audit(tensors, shards)
        text = checkpoint_shard_markdown(summary)
        self.assertIn("sound", text)
        self.assertEqual(summary.to_dict()["verdict"], "sound")


class CoverageFaultTest(unittest.TestCase):
    def test_missing_shard_leaves_gap(self):
        tensors, shards = build()
        dropped = find(shards, "layer0.weight", "parameter", 2)
        summary = audit(tensors,
                        [s for s in shards if s is not dropped])
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.gap_elements, dropped.elements)

    def test_stale_shard_gaps_and_overlaps(self):
        tensors, shards = build()
        target = find(shards, "layer0.weight", "parameter", 2)
        neighbour = find(shards, "layer0.weight", "parameter", 1)
        stale = [replace(s, start=neighbour.start,
                         end=neighbour.end, values=neighbour.values)
                 if s is target else s for s in shards]
        summary = audit(tensors, stale, claimed_complete=True)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.gap_elements, target.elements)
        self.assertEqual(summary.overlap_elements, target.elements)

    def test_off_by_one_boundary_faults(self):
        tensors, shards = build()
        target = find(shards, "layer1.weight", "parameter", 1)
        shifted = [replace(s, start=s.start + 1,
                           values=s.values[1:])
                   if s is target else s for s in shards]
        summary = audit(tensors, shifted)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.gap_elements, 1)

    def test_slice_past_tensor_end_is_fault(self):
        tensors, shards = build()
        last = find(shards, "layer3.weight", "parameter", 3)
        padded = [replace(s, end=s.end + 3,
                          values=s.values + (0.0, 0.0, 0.0),
                          recorded_bytes=None)
                  if s is last else s for s in shards]
        summary = audit(tensors, padded)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(any("past its" in r for r in summary.reasons))

    def test_unknown_tensor_is_fault(self):
        tensors, shards = build()
        extra = CheckpointShard("extra", 0, "ghost.weight", 0, 10)
        summary = audit(tensors, shards + [extra])
        self.assertEqual(summary.verdict, "unsound")

    def test_duplicate_shard_id_is_fault(self):
        tensors, shards = build()
        summary = audit(tensors, shards + [shards[0]])
        self.assertEqual(summary.verdict, "unsound")

    def test_rank_outside_world_is_fault(self):
        tensors, shards = build()
        moved = [replace(s, rank=WORLD) if s is shards[0] else s
                 for s in shards]
        summary = audit(tensors, moved)
        self.assertEqual(summary.verdict, "unsound")

    def test_duplicate_manifest_tensor_is_fault(self):
        tensors, shards = build()
        summary = audit(tensors + [tensors[0]], shards)
        self.assertEqual(summary.verdict, "unsound")

    def test_claimed_complete_with_gap_is_fault(self):
        tensors, shards = build()
        dropped = find(shards, "layer5.weight", "parameter", 0)
        summary = audit(tensors,
                        [s for s in shards if s is not dropped],
                        claimed_complete=True)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(any("completeness claimed" in r
                            for r in summary.reasons))


class AccountingFaultTest(unittest.TestCase):
    def test_dtype_mismatch_is_fault(self):
        tensors, shards = build()
        wrong = [replace(s, dtype="float16", recorded_bytes=None)
                 if s is shards[0] else s for s in shards]
        summary = audit(tensors, wrong)
        self.assertEqual(summary.verdict, "unsound")

    def test_recorded_bytes_mismatch_is_fault(self):
        tensors, shards = build()
        wrong = [replace(s, recorded_bytes=s.recorded_bytes + 4)
                 if s is shards[0] else s for s in shards]
        summary = audit(tensors, wrong)
        self.assertEqual(summary.verdict, "unsound")

    def test_total_bytes_underclaimed_is_fault(self):
        tensors, shards = build()
        parameter_bytes = sum(expected_shard_bytes(s) for s in shards
                              if s.state_kind == "parameter")
        summary = audit(tensors, shards,
                        claimed_total_bytes=parameter_bytes)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.stored_bytes, parameter_bytes)

    def test_padding_bound_breach_is_fault(self):
        tensors, shards = build()
        padded = [replace(s, padded_elements=s.elements,
                          recorded_bytes=None) for s in shards]
        summary = audit(tensors, padded, max_padding_fraction=0.1)
        self.assertEqual(summary.verdict, "unsound")
        self.assertAlmostEqual(summary.padding_fraction, 0.5)

    def test_balance_bound_breach_is_fault(self):
        tensors, shards = build()
        moved = [replace(s, rank=0) if s.rank == 3 else s
                 for s in shards]
        summary = audit(tensors, moved, max_balance_ratio=1.5)
        self.assertEqual(summary.verdict, "unsound")

    def test_empty_rank_balance_is_unbounded(self):
        tensors, shards = build()
        moved = [replace(s, rank=0) if s.rank == 3 else s
                 for s in shards]
        summary = audit(tensors, moved)
        self.assertEqual(summary.balance_ratio, float("inf"))


class OptimiserStateTest(unittest.TestCase):
    def test_missing_moment_kind_is_fault(self):
        tensors, shards = build()
        kept = [s for s in shards
                if not (s.state_kind == "exp_avg_sq"
                        and s.tensor == "layer1.weight")]
        summary = audit(tensors, kept, claimed_complete=True)
        self.assertEqual(summary.verdict, "unsound")
        self.assertIn("layer1.weight:exp_avg_sq",
                      summary.missing_state_kinds)

    def test_partial_moment_coverage_is_fault(self):
        tensors, shards = build()
        dropped = find(shards, "layer2.weight", "exp_avg", 1)
        summary = audit(tensors,
                        [s for s in shards if s is not dropped])
        self.assertEqual(summary.verdict, "unsound")
        self.assertIn("layer2.weight:exp_avg",
                      summary.missing_state_kinds)

    def test_complete_claim_without_declared_state_is_unknown(self):
        tensors, shards = build()
        summary = audit(tensors, shards, required_state_kinds=None,
                        claimed_complete=True)
        self.assertEqual(summary.verdict, "unknown")

    def test_no_state_requirement_no_claim_reads_sound(self):
        tensors, shards = build(kinds=("parameter",))
        summary = audit(tensors, shards, required_state_kinds=None)
        self.assertEqual(summary.verdict, "sound")


class ReconstructionTest(unittest.TestCase):
    def test_shifted_values_are_fault(self):
        tensors, shards = build()
        target = find(shards, "layer2.weight", "parameter", 0)
        shifted = [replace(s, values=tuple(v + 1.0 for v in s.values))
                   if s is target else s for s in shards]
        summary = audit(tensors, shifted)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.reconstruction_mismatches,
                         target.elements)
        self.assertAlmostEqual(summary.max_reconstruction_error, 1.0)

    def test_tolerance_absorbs_small_errors(self):
        tensors, shards = build()
        target = find(shards, "layer2.weight", "parameter", 0)
        nudged = [replace(s, values=tuple(v + 1e-6 for v in s.values))
                  if s is target else s for s in shards]
        summary = audit(
            tensors, nudged,
            thresholds=CheckpointShardThresholds(
                value_tolerance=1e-5))
        self.assertEqual(summary.verdict, "sound")

    def test_require_reconstruction_without_values_is_unknown(self):
        tensors, shards = build()
        bare_tensors = [replace(t, values=None) for t in tensors]
        bare_shards = [replace(s, values=None) for s in shards]
        summary = audit(
            bare_tensors, bare_shards,
            thresholds=CheckpointShardThresholds(
                require_reconstruction=True))
        self.assertEqual(summary.verdict, "unknown")

    def test_reconstruct_values_orders_by_range(self):
        tensors, shards = build()
        parts = [s for s in shards
                 if s.tensor == "layer0.weight"
                 and s.state_kind == "parameter"]
        rebuilt = reconstruct_values(list(reversed(parts)))
        self.assertEqual(rebuilt, tensors[0].values)


class ThinEvidenceTest(unittest.TestCase):
    def test_few_tensors_read_unknown(self):
        tensors, shards = build()
        names = {t.name for t in tensors[:3]}
        summary = audit(tensors[:3],
                        [s for s in shards if s.tensor in names])
        self.assertEqual(summary.verdict, "unknown")

    def test_undeclared_world_size_reads_unknown(self):
        tensors, shards = build()
        summary = audit(tensors, shards, world_size=None)
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.balance_ratio)

    def test_fault_on_thin_evidence_still_unsound(self):
        tensors, shards = build()
        names = {t.name for t in tensors[:2]}
        kept = [s for s in shards if s.tensor in names]
        summary = audit(tensors[:2], kept[1:])
        self.assertEqual(summary.verdict, "unsound")

    def test_floor_helper(self):
        self.assertEqual(tensors_needed_for_floor(), 4)
        self.assertEqual(
            tensors_needed_for_floor(
                CheckpointShardThresholds(min_tensors=9)), 9)


class RangeHelperTest(unittest.TestCase):
    def test_coverage_gaps(self):
        self.assertEqual(coverage_gaps([(0, 4), (6, 10)], 10),
                         [(4, 6)])
        self.assertEqual(coverage_gaps([(0, 10)], 10), [])
        self.assertEqual(coverage_gaps([], 5), [(0, 5)])
        self.assertEqual(coverage_gaps([(8, 20)], 10), [(0, 8)])

    def test_overlap_elements_counted_once(self):
        self.assertEqual(
            slices_overlap_elements([(0, 6), (4, 10)], 10), 2)
        self.assertEqual(
            slices_overlap_elements([(0, 6), (4, 10), (5, 7)], 10), 3)
        self.assertEqual(
            slices_overlap_elements([(0, 5), (5, 10)], 10), 0)

    def test_reshard_plan_partitions_exactly(self):
        tensor = CheckpointTensor("w", 257)
        for world in (1, 2, 3, 4, 8, 300):
            plan = reshard_plan(tensor, world)
            self.assertEqual(len(plan), world)
            self.assertEqual(
                coverage_gaps([(s, e) for _, s, e in plan], 257), [])
            self.assertEqual(
                slices_overlap_elements(
                    [(s, e) for _, s, e in plan], 257), 0)
            sizes = [e - s for _, s, e in plan]
            self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_expected_bytes_unknown_dtype_is_none(self):
        shard = CheckpointShard("s", 0, "w", 0, 10, dtype="float8")
        self.assertIsNone(expected_shard_bytes(shard))
        known = CheckpointShard("s", 0, "w", 0, 10,
                                padded_elements=2)
        self.assertEqual(expected_shard_bytes(known), 48)


class ValidationTest(unittest.TestCase):
    def test_bad_tensor_rejected(self):
        with self.assertRaises(ValueError):
            CheckpointTensor("w", 0)
        with self.assertRaises(ValueError):
            CheckpointTensor("w", 4, values=(1.0, 2.0))

    def test_bad_shard_rejected(self):
        with self.assertRaises(ValueError):
            CheckpointShard("s", 0, "w", 5, 4)
        with self.assertRaises(ValueError):
            CheckpointShard("s", 0, "w", 0, 4, state_kind="grad")
        with self.assertRaises(ValueError):
            CheckpointShard("s", 0, "w", 0, 4, values=(1.0,))

    def test_bad_audit_arguments_rejected(self):
        tensors, shards = build()
        with self.assertRaises(ValueError):
            audit_checkpoint_shards("run", [], shards)
        with self.assertRaises(ValueError):
            audit(tensors, shards, world_size=0)
        with self.assertRaises(ValueError):
            audit(tensors, shards,
                  required_state_kinds=("parameter",))
        with self.assertRaises(ValueError):
            audit(tensors, shards, max_padding_fraction=-0.1)


class SeededSweepTest(unittest.TestCase):
    """Twelve fault families across ten seeds, plus clean sets."""

    def _faulty(self, family, seed):
        rng = random.Random(1000 + seed)
        sizes = [rng.randrange(50, 3000) for _ in range(12)]
        tensors, shards = build(sizes=sizes, seed=seed)
        overrides = {}
        if family == "gap":
            dropped = rng.choice(
                [s for s in shards if s.state_kind == "parameter"])
            shards = [s for s in shards if s is not dropped]
        elif family == "overlap":
            target = rng.choice(
                [s for s in shards if s.state_kind == "parameter"
                 and s.rank > 0])
            shards = [replace(s, start=max(0, s.start - 5),
                              values=(0.0,) * 5 + s.values)
                      if s is target else s for s in shards]
        elif family == "past_end":
            target = rng.choice(
                [s for s in shards if s.state_kind == "parameter"])
            tensor = next(t for t in tensors
                          if t.name == target.tensor)
            shards = [replace(s, end=tensor.numel + 7,
                              values=s.values + (0.0,) * (
                                  tensor.numel + 7 - s.end),
                              recorded_bytes=None)
                      if s is target else s for s in shards]
        elif family == "missing_moment":
            name = rng.choice(tensors).name
            shards = [s for s in shards
                      if not (s.state_kind == "exp_avg"
                              and s.tensor == name)]
        elif family == "bytes_claim":
            overrides["claimed_total_bytes"] = sum(
                expected_shard_bytes(s) for s in shards) // 3
        elif family == "recorded_bytes":
            target = rng.choice(shards)
            shards = [replace(s, recorded_bytes=s.recorded_bytes + 8)
                      if s is target else s for s in shards]
        elif family == "dtype":
            target = rng.choice(shards)
            shards = [replace(s, dtype="bfloat16",
                              recorded_bytes=None)
                      if s is target else s for s in shards]
        elif family == "shifted_values":
            target = rng.choice(
                [s for s in shards if s.state_kind == "parameter"])
            shards = [replace(s, values=tuple(v + 2.0
                                              for v in s.values))
                      if s is target else s for s in shards]
        elif family == "padding_bound":
            shards = [replace(s, padded_elements=s.elements,
                              recorded_bytes=None) for s in shards]
            overrides["max_padding_fraction"] = 0.1
        elif family == "balance_bound":
            shards = [replace(s, rank=0) if s.rank == WORLD - 1
                      else s for s in shards]
            overrides["max_balance_ratio"] = 1.5
        elif family == "duplicate_id":
            shards = shards + [rng.choice(shards)]
        elif family == "rank_outside":
            target = rng.choice(shards)
            shards = [replace(s, rank=WORLD + 1) if s is target
                      else s for s in shards]
        else:  # pragma: no cover
            raise AssertionError(family)
        return audit(tensors, shards, **overrides)

    def test_seeded_fault_sweep(self):
        families = (
            "gap", "overlap", "past_end", "missing_moment",
            "bytes_claim", "recorded_bytes", "dtype",
            "shifted_values", "padding_bound", "balance_bound",
            "duplicate_id", "rank_outside")
        detected = 0
        total = 0
        for family in families:
            for seed in range(10):
                total += 1
                if self._faulty(family, seed).verdict == "unsound":
                    detected += 1
        self.assertEqual(detected, total)
        self.assertEqual(total, 120)

    def test_clean_sweep_no_false_positives(self):
        for seed in range(10):
            rng = random.Random(5000 + seed)
            sizes = [rng.randrange(50, 3000) for _ in range(12)]
            tensors, shards = build(sizes=sizes, seed=seed)
            summary = audit(tensors, shards, claimed_complete=True)
            self.assertEqual(summary.verdict, "sound", seed)


if __name__ == "__main__":
    unittest.main()
