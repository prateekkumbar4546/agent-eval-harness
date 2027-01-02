import math
import random
import unittest

from agent_eval import (
    LoraMerge,
    LoraModule,
    LoraThresholds,
    adapter_parameter_count,
    audit_lora_merge,
    delta_matrix,
    expected_merged,
    lora_markdown,
    lora_scaling,
    matrix_rank,
    modules_needed_for_floor,
)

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


def build(seed=0, scale=SCALE, rank=RANK, drop=None, double=False,
          sign=1.0, move_untouched=False, swap=False,
          full_rank_delta=False, zero_adapter=False, names=None,
          probe_rows=PROBE_ROWS, probe_cols=PROBE_COLS,
          recorded_alpha=ALPHA):
    rng = random.Random(seed)
    modules = []
    records = []
    for name, rows, cols in TARGETED:
        if names is not None and name not in names:
            continue
        modules.append(LoraModule(name, rows, cols, targeted=True))
        base = tuple(
            tuple(rng.gauss(0.0, 0.05) for _ in range(probe_cols))
            for _ in range(probe_rows))
        lora_a = tuple(
            tuple(rng.gauss(0.0, 0.03) for _ in range(probe_cols))
            for _ in range(rank))
        lora_b = tuple(
            tuple(0.0 if zero_adapter else rng.gauss(0.0, 0.04)
                  for _ in range(rank))
            for _ in range(probe_rows))
        merged = []
        for i in range(probe_rows):
            row = []
            for j in range(probe_cols):
                if full_rank_delta:
                    change = rng.gauss(0.0, 0.02) \
                        + (0.05 if i == j else 0.0)
                else:
                    change = sign * scale * sum(
                        lora_b[i][k] * lora_a[k][j]
                        for k in range(rank))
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
                                 recorded_alpha=recorded_alpha))
    if names is None:
        for offset, (name, rows, cols) in enumerate(UNTOUCHED):
            modules.append(LoraModule(name, rows, cols,
                                      targeted=False))
            base = tuple((0.5 + 0.01 * i + 0.1 * offset,)
                         for i in range(probe_rows))
            merged = tuple(
                (value[0] + (0.02 if move_untouched else 0.0),)
                for value in base)
            records.append(LoraMerge(name, base, merged))
    return modules, records


def audit(modules, records, **overrides):
    kwargs = dict(rank=RANK, alpha=ALPHA,
                  scaling_mode="alpha_over_r",
                  claimed_targeted_modules=len(TARGETED),
                  claimed_trainable_parameters=3200)
    kwargs.update(overrides)
    return audit_lora_merge("run", modules, records, **kwargs)


class HelperTests(unittest.TestCase):
    def test_scaling_modes(self):
        self.assertEqual(lora_scaling(8.0, 4, "alpha_over_r"), 2.0)
        self.assertEqual(
            lora_scaling(8.0, 4, "alpha_over_sqrt_r"), 4.0)
        self.assertEqual(lora_scaling(8.0, 4, "unit"), 1.0)
        self.assertEqual(lora_scaling(8.0, 4), 2.0)

    def test_scaling_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            lora_scaling(8.0, 4, "alpha_squared")
        with self.assertRaises(ValueError):
            lora_scaling(-1.0, 4)
        with self.assertRaises(ValueError):
            lora_scaling(8.0, 0)
        with self.assertRaises(ValueError):
            lora_scaling(float("nan"), 4)

    def test_adapter_parameter_count(self):
        self.assertEqual(adapter_parameter_count(64, 64, 4), 512)
        self.assertEqual(adapter_parameter_count(128, 64, 4), 768)
        with self.assertRaises(ValueError):
            adapter_parameter_count(64, 64, 0)

    def test_expected_merged_by_hand(self):
        base = ((1.0, 2.0), (3.0, 4.0))
        lora_a = ((0.5, -1.0),)
        lora_b = ((2.0,), (-1.0,))
        self.assertEqual(
            expected_merged(base, lora_a, lora_b, 2.0),
            ((3.0, -2.0), (2.0, 6.0)))

    def test_expected_merged_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            expected_merged(((1.0, 2.0),), ((1.0,),), ((1.0,),), 1.0)

    def test_delta_matrix(self):
        self.assertEqual(
            delta_matrix(((1.0, 2.0),), ((1.5, 1.0),)),
            ((0.5, -1.0),))
        with self.assertRaises(ValueError):
            delta_matrix(((1.0,),), ((1.0, 2.0),))

    def test_matrix_rank(self):
        self.assertEqual(matrix_rank(((0.0, 0.0), (0.0, 0.0))), 0)
        self.assertEqual(
            matrix_rank(((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))), 2)
        self.assertEqual(
            matrix_rank(((1.0, 2.0), (2.0, 4.0), (3.0, 6.0))), 1)
        identity = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(6))
            for i in range(6))
        self.assertEqual(matrix_rank(identity), 6)

    def test_matrix_rank_tolerance(self):
        near = ((1.0, 0.0), (0.0, 1e-12))
        self.assertEqual(matrix_rank(near), 1)
        self.assertEqual(matrix_rank(near, rank_tolerance=0.0), 2)

    def test_modules_needed_for_floor(self):
        self.assertEqual(modules_needed_for_floor(), 4)
        self.assertEqual(
            modules_needed_for_floor(
                LoraThresholds(min_targeted_modules=9)), 9)


class ValidationTests(unittest.TestCase):
    def test_module_validation(self):
        with self.assertRaises(ValueError):
            LoraModule("", 64, 64)
        with self.assertRaises(ValueError):
            LoraModule("m", 0, 64)
        with self.assertRaises(ValueError):
            LoraModule("m", 64, 64, targeted="yes")

    def test_merge_record_validation(self):
        with self.assertRaises(ValueError):
            LoraMerge("m", ((1.0, 2.0), (3.0,)), ((1.0,),))
        with self.assertRaises(ValueError):
            LoraMerge("m", ((float("inf"),),), ((1.0,),))
        with self.assertRaises(ValueError):
            LoraMerge("m", ((1.0,),), ((1.0,),),
                      recorded_alpha=-2.0)
        with self.assertRaises(ValueError):
            LoraMerge("m", (), ((1.0,),))

    def test_threshold_validation(self):
        with self.assertRaises(ValueError):
            LoraThresholds(min_targeted_modules=0)
        with self.assertRaises(ValueError):
            LoraThresholds(value_tolerance=-1e-6)

    def test_audit_input_validation(self):
        modules, records = build()
        with self.assertRaises(ValueError):
            audit_lora_merge("run", [], records)
        with self.assertRaises(ValueError):
            audit_lora_merge("run", modules, ["not a record"])
        with self.assertRaises(ValueError):
            audit(modules, records, scaling_mode="bogus")
        with self.assertRaises(ValueError):
            audit(modules, records, rank=0)
        with self.assertRaises(ValueError):
            audit(modules, records, alpha=-1.0)


class CleanRecordTests(unittest.TestCase):
    def test_clean_records_read_sound(self):
        modules, records = build()
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.module_count, 8)
        self.assertEqual(summary.targeted_count, 6)
        self.assertEqual(summary.record_count, 8)
        self.assertEqual(summary.scale, 2.0)
        self.assertEqual(summary.trainable_parameters, 3200)
        self.assertEqual(summary.mismatched_modules, 0)
        self.assertEqual(summary.mismatched_elements, 0)
        self.assertEqual(summary.max_merge_error, 0.0)
        self.assertEqual(summary.max_delta_rank, RANK)
        self.assertGreater(summary.mean_abs_delta, 0.0)
        self.assertGreater(summary.relative_delta_norm, 0.0)

    def test_summary_dict_and_markdown(self):
        modules, records = build()
        summary = audit(modules, records)
        payload = summary.to_dict()
        self.assertEqual(payload["verdict"], "sound")
        self.assertEqual(payload["trainable_parameters"], 3200)
        text = lora_markdown(summary)
        self.assertIn("Verdict: **sound**", text)
        self.assertIn("3200", text)
        with self.assertRaises(ValueError):
            lora_markdown("not a summary")

    def test_rslora_declared_reads_sound(self):
        modules, records = build(scale=ALPHA / math.sqrt(RANK))
        summary = audit(modules, records,
                        scaling_mode="alpha_over_sqrt_r")
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.scale, 4.0)

    def test_unit_scaling_declared_reads_sound(self):
        modules, records = build(scale=1.0)
        summary = audit(modules, records, scaling_mode="unit")
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.scale, 1.0)

    def test_recorded_alpha_everywhere_needs_no_declared_alpha(self):
        modules, records = build()
        summary = audit(modules, records, alpha=None)
        self.assertEqual(summary.verdict, "sound")

    def test_rank_one_mode_undeclared_reads_sound(self):
        modules, records = build(scale=ALPHA, rank=1)
        summary = audit(
            modules, records, rank=1, scaling_mode=None,
            claimed_trainable_parameters=800)
        self.assertEqual(summary.verdict, "sound")

    def test_perturbation_inside_tolerance_reads_sound(self):
        modules, records = build()
        first = records[0]
        merged = tuple(
            tuple(value + 5e-7 for value in row)
            for row in first.merged)
        records[0] = LoraMerge(first.module, first.base, merged,
                               lora_a=first.lora_a,
                               lora_b=first.lora_b,
                               recorded_alpha=first.recorded_alpha)
        self.assertEqual(audit(modules, records).verdict, "sound")


class FaultTests(unittest.TestCase):
    def test_rslora_under_alpha_over_r_claim(self):
        modules, records = build(scale=ALPHA / math.sqrt(RANK))
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_modules, 6)
        self.assertEqual(summary.mismatched_elements, 480)

    def test_alpha_dropped(self):
        modules, records = build(scale=1.0)
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_modules, 6)

    def test_merged_twice(self):
        modules, records = build(double=True)
        self.assertEqual(audit(modules, records).verdict, "unsound")

    def test_sign_flipped_delta(self):
        modules, records = build(sign=-1.0)
        self.assertEqual(audit(modules, records).verdict, "unsound")

    def test_adapter_dropped_on_one_module(self):
        modules, records = build(drop="layer0.v_proj")
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_modules, 1)
        self.assertEqual(summary.mismatched_elements, 80)

    def test_untouched_modules_moved(self):
        modules, records = build(move_untouched=True)
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_modules, 2)
        self.assertEqual(summary.mismatched_elements, 16)

    def test_adapter_on_untouched_module(self):
        modules, records = build()
        norm = records[-2]
        records[-2] = LoraMerge(
            norm.module, norm.base, norm.merged,
            lora_a=((0.01,),) * RANK,
            lora_b=tuple((0.01,) * RANK
                         for _ in range(PROBE_ROWS)))
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(any("outside the target set" in reason
                            for reason in summary.reasons))

    def test_swapped_a_and_b(self):
        modules, records = build(swap=True)
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(any("swapped" in reason
                            for reason in summary.reasons))

    def test_full_rank_delta_breaks_rank_bound(self):
        modules, records = build(full_rank_delta=True)
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.max_delta_rank, PROBE_ROWS)
        self.assertTrue(any("probe rank" in reason
                            for reason in summary.reasons))

    def test_wrong_recorded_alpha(self):
        modules, records = build(recorded_alpha=16.0)
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(any("per module override" in reason
                            for reason in summary.reasons))

    def test_missing_record(self):
        modules, records = build()
        summary = audit(modules, records[:-1])
        self.assertEqual(summary.verdict, "unsound")

    def test_duplicate_record(self):
        modules, records = build()
        summary = audit(modules, records + [records[0]])
        self.assertEqual(summary.verdict, "unsound")

    def test_record_outside_manifest(self):
        modules, records = build()
        stray = LoraMerge("layer9.q_proj", ((0.1,),), ((0.1,),))
        summary = audit(modules, records + [stray])
        self.assertEqual(summary.verdict, "unsound")

    def test_duplicate_manifest_module(self):
        modules, records = build()
        summary = audit(modules + [modules[0]], records)
        self.assertEqual(summary.verdict, "unsound")

    def test_targeted_module_without_adapter(self):
        modules, records = build()
        first = records[0]
        records[0] = LoraMerge(first.module, first.base,
                               first.merged,
                               recorded_alpha=ALPHA)
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(any("dropped on merge" in reason
                            for reason in summary.reasons))

    def test_adapter_rank_mismatch(self):
        modules, records = build(scale=ALPHA / 8, rank=8)
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(any("adapter carries rank 8" in reason
                            for reason in summary.reasons))

    def test_probe_block_past_declared_weight(self):
        modules, records = build()
        modules[1] = LoraModule("layer0.k_proj", 4, 64)
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")

    def test_merged_shape_changed(self):
        modules, records = build()
        first = records[0]
        records[0] = LoraMerge(first.module, first.base,
                               first.merged[:-1],
                               lora_a=first.lora_a,
                               lora_b=first.lora_b,
                               recorded_alpha=ALPHA)
        self.assertEqual(audit(modules, records).verdict, "unsound")

    def test_inner_dimensions_disagree(self):
        modules, records = build()
        first = records[0]
        records[0] = LoraMerge(
            first.module, first.base, first.merged,
            lora_a=first.lora_a,
            lora_b=tuple(row + (0.01,) for row in first.lora_b),
            recorded_alpha=ALPHA)
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(any("inner dimensions" in reason
                            for reason in summary.reasons))

    def test_trainable_claim_mismatch(self):
        modules, records = build()
        summary = audit(modules, records,
                        claimed_trainable_parameters=1600)
        self.assertEqual(summary.verdict, "unsound")

    def test_targeted_count_claim_mismatch(self):
        modules, records = build()
        summary = audit(modules, records,
                        claimed_targeted_modules=4)
        self.assertEqual(summary.verdict, "unsound")

    def test_delta_bounds(self):
        modules, records = build()
        clean = audit(modules, records)
        within = audit(
            modules, records,
            max_mean_abs_delta=clean.mean_abs_delta * 2,
            max_relative_delta_norm=clean.relative_delta_norm * 2)
        self.assertEqual(within.verdict, "sound")
        over_mean = audit(
            modules, records,
            max_mean_abs_delta=clean.mean_abs_delta / 2)
        self.assertEqual(over_mean.verdict, "unsound")
        over_relative = audit(
            modules, records,
            max_relative_delta_norm=clean.relative_delta_norm / 2)
        self.assertEqual(over_relative.verdict, "unsound")

    def test_perturbation_past_tolerance(self):
        modules, records = build()
        first = records[0]
        merged = tuple(
            tuple(value + 5e-6 for value in row)
            for row in first.merged)
        records[0] = LoraMerge(first.module, first.base, merged,
                               lora_a=first.lora_a,
                               lora_b=first.lora_b,
                               recorded_alpha=first.recorded_alpha)
        self.assertEqual(audit(modules, records).verdict, "unsound")

    def test_fault_reads_unsound_below_floor(self):
        names = {entry[0] for entry in TARGETED[:3]}
        modules, records = build(double=True, names=names)
        summary = audit(modules, records,
                        claimed_targeted_modules=3,
                        claimed_trainable_parameters=1280)
        self.assertEqual(summary.verdict, "unsound")


class UnknownTests(unittest.TestCase):
    def test_thin_manifest_reads_unknown(self):
        names = {entry[0] for entry in TARGETED[:3]}
        modules, records = build(names=names)
        summary = audit(modules, records,
                        claimed_targeted_modules=3,
                        claimed_trainable_parameters=1280)
        self.assertEqual(summary.verdict, "unknown")

    def test_thin_probe_reads_unknown(self):
        modules, records = build(probe_rows=2, probe_cols=4)
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unknown")
        self.assertTrue(any("probe blocks below the floor" in reason
                            for reason in summary.reasons))

    def test_undeclared_recipe_reads_unknown(self):
        modules, records = build()
        summary = audit_lora_merge("run", modules, records)
        self.assertEqual(summary.verdict, "unknown")

    def test_undeclared_rank_reads_unknown(self):
        modules, records = build()
        summary = audit(modules, records, rank=None,
                        claimed_trainable_parameters=None)
        self.assertEqual(summary.verdict, "unknown")

    def test_undeclared_alpha_without_records_reads_unknown(self):
        modules, records = build(recorded_alpha=None)
        summary = audit(modules, records, alpha=None)
        self.assertEqual(summary.verdict, "unknown")

    def test_undeclared_mode_reads_unknown(self):
        modules, records = build()
        summary = audit(modules, records, scaling_mode=None)
        self.assertEqual(summary.verdict, "unknown")

    def test_zero_delta_reads_unknown(self):
        modules, records = build(zero_adapter=True)
        summary = audit(modules, records)
        self.assertEqual(summary.verdict, "unknown")
        self.assertTrue(any("moved nothing" in reason
                            for reason in summary.reasons))

    def test_trainable_claim_without_rank_reads_unknown(self):
        modules, records = build()
        summary = audit(modules, records, rank=None)
        self.assertEqual(summary.verdict, "unknown")


class SeededSweepTests(unittest.TestCase):
    def test_seeded_fault_families(self):
        families = {
            "rslora_scale": lambda seed: build(
                seed=seed, scale=ALPHA / math.sqrt(RANK)),
            "unit_scale": lambda seed: build(seed=seed, scale=1.0),
            "double_merge": lambda seed: build(seed=seed,
                                               double=True),
            "sign_flip": lambda seed: build(seed=seed, sign=-1.0),
            "dropped_module": lambda seed: build(
                seed=seed, drop="layer0.v_proj"),
            "untouched_moved": lambda seed: build(
                seed=seed, move_untouched=True),
            "swapped_ab": lambda seed: build(seed=seed, swap=True),
            "full_rank_delta": lambda seed: build(
                seed=seed, full_rank_delta=True),
            "wrong_recorded_alpha": lambda seed: build(
                seed=seed, recorded_alpha=16.0),
            "missing_record": lambda seed: (
                build(seed=seed)[0], build(seed=seed)[1][:-1]),
            "duplicate_record": lambda seed: (
                build(seed=seed)[0],
                build(seed=seed)[1] + [build(seed=seed)[1][0]]),
            "rank_mismatch": lambda seed: build(
                seed=seed, scale=ALPHA / 8, rank=8),
        }
        detected = 0
        for make in families.values():
            for seed in range(10):
                modules, records = make(seed)
                if audit(modules, records).verdict == "unsound":
                    detected += 1
        self.assertEqual(detected, 120)

    def test_seeded_clean_records_have_no_false_positives(self):
        false_positives = 0
        for seed in range(10):
            modules, records = build(seed=100 + seed)
            if audit(modules, records).verdict != "sound":
                false_positives += 1
        self.assertEqual(false_positives, 0)


if __name__ == "__main__":
    unittest.main()
