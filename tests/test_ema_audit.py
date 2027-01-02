import math
import random
import unittest
from dataclasses import replace

from agent_eval import (
    EmaSwap,
    EmaTensor,
    EmaThresholds,
    EmaUpdate,
    audit_ema,
    debias_factor,
    effective_decay,
    effective_horizon,
    ema_markdown,
    ema_weights,
    expected_shadow,
    updates_needed_for_floor,
)

DECAY = 0.99
SCHEDULE = "warmup"
STEPS = 40
NAMES = [f"layer{index}.weight" for index in range(6)]


def build(decay=DECAY, schedule=SCHEDULE, steps=STEPS, seed=0,
          init_kind="copy", names=NAMES, update_every=1):
    rng = random.Random(seed)
    tensors = []
    updates = []
    for index, name in enumerate(names):
        initial = tuple(rng.uniform(-1.0, 1.0) for _ in range(8))
        tensors.append(EmaTensor(name, 4096,
                                 initial_values=initial))
        shadow = list(initial) if init_kind == "copy" \
            else [0.0] * len(initial)
        for count in range(1, steps + 1):
            step = count * update_every
            online = tuple(
                value + 0.02 * math.sin(step / 5.0 + j)
                + 0.001 * step
                for j, value in enumerate(initial))
            applied = effective_decay(decay, schedule, count)
            shadow = [applied * old + (1.0 - applied) * new
                      for old, new in zip(shadow, online)]
            updates.append(EmaUpdate(
                step, name, online, tuple(shadow),
                recorded_decay=applied))
    return tensors, updates


def audit(tensors, updates, **overrides):
    kwargs = dict(decay=DECAY, schedule=SCHEDULE, init_kind="copy")
    kwargs.update(overrides)
    return audit_ema("run", tensors, updates, **kwargs)


def last_update(updates, name=NAMES[0]):
    return max((u for u in updates if u.tensor == name),
               key=lambda u: u.step)


class CleanEmaTest(unittest.TestCase):
    def test_clean_warmup_copy_reads_sound(self):
        tensors, updates = build()
        summary = audit(tensors, updates,
                        claimed_update_count=STEPS,
                        claimed_horizon=100.0)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.mismatched_updates, 0)
        self.assertEqual(summary.distinct_steps, STEPS)
        self.assertAlmostEqual(summary.horizon, 100.0, places=6)

    def test_clean_constant_zero_init_with_debias_reads_sound(self):
        tensors, updates = build(decay=0.9, schedule="constant",
                                 init_kind="zero")
        debiased = []
        for update in updates:
            factor = debias_factor([0.9] * update.step, "zero")
            debiased.append(replace(
                update,
                recorded_debiased=tuple(
                    value / factor
                    for value in update.recorded_shadow)))
        summary = audit(tensors, debiased, decay=0.9,
                        schedule="constant", init_kind="zero")
        self.assertEqual(summary.verdict, "sound")

    def test_clean_cadence_every_four_reads_sound(self):
        tensors, updates = build(update_every=4)
        summary = audit(tensors, updates, update_every=4,
                        claimed_update_count=STEPS)
        self.assertEqual(summary.verdict, "sound")

    def test_initial_weight_matches_applied_decays(self):
        tensors, updates = build()
        summary = audit(tensors, updates)
        decays = [effective_decay(DECAY, SCHEDULE, n)
                  for n in range(1, STEPS + 1)]
        initial_weight, _ = ema_weights(decays)
        self.assertAlmostEqual(summary.initial_weight,
                               initial_weight, places=12)

    def test_to_dict_and_markdown_render(self):
        tensors, updates = build()
        summary = audit(tensors, updates)
        data = summary.to_dict()
        self.assertEqual(data["verdict"], "sound")
        self.assertEqual(data["tensor_count"], 6)
        text = ema_markdown(summary)
        self.assertIn("EMA shadow audit: run", text)
        self.assertIn("sound", text)


class ShadowFaultTest(unittest.TestCase):
    def test_wrong_decay_run_reads_unsound(self):
        tensors, _ = build()
        _, wrong = build(decay=0.9, schedule="constant")
        summary = audit(tensors, wrong)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_updates, 240)

    def test_constant_run_under_warmup_claim_reads_unsound(self):
        tensors, _ = build()
        _, constant = build(schedule="constant")
        summary = audit(tensors, constant)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.mismatched_updates, 0)

    def test_recorded_decay_disagreeing_reads_unsound(self):
        tensors, updates = build()
        target = updates[0]
        updates = [replace(u, recorded_decay=0.5)
                   if u is target else u for u in updates]
        summary = audit(tensors, updates)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_updates, 0)

    def test_shifted_shadow_reads_unsound_with_hull_break(self):
        tensors, updates = build()
        target = last_update(updates)
        updates = [replace(
            u, recorded_shadow=tuple(
                v + 5.0 for v in u.recorded_shadow))
            if u is target else u for u in updates]
        summary = audit(tensors, updates)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_updates, 1)
        self.assertEqual(summary.hull_violations, 8)

    def test_stale_online_shadow_lags_and_reads_unsound(self):
        # Shadow updated from the previous online values, as when
        # the update runs before the optimiser step.
        tensors, updates = build()
        stale = []
        previous = {}
        for update in sorted(updates,
                             key=lambda u: (u.tensor, u.step)):
            online = previous.get(update.tensor,
                                  update.online_values)
            stale.append(replace(update, online_values=online))
            previous[update.tensor] = update.online_values
        summary = audit(tensors, stale)
        self.assertEqual(summary.verdict, "unsound")


class CadenceFaultTest(unittest.TestCase):
    def test_skipped_update_reads_unsound(self):
        tensors, updates = build()
        updates = [u for u in updates
                   if not (u.tensor == NAMES[0] and u.step == 20)]
        summary = audit(tensors, updates)
        self.assertEqual(summary.verdict, "unsound")

    def test_micro_step_updates_read_unsound(self):
        tensors, updates = build()
        summary = audit(tensors, updates, update_every=2)
        self.assertEqual(summary.verdict, "unsound")

    def test_duplicate_step_reads_unsound(self):
        tensors, updates = build()
        summary = audit(tensors, updates + [updates[0]])
        self.assertEqual(summary.verdict, "unsound")

    def test_manifest_tensor_without_updates_reads_unsound(self):
        tensors, updates = build()
        updates = [u for u in updates if u.tensor != NAMES[5]]
        summary = audit(tensors, updates)
        self.assertEqual(summary.verdict, "unsound")

    def test_unknown_tensor_update_reads_unsound(self):
        tensors, updates = build()
        updates = updates + [replace(updates[0], tensor="ghost")]
        summary = audit(tensors, updates)
        self.assertEqual(summary.verdict, "unsound")

    def test_claimed_update_count_wrong_reads_unsound(self):
        tensors, updates = build()
        summary = audit(tensors, updates,
                        claimed_update_count=STEPS * 6)
        self.assertEqual(summary.verdict, "unsound")


class ClaimFaultTest(unittest.TestCase):
    def test_horizon_overclaimed_reads_unsound(self):
        tensors, updates = build()
        summary = audit(tensors, updates, claimed_horizon=1000.0)
        self.assertEqual(summary.verdict, "unsound")

    def test_initial_weight_bound_reads_unsound(self):
        tensors, updates = build(decay=0.999, schedule="constant",
                                 steps=10)
        summary = audit(tensors, updates, decay=0.999,
                        schedule="constant",
                        max_initial_weight=0.5)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.initial_weight, 0.5)

    def test_final_gap_bound_reads_unsound(self):
        tensors, updates = build()
        summary = audit(tensors, updates, max_final_gap=1e-9)
        self.assertEqual(summary.verdict, "unsound")

    def test_debias_on_copy_init_reads_unsound(self):
        tensors, updates = build()
        debiased = []
        for update in updates:
            factor = 1.0 - DECAY ** update.step
            debiased.append(replace(
                update,
                recorded_debiased=tuple(
                    value / factor
                    for value in update.recorded_shadow)))
        summary = audit(tensors, debiased)
        self.assertEqual(summary.verdict, "unsound")

    def test_missing_debias_values_are_not_a_fault(self):
        tensors, updates = build(init_kind="zero")
        summary = audit(tensors, updates, init_kind="zero")
        self.assertEqual(summary.verdict, "sound")


class SwapFaultTest(unittest.TestCase):
    def _swap(self, updates, **overrides):
        last = last_update(updates)
        fields = dict(
            step=last.step, tensor=last.tensor,
            online_values=last.online_values,
            shadow_values=last.recorded_shadow,
            eval_values=last.recorded_shadow,
            restored_values=last.online_values)
        fields.update(overrides)
        return EmaSwap(**fields)

    def test_clean_swap_reads_sound(self):
        tensors, updates = build()
        summary = audit(tensors, updates,
                        swaps=[self._swap(updates)])
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.swap_faults, 0)

    def test_eval_on_online_under_ema_claim_reads_unsound(self):
        tensors, updates = build()
        last = last_update(updates)
        swap = self._swap(updates, eval_values=last.online_values)
        summary = audit(tensors, updates, swaps=[swap])
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.swap_faults, 1)

    def test_restore_left_shadow_reads_unsound(self):
        tensors, updates = build()
        last = last_update(updates)
        swap = self._swap(updates,
                          restored_values=last.recorded_shadow)
        summary = audit(tensors, updates, swaps=[swap])
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.swap_faults, 1)

    def test_online_claim_swap_reads_sound(self):
        tensors, updates = build()
        last = last_update(updates)
        swap = self._swap(updates, eval_values=last.online_values,
                          claimed_source="online")
        summary = audit(tensors, updates, swaps=[swap])
        self.assertEqual(summary.verdict, "sound")

    def test_swap_shadow_not_recomputed_reads_unsound(self):
        tensors, updates = build()
        last = last_update(updates)
        shifted = tuple(v + 0.1 for v in last.recorded_shadow)
        swap = self._swap(updates, shadow_values=shifted,
                          eval_values=shifted)
        summary = audit(tensors, updates, swaps=[swap])
        self.assertEqual(summary.verdict, "unsound")

    def test_untied_swap_step_reads_unknown(self):
        tensors, updates = build()
        swap = self._swap(updates, step=STEPS + 5)
        summary = audit(tensors, updates, swaps=[swap])
        self.assertEqual(summary.verdict, "unknown")


class ThinEvidenceTest(unittest.TestCase):
    def test_three_tensors_read_unknown(self):
        tensors, updates = build()
        summary = audit(
            tensors[:3],
            [u for u in updates if u.tensor in NAMES[:3]])
        self.assertEqual(summary.verdict, "unknown")

    def test_few_updates_read_unknown(self):
        tensors, updates = build(steps=4)
        summary = audit(tensors, updates)
        self.assertEqual(summary.verdict, "unknown")

    def test_recipe_undeclared_reads_unknown(self):
        tensors, updates = build()
        summary = audit_ema("run", tensors, updates)
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.horizon)

    def test_copy_init_without_initial_values_reads_unknown(self):
        tensors, updates = build()
        tensors = [replace(t, initial_values=None)
                   for t in tensors]
        summary = audit(tensors, updates)
        self.assertEqual(summary.verdict, "unknown")

    def test_fault_on_thin_record_still_reads_unsound(self):
        tensors, updates = build(steps=4)
        target = updates[0]
        updates = [replace(
            u, recorded_shadow=tuple(
                v + 1.0 for v in u.recorded_shadow))
            if u is target else u for u in updates]
        summary = audit(tensors, updates)
        self.assertEqual(summary.verdict, "unsound")


class HelperTest(unittest.TestCase):
    def test_effective_decay_constant(self):
        self.assertEqual(effective_decay(0.99, "constant", 5), 0.99)

    def test_effective_decay_warmup_ramp(self):
        self.assertAlmostEqual(effective_decay(0.99, "warmup", 1),
                               2 / 11)
        self.assertAlmostEqual(effective_decay(0.99, "warmup", 90),
                               91 / 100)
        self.assertEqual(effective_decay(0.9, "warmup", 1000), 0.9)

    def test_effective_horizon(self):
        self.assertAlmostEqual(effective_horizon(0.99), 100.0)
        self.assertAlmostEqual(effective_horizon(0.0), 1.0)

    def test_ema_weights_sum_to_one(self):
        initial, weights = ema_weights([0.9, 0.95, 0.99])
        self.assertAlmostEqual(initial + sum(weights), 1.0)
        self.assertAlmostEqual(initial, 0.9 * 0.95 * 0.99)

    def test_debias_factor(self):
        self.assertEqual(debias_factor([0.9, 0.9], "copy"), 1.0)
        self.assertAlmostEqual(debias_factor([0.9, 0.9], "zero"),
                               1.0 - 0.81)

    def test_expected_shadow(self):
        shadow = expected_shadow((0.0, 2.0),
                                 [(1.0, 2.0), (1.0, 2.0)],
                                 [0.5, 0.5])
        self.assertEqual(shadow, (0.75, 2.0))

    def test_updates_needed_for_floor(self):
        self.assertEqual(updates_needed_for_floor(), 8)
        self.assertEqual(
            updates_needed_for_floor(
                EmaThresholds(min_updates_per_tensor=3)), 3)


class ValidationTest(unittest.TestCase):
    def test_bad_records_rejected(self):
        with self.assertRaises(ValueError):
            EmaTensor("", 10)
        with self.assertRaises(ValueError):
            EmaTensor("w", 0)
        with self.assertRaises(ValueError):
            EmaUpdate(-1, "w", (1.0,), (1.0,))
        with self.assertRaises(ValueError):
            EmaUpdate(1, "w", (1.0, 2.0), (1.0,))
        with self.assertRaises(ValueError):
            EmaUpdate(1, "w", (float("nan"),), (1.0,))
        with self.assertRaises(ValueError):
            EmaSwap(1, "w", (1.0,), (1.0,), (1.0,), (1.0,),
                    claimed_source="best")

    def test_bad_audit_arguments_rejected(self):
        tensors, updates = build()
        with self.assertRaises(ValueError):
            audit_ema("run", [], updates)
        with self.assertRaises(ValueError):
            audit(tensors, updates, decay=1.0)
        with self.assertRaises(ValueError):
            audit(tensors, updates, decay=-0.1)
        with self.assertRaises(ValueError):
            audit(tensors, updates, schedule="cosine")
        with self.assertRaises(ValueError):
            audit(tensors, updates, init_kind="random")
        with self.assertRaises(ValueError):
            audit(tensors, updates, update_every=0)
        with self.assertRaises(ValueError):
            effective_decay(0.99, "warmup", 0)
        with self.assertRaises(ValueError):
            ema_markdown(object())


class SeededSweepTest(unittest.TestCase):
    """Twelve fault families across ten seeds, plus clean sets."""

    def _faulty(self, family, seed):
        tensors, updates = build(seed=seed)
        overrides = {}
        rng = random.Random(2000 + seed)
        if family == "wrong_decay":
            _, updates = build(decay=0.9, schedule="constant",
                               seed=seed)
        elif family == "constant_under_warmup":
            _, updates = build(schedule="constant", seed=seed)
        elif family == "skipped":
            name = rng.choice(NAMES)
            step = rng.randrange(2, STEPS)
            updates = [u for u in updates
                       if not (u.tensor == name
                               and u.step == step)]
        elif family == "micro_step":
            overrides["update_every"] = 2
        elif family == "duplicate":
            updates = updates + [rng.choice(updates)]
        elif family == "missing_tensor":
            name = rng.choice(NAMES)
            updates = [u for u in updates if u.tensor != name]
        elif family == "shifted_shadow":
            target = rng.choice(updates)
            updates = [replace(
                u, recorded_shadow=tuple(
                    v + 1.0 for v in u.recorded_shadow))
                if u is target else u for u in updates]
        elif family == "recorded_decay":
            target = rng.choice(updates)
            updates = [replace(u, recorded_decay=0.5)
                       if u is target else u for u in updates]
        elif family == "debias_copy":
            updates = [replace(
                u, recorded_debiased=tuple(
                    v / (1.0 - DECAY ** u.step)
                    for v in u.recorded_shadow))
                for u in updates]
        elif family == "horizon_claim":
            overrides["claimed_horizon"] = 1000.0
        elif family == "count_claim":
            overrides["claimed_update_count"] = STEPS * 6
        elif family == "swap_restore":
            last = last_update(updates, rng.choice(NAMES))
            overrides["swaps"] = [EmaSwap(
                last.step, last.tensor, last.online_values,
                last.recorded_shadow, last.recorded_shadow,
                last.recorded_shadow)]
        else:  # pragma: no cover
            raise AssertionError(family)
        return audit(tensors, updates, **overrides)

    def test_seeded_fault_sweep(self):
        families = (
            "wrong_decay", "constant_under_warmup", "skipped",
            "micro_step", "duplicate", "missing_tensor",
            "shifted_shadow", "recorded_decay", "debias_copy",
            "horizon_claim", "count_claim", "swap_restore")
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
            tensors, updates = build(seed=seed)
            summary = audit(tensors, updates,
                            claimed_update_count=STEPS,
                            claimed_horizon=100.0)
            self.assertEqual(summary.verdict, "sound", seed)


if __name__ == "__main__":
    unittest.main()
