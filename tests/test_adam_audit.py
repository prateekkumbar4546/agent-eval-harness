import math
import random
import unittest
from dataclasses import replace

from agent_eval import (
    AdamParameter,
    AdamStep,
    AdamThresholds,
    adam_markdown,
    audit_adam,
    bias_correction,
    decay_shrinkage,
    expected_adam_step,
    max_normalized_update,
    steps_needed_for_floor,
)

STEPS = 40
LEARNING_RATE = 3e-3
BETA1 = 0.9
BETA2 = 0.95
EPSILON = 1e-8
WEIGHT_DECAY = 0.1
NAMES = [f"layer{index}.weight" for index in range(4)] + [
    "norm.weight", "layer0.bias"]
DECAY = [True, True, True, True, False, False]


def build(seed=0, variant="adamw", beta1=BETA1, beta2=BETA2,
          epsilon=EPSILON, placement="outside_sqrt",
          weight_decay=WEIGHT_DECAY, steps=STEPS,
          bias_correction=True, decay_all=False,
          exponent_offset=0, restored_moments=False,
          gradient_scale=1.0, learning_rate=LEARNING_RATE,
          record_learning_rate=True, names=NAMES):
    rng = random.Random(seed)
    parameters = []
    records = []
    for index, name in enumerate(names):
        decay = DECAY[NAMES.index(name)] or decay_all
        initial = tuple(
            rng.choice((-1.0, 1.0)) * rng.uniform(0.2, 0.6)
            for _ in range(8))
        bases = [(0.008 + 0.004 * j) * (1.0 + 0.2 * index)
                 * rng.uniform(0.7, 1.3) for j in range(8)]
        signs = [rng.choice((-1.0, 1.0)) for _ in range(8)]
        phase = rng.uniform(0.0, 6.0)

        def grad(step, position, bases=bases, signs=signs,
                 phase=phase):
            return signs[position] * bases[position] \
                * gradient_scale * (
                    1.0 + 0.3 * math.sin(
                        step / 4.0 + position + phase))

        if restored_moments:
            moment = tuple(0.5 * grad(1, j) for j in range(8))
            moment_sq = tuple(grad(1, j) ** 2 for j in range(8))
        else:
            moment = (0.0,) * 8
            moment_sq = (0.0,) * 8
        parameters.append(AdamParameter(
            name, 4096, initial,
            decay=DECAY[NAMES.index(name)],
            initial_exp_avg=moment if restored_moments else None,
            initial_exp_avg_sq=moment_sq
            if restored_moments else None))
        values = list(initial)
        moment = list(moment)
        moment_sq = list(moment_sq)
        for step in range(1, steps + 1):
            rate = learning_rate(step) \
                if callable(learning_rate) else learning_rate
            grads = tuple(grad(step, j) for j in range(8))
            exponent = exponent_offset + step
            updated = []
            for position in range(8):
                effective = grads[position]
                if variant == "adam" and decay:
                    effective += weight_decay * values[position]
                moment[position] = (
                    beta1 * moment[position]
                    + (1.0 - beta1) * effective)
                moment_sq[position] = (
                    beta2 * moment_sq[position]
                    + (1.0 - beta2) * effective * effective)
                if bias_correction:
                    m_hat = moment[position] / (
                        1.0 - beta1 ** exponent)
                    v_hat = moment_sq[position] / (
                        1.0 - beta2 ** exponent)
                else:
                    m_hat = moment[position]
                    v_hat = moment_sq[position]
                if placement == "outside_sqrt":
                    denominator = math.sqrt(v_hat) + epsilon
                else:
                    denominator = math.sqrt(v_hat + epsilon)
                value = values[position]
                if variant == "adamw" and decay:
                    value -= rate * weight_decay * value
                value -= rate * m_hat / denominator
                updated.append(value)
            values = updated
            records.append(AdamStep(
                step, name, grads, tuple(values),
                recorded_exp_avg=tuple(moment),
                recorded_exp_avg_sq=tuple(moment_sq),
                recorded_learning_rate=rate
                if record_learning_rate else None))
    return parameters, records


def audit(parameters, records, **overrides):
    kwargs = dict(variant="adamw", beta1=BETA1, beta2=BETA2,
                  epsilon=EPSILON,
                  epsilon_placement="outside_sqrt",
                  weight_decay=WEIGHT_DECAY,
                  learning_rate=LEARNING_RATE,
                  claimed_step_count=STEPS)
    kwargs.update(overrides)
    return audit_adam("run", parameters, records, **kwargs)


class CleanAdamTest(unittest.TestCase):
    def test_clean_adamw_reads_sound(self):
        parameters, records = build()
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.mismatched_steps, 0)
        self.assertEqual(summary.mismatched_moment_steps, 0)
        self.assertEqual(summary.distinct_steps, STEPS)
        self.assertEqual(summary.decay_tensor_count, 4)
        self.assertGreater(summary.mean_abs_update, 0.0)
        self.assertLessEqual(
            summary.max_normalized_update_observed,
            max_normalized_update(BETA1, BETA2, STEPS))

    def test_clean_coupled_adam_declared_reads_sound(self):
        parameters, records = build(variant="adam")
        summary = audit(parameters, records, variant="adam")
        self.assertEqual(summary.verdict, "sound")

    def test_zero_weight_decay_variant_undeclared_reads_sound(self):
        parameters, records = build(weight_decay=0.0)
        summary = audit(parameters, records, variant=None,
                        weight_decay=0.0)
        self.assertEqual(summary.verdict, "sound")

    def test_no_decay_set_decay_undeclared_reads_sound(self):
        # Records run at zero weight decay, manifest declared
        # outside the decay set: neither the decay value nor the
        # variant can change the recomputation.
        parameters, records = build(weight_decay=0.0)
        parameters = [replace(p, decay=False) for p in parameters]
        summary = audit(parameters, records, variant=None,
                        weight_decay=None)
        self.assertEqual(summary.verdict, "sound")

    def test_zero_epsilon_placement_undeclared_reads_sound(self):
        parameters, records = build(epsilon=0.0)
        summary = audit(parameters, records, epsilon=0.0,
                        epsilon_placement=None)
        self.assertEqual(summary.verdict, "sound")

    def test_epsilon_inside_declared_reads_sound(self):
        parameters, records = build(
            epsilon=1e-6, placement="inside_sqrt",
            gradient_scale=0.02)
        summary = audit(parameters, records, epsilon=1e-6,
                        epsilon_placement="inside_sqrt")
        self.assertEqual(summary.verdict, "sound")

    def test_recorded_learning_rate_schedule_reads_sound(self):
        parameters, records = build(
            learning_rate=lambda step: LEARNING_RATE
            * (0.5 + step / STEPS))
        summary = audit(parameters, records, learning_rate=None)
        self.assertEqual(summary.verdict, "sound")

    def test_clean_resume_with_declared_initial_step(self):
        parameters, records = build(exponent_offset=100,
                                    restored_moments=True)
        summary = audit(parameters, records, initial_step=100)
        self.assertEqual(summary.verdict, "sound")
        self.assertIsNone(
            summary.max_normalized_update_observed)

    def test_zero_gradient_decay_shrinkage_only(self):
        parameters, records = build(gradient_scale=0.0)
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "sound")
        factor = decay_shrinkage(LEARNING_RATE, WEIGHT_DECAY,
                                 STEPS)
        for parameter in parameters:
            last = max((r for r in records
                        if r.tensor == parameter.name),
                       key=lambda r: r.step)
            expected = tuple(
                value * factor if parameter.decay else value
                for value in parameter.initial_values)
            for recorded, wanted in zip(last.recorded_values,
                                        expected):
                self.assertAlmostEqual(recorded, wanted, places=12)

    def test_to_dict_and_markdown_render(self):
        parameters, records = build()
        summary = audit(parameters, records)
        data = summary.to_dict()
        self.assertEqual(data["verdict"], "sound")
        self.assertEqual(data["tensor_count"], 6)
        self.assertEqual(data["decay_tensor_count"], 4)
        text = adam_markdown(summary)
        self.assertIn("Adam optimiser audit: run", text)
        self.assertIn("sound", text)


class StepFaultTest(unittest.TestCase):
    def test_coupled_decay_under_adamw_claim_reads_unsound(self):
        parameters, _ = build()
        _, records = build(variant="adam")
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_steps, 160)
        self.assertEqual(summary.mismatched_moment_steps, 160)

    def test_decoupled_decay_under_adam_claim_reads_unsound(self):
        parameters, records = build()
        summary = audit(parameters, records, variant="adam")
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.mismatched_steps, 0)

    def test_missing_bias_correction_reads_unsound(self):
        parameters, _ = build()
        _, records = build(bias_correction=False)
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_steps, 240)
        self.assertEqual(summary.mismatched_moment_steps, 0)

    def test_decay_on_no_decay_parameters_reads_unsound(self):
        parameters, _ = build()
        _, records = build(decay_all=True)
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_steps, 80)

    def test_wrong_beta2_reads_unsound(self):
        parameters, _ = build()
        _, records = build(beta2=0.999)
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_moment_steps, 240)

    def test_wrong_beta1_reads_unsound(self):
        parameters, _ = build()
        _, records = build(beta1=0.95)
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.mismatched_steps, 0)

    def test_epsilon_inside_under_outside_claim_reads_unsound(self):
        parameters, records = build(
            epsilon=1e-6, placement="inside_sqrt",
            gradient_scale=0.02)
        summary = audit(parameters, records, epsilon=1e-6)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_steps, 240)

    def test_resume_step_reset_reads_unsound(self):
        parameters, _ = build(exponent_offset=100,
                              restored_moments=True)
        _, records = build(restored_moments=True)
        summary = audit(parameters, records, initial_step=100)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_steps, 240)

    def test_skipped_step_reads_unsound(self):
        parameters, records = build()
        records = [r for r in records
                   if not (r.tensor == NAMES[0] and r.step == 20)]
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(any("jump" in reason
                            for reason in summary.reasons))

    def test_duplicate_step_reads_unsound(self):
        parameters, records = build()
        summary = audit(parameters, records + [records[0]])
        self.assertEqual(summary.verdict, "unsound")

    def test_missing_parameter_reads_unsound(self):
        parameters, records = build()
        records = [r for r in records if r.tensor != NAMES[5]]
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")

    def test_unknown_parameter_reads_unsound(self):
        parameters, records = build()
        records = records + [replace(records[0],
                                     tensor="ghost.weight")]
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")

    def test_negative_second_moment_reads_unsound(self):
        parameters, records = build()
        target = records[0]
        records = [replace(
            r, recorded_exp_avg_sq=tuple(
                -abs(v) for v in r.recorded_exp_avg_sq))
            if r is target else r for r in records]
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(any("negative" in reason
                            for reason in summary.reasons))

    def test_shifted_recorded_moment_reads_unsound(self):
        parameters, records = build()
        target = records[10]
        records = [replace(
            r, recorded_exp_avg=tuple(
                v + 0.01 for v in r.recorded_exp_avg))
            if r is target else r for r in records]
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.mismatched_steps, 0)
        self.assertEqual(summary.mismatched_moment_steps, 1)

    def test_recorded_rate_against_declared_reads_unsound(self):
        parameters, records = build()
        target = records[0]
        records = [replace(r, recorded_learning_rate=6e-3)
                   if r is target else r for r in records]
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")

    def test_wrong_learning_rate_run_reads_unsound(self):
        parameters, _ = build()
        _, records = build(learning_rate=6e-3,
                           record_learning_rate=False)
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.mismatched_steps, 0)

    def test_claimed_step_count_reads_unsound(self):
        parameters, records = build()
        summary = audit(parameters, records,
                        claimed_step_count=STEPS * 6)
        self.assertEqual(summary.verdict, "unsound")

    def test_mean_update_bound_reads_unsound(self):
        parameters, records = build()
        summary = audit(parameters, records,
                        max_mean_abs_update=1e-4)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.mean_abs_update, 1e-4)

    def test_normalized_bound_break_reads_unsound(self):
        parameters, records = build()
        target = next(r for r in records if r.step == 1
                      and r.tensor == NAMES[0])
        records = [replace(
            r, recorded_values=tuple(
                v + 0.05 for v in r.recorded_values))
            if r is target else r for r in records]
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(any("normalised update" in reason
                            for reason in summary.reasons))

    def test_probe_count_mismatch_reads_unsound(self):
        parameters, records = build()
        target = records[0]
        short = AdamStep(target.step, target.tensor,
                         target.gradient[:4],
                         target.recorded_values[:4])
        records = [short if r is target else r for r in records]
        summary = audit(parameters, records)
        self.assertEqual(summary.verdict, "unsound")

    def test_duplicate_manifest_parameter_reads_unsound(self):
        parameters, records = build()
        summary = audit(parameters + [parameters[0]], records)
        self.assertEqual(summary.verdict, "unsound")


class UnknownTest(unittest.TestCase):
    def test_thin_manifest_reads_unknown(self):
        parameters, records = build()
        summary = audit(
            parameters[:3],
            [r for r in records if r.tensor in NAMES[:3]])
        self.assertEqual(summary.verdict, "unknown")

    def test_thin_steps_read_unknown(self):
        parameters, records = build(steps=5)
        summary = audit(parameters, records, claimed_step_count=5)
        self.assertEqual(summary.verdict, "unknown")

    def test_undeclared_recipe_reads_unknown(self):
        parameters, records = build()
        summary = audit_adam("run", parameters, records)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.mismatched_steps, 0)

    def test_undeclared_beta2_reads_unknown(self):
        parameters, records = build()
        summary = audit(parameters, records, beta2=None)
        self.assertEqual(summary.verdict, "unknown")

    def test_undeclared_weight_decay_reads_unknown(self):
        parameters, records = build()
        summary = audit(parameters, records, weight_decay=None)
        self.assertEqual(summary.verdict, "unknown")

    def test_undeclared_variant_with_decay_reads_unknown(self):
        parameters, records = build()
        summary = audit(parameters, records, variant=None)
        self.assertEqual(summary.verdict, "unknown")

    def test_undeclared_placement_reads_unknown(self):
        parameters, records = build()
        summary = audit(parameters, records,
                        epsilon_placement=None)
        self.assertEqual(summary.verdict, "unknown")

    def test_missing_learning_rate_reads_unknown(self):
        parameters, records = build(record_learning_rate=False)
        summary = audit(parameters, records, learning_rate=None)
        self.assertEqual(summary.verdict, "unknown")

    def test_fault_on_thin_manifest_still_unsound(self):
        parameters, _ = build()
        _, records = build(variant="adam")
        summary = audit(
            parameters[:3],
            [r for r in records if r.tensor in NAMES[:3]])
        self.assertEqual(summary.verdict, "unsound")


class HelperTest(unittest.TestCase):
    def test_bias_correction_values(self):
        self.assertAlmostEqual(bias_correction(0.9, 1), 0.1)
        self.assertAlmostEqual(bias_correction(0.95, 2),
                               1.0 - 0.9025)
        self.assertEqual(bias_correction(0.0, 5), 1.0)

    def test_max_normalized_update_step_one_is_one(self):
        for beta1, beta2 in ((0.9, 0.95), (0.9, 0.999),
                             (0.0, 0.5)):
            self.assertAlmostEqual(
                max_normalized_update(beta1, beta2, 1), 1.0,
                places=12)

    def test_max_normalized_update_bounds_random_gradients(self):
        rng = random.Random(7)
        for beta1, beta2 in ((0.9, 0.95), (0.9, 0.999),
                             (0.95, 0.99)):
            moment = 0.0
            moment_sq = 0.0
            for step in range(1, 51):
                grad = rng.gauss(0.0, 1.0)
                moment = beta1 * moment + (1.0 - beta1) * grad
                moment_sq = beta2 * moment_sq \
                    + (1.0 - beta2) * grad * grad
                ratio = abs(moment / bias_correction(beta1, step)) \
                    / math.sqrt(
                        moment_sq / bias_correction(beta2, step))
                self.assertLessEqual(
                    ratio,
                    max_normalized_update(beta1, beta2, step)
                    + 1e-12)

    def test_decay_shrinkage(self):
        self.assertEqual(decay_shrinkage(3e-3, 0.1, 0), 1.0)
        self.assertAlmostEqual(
            decay_shrinkage(3e-3, 0.1, 40), (1.0 - 3e-4) ** 40)
        self.assertEqual(decay_shrinkage(3e-3, 0.0, 40), 1.0)

    def test_expected_adam_step_adamw(self):
        values, moment, moment_sq = expected_adam_step(
            (1.0,), (0.0,), (0.0,), (0.5,), 1, "adamw",
            0.9, 0.95, 0.0, "outside_sqrt", 0.1, 0.01)
        self.assertAlmostEqual(values[0], 0.989, places=12)
        self.assertAlmostEqual(moment[0], 0.05, places=12)
        self.assertAlmostEqual(moment_sq[0], 0.0125, places=12)

    def test_expected_adam_step_coupled_and_no_decay(self):
        values, _, _ = expected_adam_step(
            (1.0,), (0.0,), (0.0,), (0.5,), 1, "adam",
            0.9, 0.95, 0.0, "outside_sqrt", 0.1, 0.01)
        self.assertAlmostEqual(values[0], 0.99, places=12)
        values, _, _ = expected_adam_step(
            (1.0,), (0.0,), (0.0,), (0.5,), 1, "adamw",
            0.9, 0.95, 0.0, "outside_sqrt", 0.1, 0.01,
            decay=False)
        self.assertAlmostEqual(values[0], 0.99, places=12)

    def test_steps_needed_for_floor(self):
        self.assertEqual(steps_needed_for_floor(), 8)
        self.assertEqual(
            steps_needed_for_floor(
                AdamThresholds(min_steps_per_tensor=3)), 3)


class ValidationTest(unittest.TestCase):
    def test_bad_records_rejected(self):
        with self.assertRaises(ValueError):
            AdamParameter("", 10, (1.0,))
        with self.assertRaises(ValueError):
            AdamParameter("w", 0, (1.0,))
        with self.assertRaises(ValueError):
            AdamParameter("w", 10, (1.0,), decay="yes")
        with self.assertRaises(ValueError):
            AdamParameter("w", 10, (1.0, 2.0),
                          initial_exp_avg=(0.0,))
        with self.assertRaises(ValueError):
            AdamStep(0, "w", (1.0,), (1.0,))
        with self.assertRaises(ValueError):
            AdamStep(1, "w", (1.0, 2.0), (1.0,))
        with self.assertRaises(ValueError):
            AdamStep(1, "w", (float("nan"),), (1.0,))
        with self.assertRaises(ValueError):
            AdamStep(1, "w", (1.0,), (1.0,),
                     recorded_learning_rate=0.0)

    def test_bad_audit_arguments_rejected(self):
        parameters, records = build()
        with self.assertRaises(ValueError):
            audit_adam("run", [], records)
        with self.assertRaises(ValueError):
            audit(parameters, records, variant="amsgrad")
        with self.assertRaises(ValueError):
            audit(parameters, records, beta1=1.0)
        with self.assertRaises(ValueError):
            audit(parameters, records, beta2=-0.1)
        with self.assertRaises(ValueError):
            audit(parameters, records, epsilon=-1e-8)
        with self.assertRaises(ValueError):
            audit(parameters, records,
                  epsilon_placement="beside_sqrt")
        with self.assertRaises(ValueError):
            audit(parameters, records, weight_decay=-0.1)
        with self.assertRaises(ValueError):
            audit(parameters, records, learning_rate=0.0)
        with self.assertRaises(ValueError):
            audit(parameters, records, initial_step=-1)
        with self.assertRaises(ValueError):
            max_normalized_update(0.9, 0.0, 1)
        with self.assertRaises(ValueError):
            bias_correction(0.9, 0)
        with self.assertRaises(ValueError):
            adam_markdown(object())


class SeededSweepTest(unittest.TestCase):
    """Twelve fault families across ten seeds, plus clean sets."""

    def _faulty(self, family, seed):
        parameters, records = build(seed=seed)
        overrides = {}
        rng = random.Random(3000 + seed)
        if family == "coupled_decay":
            _, records = build(seed=seed, variant="adam")
        elif family == "no_bias_correction":
            _, records = build(seed=seed, bias_correction=False)
        elif family == "decay_all":
            _, records = build(seed=seed, decay_all=True)
        elif family == "wrong_beta2":
            _, records = build(seed=seed, beta2=0.999)
        elif family == "epsilon_inside":
            parameters, records = build(
                seed=seed, epsilon=1e-6, placement="inside_sqrt",
                gradient_scale=0.02)
            overrides["epsilon"] = 1e-6
        elif family == "resume_reset":
            parameters, _ = build(seed=seed, exponent_offset=100,
                                  restored_moments=True)
            _, records = build(seed=seed, restored_moments=True)
            overrides["initial_step"] = 100
        elif family == "skipped":
            name = rng.choice(NAMES)
            step = rng.randrange(2, STEPS)
            records = [r for r in records
                       if not (r.tensor == name
                               and r.step == step)]
        elif family == "duplicate":
            records = records + [rng.choice(records)]
        elif family == "missing_tensor":
            name = rng.choice(NAMES)
            records = [r for r in records if r.tensor != name]
        elif family == "shifted_values":
            target = rng.choice(records)
            records = [replace(
                r, recorded_values=tuple(
                    v + 0.01 for v in r.recorded_values))
                if r is target else r for r in records]
        elif family == "recorded_rate":
            target = rng.choice(records)
            records = [replace(r, recorded_learning_rate=6e-3)
                       if r is target else r for r in records]
        elif family == "count_claim":
            overrides["claimed_step_count"] = STEPS * 6
        else:  # pragma: no cover
            raise AssertionError(family)
        return audit(parameters, records, **overrides)

    def test_seeded_fault_sweep(self):
        families = (
            "coupled_decay", "no_bias_correction", "decay_all",
            "wrong_beta2", "epsilon_inside", "resume_reset",
            "skipped", "duplicate", "missing_tensor",
            "shifted_values", "recorded_rate", "count_claim")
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
            parameters, records = build(seed=seed)
            summary = audit(parameters, records)
            self.assertEqual(summary.verdict, "sound", seed)


if __name__ == "__main__":
    unittest.main()
