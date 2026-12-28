import unittest
from dataclasses import replace

from agent_eval import (
    CheckpointState,
    ResumeConfig,
    ResumeThresholds,
    audit_resume,
    config_drift,
    resume_markdown,
)


def make_config(**overrides):
    values = dict(
        learning_rate=3e-4, weight_decay=0.1, warmup_steps=500,
        total_steps=20000, batch_size=64, accumulation_steps=2,
        optimizer="adamw", mixed_precision=True)
    values.update(overrides)
    return ResumeConfig(**values)


def make_state(config=None, **overrides):
    # Step 5250 at accumulation 2 is 10500 batches: epoch 10
    # plus a cursor of 500 at 1000 batches per epoch.
    values = dict(
        step=5250, epoch=10, data_cursor=500,
        config=config or make_config(),
        optimizer_step=5250, parameter_tensors=200,
        momentum_buffers=200, variance_buffers=200,
        momentum_norm=12.5, variance_norm=0.75,
        scheduler_step=5250, current_lr=1.8e-4,
        rng_state_hash="rng-abc", weights_hash="weights-abc",
        ema_hash="ema-abc", grad_scaler_scale=1024.0,
        batches_per_epoch=1000)
    values.update(overrides)
    return CheckpointState(**values)


def audit(resumed, checkpoint=None, **kwargs):
    return audit_resume("run", checkpoint or make_state(),
                        resumed, **kwargs)


class TestResumeValidation(unittest.TestCase):
    def test_negative_step_refused(self):
        with self.assertRaises(ValueError):
            make_state(step=-1)

    def test_bool_step_refused(self):
        with self.assertRaises(ValueError):
            make_state(step=True)

    def test_config_must_be_resume_config(self):
        with self.assertRaises(ValueError):
            make_state(config={"learning_rate": 3e-4})

    def test_bad_config_values_refused(self):
        with self.assertRaises(ValueError):
            make_config(learning_rate=0.0)
        with self.assertRaises(ValueError):
            make_config(weight_decay=-0.1)
        with self.assertRaises(ValueError):
            make_config(warmup_steps=30000)
        with self.assertRaises(ValueError):
            make_config(accumulation_steps=0)
        with self.assertRaises(ValueError):
            make_config(mixed_precision="yes")

    def test_bad_state_values_refused(self):
        with self.assertRaises(ValueError):
            make_state(momentum_buffers=-1)
        with self.assertRaises(ValueError):
            make_state(momentum_norm=-1.0)
        with self.assertRaises(ValueError):
            make_state(current_lr=0.0)
        with self.assertRaises(ValueError):
            make_state(rng_state_hash="")
        with self.assertRaises(ValueError):
            make_state(grad_scaler_scale=float("inf"))

    def test_wide_tolerance_refused(self):
        with self.assertRaises(ValueError):
            ResumeThresholds(lr_rel_tol=0.5)

    def test_empty_run_name_refused(self):
        with self.assertRaises(ValueError):
            audit_resume("", make_state(), make_state())

    def test_unknown_declared_change_refused(self):
        with self.assertRaises(ValueError):
            audit(make_state(), declared_changes=("leraning_rate",))


class TestResumeVerdicts(unittest.TestCase):
    def test_clean_resume_is_equivalent(self):
        summary = audit(make_state())
        self.assertEqual(summary.verdict, "equivalent")
        self.assertEqual(summary.failed_checks, 0)
        self.assertEqual(summary.unknown_checks, 0)
        self.assertEqual(summary.drifted_fields, [])

    def test_serialisation_jitter_within_tolerance_passes(self):
        resumed = make_state(
            current_lr=1.8e-4 * (1 + 5e-7),
            momentum_norm=12.5 * (1 + 5e-7),
            config=make_config(learning_rate=3e-4 * (1 + 5e-10)))
        self.assertEqual(audit(resumed).verdict, "equivalent")

    def test_dropped_optimizer_buffers_fail(self):
        resumed = make_state(momentum_buffers=0, variance_buffers=0,
                             momentum_norm=0.0, variance_norm=0.0,
                             optimizer_step=0)
        summary = audit(resumed)
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertEqual(
            summary.check("optimizer_buffers").status, "fail")
        self.assertEqual(
            summary.check("optimizer_step").status, "fail")

    def test_zeroed_buffers_with_counts_present_fail(self):
        resumed = make_state(momentum_norm=0.0)
        summary = audit(resumed)
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertIn("zeroed",
                      summary.check("optimizer_buffers").detail)

    def test_partial_buffer_restore_fails(self):
        resumed = make_state(variance_buffers=137)
        summary = audit(resumed)
        self.assertEqual(
            summary.check("optimizer_buffers").status, "fail")

    def test_incomplete_checkpoint_buffers_fail(self):
        checkpoint = make_state(momentum_buffers=150)
        resumed = make_state(momentum_buffers=150)
        summary = audit(resumed, checkpoint=checkpoint)
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertIn("already incomplete",
                      summary.check("optimizer_buffers").detail)

    def test_unmeasured_buffers_are_unknown_not_equivalent(self):
        resumed = make_state(momentum_buffers=None,
                             variance_buffers=None,
                             momentum_norm=None, variance_norm=None)
        summary = audit(resumed)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(
            summary.check("optimizer_buffers").status, "unknown")

    def test_optimizer_step_reset_fails(self):
        summary = audit(make_state(optimizer_step=0))
        self.assertEqual(
            summary.check("optimizer_step").status, "fail")
        self.assertIn("bias correction",
                      summary.check("optimizer_step").detail)

    def test_scheduler_restart_fails(self):
        resumed = make_state(scheduler_step=0, current_lr=6e-7)
        summary = audit(resumed)
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertIn("restarted",
                      summary.check("scheduler_position").detail)

    def test_scheduler_step_restored_but_rate_wrong_fails(self):
        summary = audit(make_state(current_lr=3e-4))
        self.assertEqual(
            summary.check("scheduler_position").status, "fail")

    def test_rng_reseed_fails(self):
        summary = audit(make_state(rng_state_hash="rng-fresh-seed"))
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertEqual(summary.check("rng_state").status, "fail")

    def test_unmeasured_rng_is_unknown(self):
        summary = audit(make_state(rng_state_hash=None))
        self.assertEqual(summary.verdict, "unknown")

    def test_weights_mismatch_fails(self):
        summary = audit(make_state(weights_hash="weights-other"))
        self.assertEqual(summary.check("weights").status, "fail")

    def test_ema_reset_fails(self):
        summary = audit(make_state(ema_hash="ema-fresh"))
        self.assertEqual(summary.check("ema_weights").status, "fail")

    def test_data_cursor_rewound_fails_with_replay_count(self):
        summary = audit(make_state(data_cursor=0))
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertIn("500 batch(es) will be replayed",
                      summary.check("data_position").detail)

    def test_data_cursor_skipped_ahead_fails(self):
        summary = audit(make_state(epoch=11, data_cursor=0))
        self.assertIn("500 batch(es) will be skipped",
                      summary.check("data_position").detail)

    def test_epoch_boundary_cursor_passes(self):
        checkpoint = make_state(step=5000, epoch=10, data_cursor=0,
                                optimizer_step=5000,
                                scheduler_step=5000)
        resumed = replace(checkpoint)
        self.assertEqual(audit(resumed, checkpoint).verdict,
                         "equivalent")

    def test_scaler_reset_fails(self):
        summary = audit(make_state(grad_scaler_scale=65536.0))
        self.assertEqual(summary.check("grad_scaler").status, "fail")

    def test_unmeasured_scaler_under_mixed_precision_unknown(self):
        summary = audit(make_state(grad_scaler_scale=None))
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(
            summary.check("grad_scaler").status, "unknown")

    def test_no_scaler_without_mixed_precision_passes(self):
        config = make_config(mixed_precision=False)
        checkpoint = make_state(config=config,
                                grad_scaler_scale=None)
        resumed = make_state(config=config, grad_scaler_scale=None)
        self.assertEqual(audit(resumed, checkpoint).verdict,
                         "equivalent")

    def test_silent_learning_rate_drift_fails(self):
        resumed = make_state(config=make_config(learning_rate=2e-4))
        summary = audit(resumed)
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertEqual(summary.drifted_fields, ["learning_rate"])
        self.assertIn("silent config drift",
                      summary.check("config_drift").detail)

    def test_silent_weight_decay_and_warmup_drift_fail(self):
        resumed = make_state(config=make_config(
            weight_decay=0.0, warmup_steps=100))
        summary = audit(resumed)
        self.assertEqual(summary.drifted_fields,
                         ["warmup_steps", "weight_decay"])
        self.assertEqual(
            summary.check("config_drift").status, "fail")

    def test_declared_change_is_not_silent_but_not_equivalent(self):
        resumed = make_state(config=make_config(learning_rate=1e-4))
        summary = audit(resumed,
                        declared_changes=("learning_rate",))
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertEqual(
            summary.check("config_drift").status, "declared")
        self.assertEqual(summary.declared_fields, ["learning_rate"])
        self.assertIn("declared config change",
                      summary.check("config_drift").detail)

    def test_one_sided_config_field_is_unknown(self):
        resumed = make_state(config=make_config(total_steps=None))
        summary = audit(resumed)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(
            summary.check("config_drift").status, "unknown")

    def test_step_mismatch_fails(self):
        summary = audit(make_state(step=5251))
        self.assertEqual(
            summary.check("step_position").status, "fail")

    def test_cursor_disagreeing_with_step_fails(self):
        checkpoint = make_state(data_cursor=400)
        resumed = make_state(data_cursor=400)
        summary = audit(resumed, checkpoint=checkpoint)
        self.assertEqual(summary.verdict, "not_equivalent")
        self.assertEqual(
            summary.check("checkpoint_consistency").status, "fail")

    def test_cursor_past_epoch_end_fails(self):
        checkpoint = make_state(step=5500, data_cursor=1000,
                                optimizer_step=5500,
                                scheduler_step=5500)
        resumed = replace(checkpoint)
        summary = audit(resumed, checkpoint)
        self.assertEqual(
            summary.check("checkpoint_consistency").status, "fail")

    def test_dataset_change_under_cursor_fails(self):
        summary = audit(make_state(batches_per_epoch=900))
        self.assertEqual(
            summary.check("checkpoint_consistency").status, "fail")

    def test_unrecorded_batches_per_epoch_is_unknown(self):
        checkpoint = make_state(batches_per_epoch=None)
        resumed = make_state(batches_per_epoch=None)
        summary = audit(resumed, checkpoint)
        self.assertEqual(summary.verdict, "unknown")

    def test_plain_sgd_without_buffers_passes(self):
        config = make_config(optimizer="sgd",
                             mixed_precision=False)
        state = make_state(
            config=config, momentum_buffers=None,
            variance_buffers=None, momentum_norm=None,
            variance_norm=None, grad_scaler_scale=None)
        self.assertEqual(audit(state, state).verdict, "equivalent")

    def test_sgd_momentum_missing_variance_is_fine(self):
        config = make_config(optimizer="sgd_momentum",
                             mixed_precision=False)
        state = make_state(
            config=config, variance_buffers=0, variance_norm=None,
            grad_scaler_scale=None)
        self.assertEqual(audit(state, state).verdict, "equivalent")

    def test_unknown_optimizer_judged_on_equality(self):
        config = make_config(optimizer="custom-optim")
        state = make_state(config=config)
        self.assertEqual(audit(state, state).verdict, "equivalent")
        resumed = make_state(config=config, momentum_buffers=0,
                             momentum_norm=0.0)
        self.assertEqual(audit(resumed, state).verdict,
                         "not_equivalent")

    def test_per_batch_scheduler_position_passes(self):
        checkpoint = make_state(scheduler_step=10500)
        resumed = replace(checkpoint)
        self.assertEqual(audit(resumed, checkpoint).verdict,
                         "equivalent")

    def test_custom_tolerance_changes_verdict(self):
        resumed = make_state(current_lr=1.8e-4 * 1.001)
        self.assertEqual(audit(resumed).verdict, "not_equivalent")
        summary = audit(
            resumed,
            thresholds=ResumeThresholds(lr_rel_tol=0.01))
        self.assertEqual(summary.verdict, "equivalent")


class TestResumeReporting(unittest.TestCase):
    def test_config_drift_reports_changed_fields(self):
        drift = config_drift(make_config(),
                             make_config(learning_rate=2e-4,
                                         batch_size=128))
        self.assertEqual(sorted(drift),
                         ["batch_size", "learning_rate"])
        self.assertEqual(drift["batch_size"], (64, 128))

    def test_config_drift_empty_when_identical(self):
        self.assertEqual(config_drift(make_config(), make_config()),
                         {})

    def test_to_dict_round_trips_checks(self):
        summary = audit(make_state(rng_state_hash="rng-other"))
        payload = summary.to_dict()
        self.assertEqual(payload["verdict"], "not_equivalent")
        self.assertEqual(payload["failed_checks"], 1)
        names = [c["name"] for c in payload["checks"]]
        self.assertIn("optimizer_buffers", names)
        self.assertIn("config_drift", names)

    def test_markdown_names_verdict_and_checks(self):
        text = resume_markdown(audit(make_state()))
        self.assertIn("equivalent", text)
        self.assertIn("optimizer_buffers", text)
        self.assertIn("data_position", text)

    def test_reasons_explain_unknown(self):
        summary = audit(make_state(rng_state_hash=None))
        self.assertTrue(any("unlogged state" in r
                            for r in summary.reasons))


if __name__ == "__main__":
    unittest.main()
