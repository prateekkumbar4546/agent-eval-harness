import math
import unittest

from agent_eval import (
    GradientStep,
    GradientThresholds,
    audit_gradient_norms,
    gradient_markdown,
    steps_needed_for_spike_rate,
)


def make_rows(n=1000, norm=1.0, loss=2.0, clipped=False,
              spikes=None, losses=None):
    spikes = spikes or {}
    rows = []
    for i in range(n):
        rows.append(GradientStep(
            i,
            spikes.get(i, norm(i) if callable(norm) else norm),
            losses(i) if callable(losses) else loss,
            clipped(i) if callable(clipped) else clipped))
    return rows


class TestGradientValidation(unittest.TestCase):
    def test_negative_norm_refused(self):
        with self.assertRaises(ValueError):
            GradientStep(0, -1.0)

    def test_bool_norm_refused(self):
        with self.assertRaises(ValueError):
            GradientStep(0, True)

    def test_negative_step_refused(self):
        with self.assertRaises(ValueError):
            GradientStep(-1, 1.0)

    def test_clipped_must_be_bool_or_none(self):
        with self.assertRaises(ValueError):
            GradientStep(0, 1.0, 2.0, "yes")

    def test_empty_steps_refused(self):
        with self.assertRaises(ValueError):
            audit_gradient_norms("run", [])

    def test_empty_run_name_refused(self):
        with self.assertRaises(ValueError):
            audit_gradient_norms("", make_rows(10))

    def test_duplicate_steps_refused(self):
        rows = [GradientStep(0, 1.0), GradientStep(0, 1.0)]
        with self.assertRaises(ValueError):
            audit_gradient_norms("run", rows)

    def test_out_of_order_steps_refused(self):
        rows = [GradientStep(5, 1.0), GradientStep(4, 1.0)]
        with self.assertRaises(ValueError):
            audit_gradient_norms("run", rows)

    def test_threshold_relationships_refused(self):
        with self.assertRaises(ValueError):
            GradientThresholds(min_baseline=300,
                               baseline_window=200)
        with self.assertRaises(ValueError):
            GradientThresholds(spike_ratio=1.5,
                               recovery_ratio=1.5)
        with self.assertRaises(ValueError):
            GradientThresholds(severe_ratio=5.0, spike_ratio=5.0)
        with self.assertRaises(ValueError):
            GradientThresholds(max_spike_rate=0.0)
        with self.assertRaises(ValueError):
            GradientThresholds(confidence=1.0)

    def test_clip_telemetry_contradiction_refused(self):
        rows = make_rows(100, spikes={60: 0.5},
                         clipped=lambda i: i == 60)
        with self.assertRaises(ValueError):
            audit_gradient_norms("run", rows, clip_norm=1.0)
        rows = make_rows(100, spikes={60: 5.0})
        with self.assertRaises(ValueError):
            audit_gradient_norms("run", rows, clip_norm=1.0)

    def test_bad_clip_norm_refused(self):
        with self.assertRaises(ValueError):
            audit_gradient_norms("run", make_rows(10),
                                 clip_norm=0.0)


class TestGradientVerdicts(unittest.TestCase):
    def test_steady_run_is_stable(self):
        summary = audit_gradient_norms("steady", make_rows())
        self.assertEqual(summary.verdict, "stable")
        self.assertEqual(summary.judged_steps, 950)
        self.assertEqual(summary.spike_steps, 0)
        self.assertEqual(summary.episodes, [])
        self.assertLessEqual(summary.spike_rate_interval[1], 0.01)

    def test_short_clean_log_is_unknown_not_stable(self):
        summary = audit_gradient_norms("short", make_rows(80))
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.judged_steps, 30)

    def test_warmup_transient_is_unjudged(self):
        rows = make_rows(spikes={i: 50.0 for i in range(10)})
        summary = audit_gradient_norms("warmup", rows)
        self.assertEqual(summary.spike_steps, 0)
        self.assertEqual(summary.verdict, "stable")

    def test_mild_recovered_spike_can_still_be_stable(self):
        rows = make_rows(spikes={500: 6.0})
        summary = audit_gradient_norms("mild", rows)
        self.assertEqual(summary.verdict, "stable")
        self.assertEqual(len(summary.episodes), 1)
        episode = summary.episodes[0]
        self.assertEqual(episode.peak_ratio, 6.0)
        self.assertTrue(episode.recovered)
        self.assertEqual(episode.recovery_steps, 1)
        self.assertEqual(episode.loss_elevation, 0.0)

    def test_spike_with_sustained_loss_damage_is_diverged(self):
        rows = make_rows(
            spikes={500: 8.0},
            losses=lambda i: 2.6 if i > 500 else 2.0)
        summary = audit_gradient_norms("damaged", rows)
        self.assertEqual(summary.verdict, "diverged")
        self.assertAlmostEqual(
            summary.episodes[0].loss_elevation, 0.3)
        self.assertFalse(summary.episodes[0].recovered)

    def test_transient_loss_bump_that_heals_is_not_damage(self):
        rows = make_rows(
            spikes={500: 8.0},
            losses=lambda i: 3.0 if 500 < i <= 505 else 2.0)
        summary = audit_gradient_norms("healed", rows)
        self.assertEqual(summary.verdict, "stable")
        self.assertEqual(summary.episodes[0].loss_elevation, 0.0)
        self.assertAlmostEqual(
            summary.episodes[0].peak_loss_elevation, 0.5)

    def test_severe_unclipped_spike_is_unstable(self):
        rows = make_rows(spikes={500: 30.0})
        summary = audit_gradient_norms("severe", rows)
        self.assertEqual(summary.verdict, "unstable")
        self.assertEqual(summary.severe_episodes, 1)
        self.assertEqual(
            summary.episodes[0].effective_peak_ratio, 30.0)

    def test_severe_spike_clipped_to_near_baseline_is_priced(self):
        rows = make_rows(
            spikes={500: 50.0},
            clipped=lambda i: i == 500)
        summary = audit_gradient_norms(
            "clipped-spike", rows, clip_norm=1.2)
        self.assertEqual(summary.verdict, "stable")
        self.assertEqual(summary.severe_episodes, 0)
        self.assertAlmostEqual(
            summary.episodes[0].effective_peak_ratio, 1.2)

    def test_severe_spike_with_unknown_clipping_is_unknown(self):
        rows = make_rows(spikes={500: 50.0}, clipped=None)
        summary = audit_gradient_norms("unpriced", rows)
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(
            summary.episodes[0].effective_peak_ratio)

    def test_severe_clipped_without_threshold_is_unknown(self):
        rows = make_rows(
            spikes={500: 50.0},
            clipped=lambda i: i == 500)
        summary = audit_gradient_norms("unpriced-clip", rows)
        self.assertEqual(summary.verdict, "unknown")

    def test_frequent_spikes_are_unstable(self):
        rows = make_rows(
            spikes={i: 6.0 for i in range(100, 1000, 20)})
        summary = audit_gradient_norms("habitual", rows)
        self.assertEqual(summary.verdict, "unstable")
        self.assertGreater(summary.spike_rate_interval[0], 0.01)

    def test_consecutive_spikes_form_one_episode(self):
        rows = make_rows(spikes={500: 6.0, 501: 9.0, 502: 7.0})
        summary = audit_gradient_norms("cluster", rows)
        self.assertEqual(len(summary.episodes), 1)
        episode = summary.episodes[0]
        self.assertEqual(episode.spike_steps, 3)
        self.assertEqual(episode.peak_step, 501)
        self.assertEqual(episode.peak_ratio, 9.0)
        self.assertEqual(summary.spike_steps, 3)

    def test_unrecovered_norm_is_unstable(self):
        # Norm settles at 3x the old baseline: under the spike
        # multiple once the baseline adapts, but never back
        # within recovery range of the episode baseline.
        rows = make_rows(
            norm=lambda i: 3.0 if i > 500 else 1.0,
            spikes={500: 8.0})
        summary = audit_gradient_norms("stuck", rows)
        self.assertEqual(summary.verdict, "unstable")
        self.assertFalse(summary.episodes[0].recovered)
        self.assertIsNone(summary.episodes[0].recovery_steps)

    def test_episode_at_end_of_log_is_censored(self):
        rows = make_rows(spikes={995: 8.0})
        summary = audit_gradient_norms("censored", rows)
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.episodes[0].recovered)
        self.assertEqual(summary.censored_episodes, 1)

    def test_spike_without_loss_is_unknown(self):
        rows = make_rows(spikes={500: 8.0}, loss=None)
        summary = audit_gradient_norms("no-loss", rows)
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.episodes[0].loss_elevation)

    def test_nonfinite_norm_is_diverged(self):
        rows = make_rows(spikes={500: math.inf})
        summary = audit_gradient_norms("inf", rows)
        self.assertEqual(summary.verdict, "diverged")
        self.assertEqual(summary.nonfinite_steps, 1)

    def test_nonfinite_loss_is_diverged(self):
        rows = make_rows(
            losses=lambda i: math.nan if i == 500 else 2.0)
        summary = audit_gradient_norms("nan-loss", rows)
        self.assertEqual(summary.verdict, "diverged")

    def test_long_zero_run_is_unstable(self):
        rows = make_rows(
            norm=lambda i: 0.0 if 500 <= i < 530 else 1.0)
        summary = audit_gradient_norms("frozen", rows)
        self.assertEqual(summary.verdict, "unstable")
        self.assertEqual(summary.longest_zero_run, 30)
        self.assertEqual(summary.zero_steps, 30)

    def test_clip_bound_run_is_unstable(self):
        rows = make_rows(
            norm=2.0,
            clipped=lambda i: i % 2 == 0)
        summary = audit_gradient_norms("clip-bound", rows)
        self.assertEqual(summary.verdict, "unstable")
        self.assertAlmostEqual(summary.clipped_share, 0.5)

    def test_thin_clip_measurement_does_not_gate(self):
        rows = make_rows(
            clipped=lambda i: True if i < 100 else None)
        summary = audit_gradient_norms("thin-clip", rows)
        self.assertEqual(summary.verdict, "stable")
        self.assertEqual(summary.clipped_share, 1.0)
        self.assertEqual(summary.clipped_measured, 100)

    def test_slow_explosion_without_spikes_is_unstable(self):
        # Norm grows 1.5 percent per logged step: no step reaches
        # 5x its trailing median, but the late median dwarfs the
        # early one.
        rows = make_rows(norm=lambda i: 1.015 ** i)
        summary = audit_gradient_norms("slow", rows)
        self.assertEqual(summary.spike_steps, 0)
        self.assertEqual(summary.verdict, "unstable")
        self.assertGreater(summary.growth_ratio, 10.0)

    def test_gradual_drift_within_bounds_is_stable(self):
        rows = make_rows(norm=lambda i: 1.0 + i / 1000.0)
        summary = audit_gradient_norms("drift", rows)
        self.assertEqual(summary.verdict, "stable")
        self.assertLess(summary.growth_ratio, 2.0)

    def test_baseline_adapts_to_regime_change(self):
        # A permanent step to twice the norm after a data phase
        # change never reaches the spike multiple, and the
        # growth ratio stays inside its bound.
        rows = make_rows(
            norm=lambda i: 2.0 if i >= 500 else 1.0)
        summary = audit_gradient_norms("regime", rows)
        self.assertEqual(summary.spike_steps, 0)
        self.assertEqual(summary.verdict, "stable")

    def test_custom_thresholds_change_verdict(self):
        rows = make_rows(spikes={500: 6.0})
        strict = GradientThresholds(spike_ratio=3.0,
                                    severe_ratio=5.0)
        summary = audit_gradient_norms("strict", rows, strict)
        self.assertEqual(summary.verdict, "unstable")
        self.assertEqual(summary.severe_episodes, 1)


class TestGradientReporting(unittest.TestCase):
    def test_planning_floor(self):
        self.assertEqual(steps_needed_for_spike_rate(), 381)
        self.assertGreater(
            steps_needed_for_spike_rate(0.001), 381)
        with self.assertRaises(ValueError):
            steps_needed_for_spike_rate(1.0)

    def test_to_dict_round_trips_episodes(self):
        rows = make_rows(spikes={500: 8.0})
        summary = audit_gradient_norms("dict", rows)
        data = summary.to_dict()
        self.assertEqual(data["verdict"], summary.verdict)
        self.assertEqual(len(data["episodes"]), 1)
        self.assertEqual(data["episodes"][0]["peak_step"], 500)
        self.assertIsInstance(data["spike_rate_interval"], list)

    def test_markdown_names_verdict_and_episode(self):
        rows = make_rows(
            spikes={500: 8.0},
            losses=lambda i: 2.6 if i > 500 else 2.0)
        text = gradient_markdown(
            audit_gradient_norms("damaged", rows))
        self.assertIn("diverged", text)
        self.assertIn("500 to 500", text)
        self.assertIn("spike steps", text)

    def test_reasons_explain_unknown(self):
        summary = audit_gradient_norms("short", make_rows(80))
        self.assertTrue(any("judged steps" in reason
                            for reason in summary.reasons))


if __name__ == "__main__":
    unittest.main()
