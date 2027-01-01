import math
import unittest
from dataclasses import replace

from agent_eval import (
    PPOStep,
    PPOThresholds,
    approx_kl,
    audit_ppo,
    clipped_surrogate_loss,
    gae_advantages,
    ppo_markdown,
    ppo_ratio,
    steps_needed_for_fault_tolerance,
    value_loss,
)

CLIP = 0.2
GAMMA = 0.99
LAMBDA = 0.95
VALUE_CLIP = 0.2


def make_steps(kind="clean", trajectories=5, length=8):
    steps = []
    for traj_index in range(trajectories):
        trajectory = []
        for index in range(length):
            old_value = 0.4 + 0.1 * ((traj_index + index) % 4)
            reward = 1.0 if index % 3 == 0 else (
                -0.2 if index % 3 == 1 else 0.3)
            trajectory.append(PPOStep(
                f"s-{traj_index}-{index}", f"traj-{traj_index}", index,
                old_logprob=-1.2 - 0.05 * ((traj_index * 3 + index) % 5),
                new_logprob=-1.2,
                advantage=0.0,
                reward=reward,
                old_value=old_value,
                value=old_value,
                done=index == length - 1,
                next_value=2.0 if index == length - 1 else None,
                entropy=0.8))
        if kind == "through_terminal":
            gae = gae_advantages(
                [replace(step, done=False) for step in trajectory],
                GAMMA, LAMBDA)
        elif kind == "swapped_gamma_lambda":
            gae = gae_advantages(trajectory, LAMBDA, GAMMA)
        else:
            gae = gae_advantages(trajectory, GAMMA, LAMBDA)
        for step in trajectory:
            advantage = gae[step.step_id]
            direction = 1.0 if advantage > 0 else -1.0
            move = 0.5 if step.step_index % 2 == 0 else 0.05
            step = replace(
                step, advantage=advantage,
                value=step.old_value + direction * move)
            if step.step_index % 4 == 0:
                delta = 0.35 if advantage > 0 else -0.45
            else:
                delta = 0.05 if advantage > 0 else -0.04
            step = replace(
                step, new_logprob=step.old_logprob + delta)
            ratio = ppo_ratio(step)
            policy_loss = -ratio * step.advantage \
                if kind == "unclipped" \
                else clipped_surrogate_loss(step, CLIP)
            return_value = gae[step.step_id] + step.old_value
            step_value_loss = (step.value - return_value) ** 2 \
                if kind == "unclipped_value" \
                else value_loss(step, return_value, VALUE_CLIP)
            steps.append(replace(
                step,
                recorded_ratio=ratio,
                recorded_policy_loss=policy_loss,
                recorded_gae=gae[step.step_id],
                recorded_value_loss=step_value_loss,
                recorded_approx_kl=approx_kl(
                    step, "k1" if kind == "kl_k1_under_k3" else "k3")))
    if kind == "swapped_columns":
        steps = [
            replace(step, old_logprob=step.new_logprob,
                    new_logprob=step.old_logprob)
            for step in steps]
    return steps


def audit(steps, **overrides):
    recipe = {
        "clip_epsilon": CLIP,
        "gamma": GAMMA,
        "gae_lambda": LAMBDA,
        "value_clip_epsilon": VALUE_CLIP,
    }
    recipe.update(overrides)
    return audit_ppo("run", steps, **recipe)


class TestPPOAudit(unittest.TestCase):
    def test_clean_steps_read_sound(self):
        summary = audit(make_steps())
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.steps, 40)
        self.assertEqual(summary.trajectories, 5)
        self.assertEqual(summary.terminal_steps, 5)
        self.assertEqual(summary.policy_loss_mismatches, 0)
        self.assertEqual(summary.gae_mismatches, 0)
        self.assertEqual(summary.steps_outside_clip, 10)
        self.assertEqual(summary.steps_clip_binds, 10)
        self.assertEqual(summary.clip_fraction, 0.25)

    def test_unclipped_surrogate_reads_unsound(self):
        summary = audit(make_steps("unclipped"))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.policy_loss_mismatches, 10)
        self.assertGreater(summary.max_policy_loss_error, 0.5)

    def test_swapped_old_and_new_columns_read_unsound(self):
        summary = audit(make_steps("swapped_columns"))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.ratio_mismatches, 40)
        self.assertEqual(summary.policy_loss_mismatches, 40)

    def test_bootstrap_through_terminal_reads_unsound(self):
        summary = audit(make_steps("through_terminal"))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.gae_mismatches, 40)
        self.assertGreater(summary.max_gae_error, 1.9)

    def test_swapped_gamma_and_lambda_read_unsound(self):
        summary = audit(make_steps("swapped_gamma_lambda"))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.gae_mismatches, 35)
        self.assertGreater(summary.max_gae_error, 0.13)

    def test_unclipped_value_loss_reads_unsound(self):
        summary = audit(make_steps("unclipped_value"))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.value_loss_mismatches, 14)
        self.assertGreater(summary.max_value_loss_error, 1.1)

    def test_k1_recorded_under_k3_claim_reads_unsound(self):
        summary = audit(make_steps("kl_k1_under_k3"))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.approx_kl_mismatches, 40)
        self.assertGreater(summary.max_approx_kl_error, 0.4)

    def test_k1_claim_accepts_k1_recording(self):
        summary = audit(
            make_steps("kl_k1_under_k3"), kl_estimator="k1")
        self.assertEqual(summary.verdict, "sound")

    def test_normalised_advantages_read_sound(self):
        steps = make_steps()
        values = [step.advantage for step in steps]
        mean = sum(values) / len(values)
        spread = math.sqrt(
            sum((value - mean) ** 2 for value in values)
            / (len(values) - 1))
        normalised = [
            replace(step, advantage=(step.advantage - mean)
                    / (spread + 1e-8))
            for step in steps]
        normalised = [
            replace(step, recorded_policy_loss=clipped_surrogate_loss(
                step, CLIP))
            for step in normalised]
        summary = audit(normalised, normalize_advantages=True)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.advantage_mismatches, 0)

    def test_raw_advantages_under_normalised_claim_read_unsound(self):
        summary = audit(make_steps(), normalize_advantages=True)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.advantage_mismatches, 40)

    def test_thin_steps_read_unknown(self):
        summary = audit(make_steps()[:8])
        self.assertEqual(summary.verdict, "unknown")

    def test_no_clip_declared_reads_unknown(self):
        summary = audit_ppo(
            "run", make_steps(), gamma=GAMMA, gae_lambda=LAMBDA,
            value_clip_epsilon=VALUE_CLIP)
        self.assertEqual(summary.verdict, "unknown")

    def test_clip_never_exercised_reads_unknown(self):
        steps = [
            replace(step, new_logprob=step.old_logprob + 0.01)
            for step in make_steps()]
        steps = [
            replace(step, recorded_ratio=ppo_ratio(step),
                    recorded_policy_loss=clipped_surrogate_loss(
                        step, CLIP),
                    recorded_approx_kl=approx_kl(step))
            for step in steps]
        self.assertEqual(audit(steps).verdict, "unknown")
        opted_out = audit(
            steps, thresholds=PPOThresholds(
                require_clip_exercised=False))
        self.assertEqual(opted_out.verdict, "sound")

    def test_missing_bootstrap_reads_unknown(self):
        steps = make_steps()
        steps = [
            replace(step, done=False, next_value=None)
            if step.step_index == 7 else step
            for step in steps]
        summary = audit(steps)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.missing_bootstrap_trajectories, 5)

    def test_missing_recorded_losses_read_unknown(self):
        steps = [
            replace(step, recorded_ratio=None,
                    recorded_policy_loss=None)
            for step in make_steps()]
        self.assertEqual(audit(steps).verdict, "unknown")
        self.assertEqual(
            audit(steps, require_recorded=False).verdict, "sound")

    def test_bootstrap_disagreeing_with_next_step_reads_unsound(self):
        steps = make_steps()
        steps[0] = replace(steps[0], next_value=9.0)
        summary = audit(steps)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.bootstrap_mismatches, 1)

    def test_trajectory_gap_reads_unsound(self):
        steps = [step for step in make_steps()
                 if not (step.trajectory_id == "traj-0"
                         and step.step_index == 3)]
        summary = audit(steps)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.trajectory_gaps, 1)

    def test_invalid_values_read_unsound(self):
        steps = make_steps()
        steps[0] = replace(steps[0], new_logprob=0.5)
        steps[1] = replace(steps[1], entropy=-1.0)
        summary = audit(steps)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreaterEqual(summary.invalid_values, 2)

    def test_claimed_kl_bound_is_gated(self):
        summary = audit(
            make_steps(),
            thresholds=PPOThresholds(max_mean_approx_kl=0.001))
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.mean_approx_kl, 0.001)

    def test_claimed_clip_fraction_bound_is_gated(self):
        summary = audit(
            make_steps(),
            thresholds=PPOThresholds(max_clip_fraction=0.1))
        self.assertEqual(summary.verdict, "unsound")

    def test_helpers(self):
        step = make_steps()[0]
        self.assertAlmostEqual(
            ppo_ratio(step),
            math.exp(step.new_logprob - step.old_logprob))
        self.assertGreaterEqual(approx_kl(step, "k3"), 0.0)
        self.assertAlmostEqual(
            approx_kl(step, "k1"),
            step.old_logprob - step.new_logprob)
        self.assertEqual(steps_needed_for_fault_tolerance(0.05), 59)
        with self.assertRaises(ValueError):
            approx_kl(step, "k2")
        with self.assertRaises(ValueError):
            clipped_surrogate_loss(step, 1.5)
        with self.assertRaises(ValueError):
            gae_advantages(make_steps(), gamma=1.5)

    def test_gae_cuts_at_terminal(self):
        trajectory = [
            PPOStep("a", "t", 0, -1.0, -1.0, 0.0, 1.0, 0.0, 0.0,
                    done=True, next_value=100.0),
            PPOStep("b", "t", 1, -1.0, -1.0, 0.0, 2.0, 0.0, 0.0,
                    done=True),
        ]
        advantages = gae_advantages(trajectory, 0.99, 0.95)
        self.assertEqual(advantages["a"], 1.0)
        self.assertEqual(advantages["b"], 2.0)

    def test_value_loss_clipping_is_pessimistic(self):
        step = PPOStep("a", "t", 0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.5)
        self.assertAlmostEqual(value_loss(step, 1.0), 0.25)
        self.assertAlmostEqual(value_loss(step, 1.0, 0.2), 0.64)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            audit_ppo("run", [], clip_epsilon=CLIP)
        with self.assertRaises(ValueError):
            audit(make_steps(), clip_epsilon=0.0)
        with self.assertRaises(ValueError):
            PPOStep("a", "t", -1, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            PPOStep("a", "t", 0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0,
                    done="yes")
        steps = make_steps()
        steps[1] = replace(steps[1], step_id=steps[0].step_id)
        with self.assertRaises(ValueError):
            audit(steps)

    def test_markdown_renders(self):
        text = ppo_markdown(audit(make_steps()))
        self.assertIn("Verdict: **sound**", text)
        self.assertIn("clip fraction", text)


if __name__ == "__main__":
    unittest.main()
