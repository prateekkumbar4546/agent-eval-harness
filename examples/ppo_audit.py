"""PPO audit on constructed RL post-training steps.

Seeded steps for five trajectories of eight steps: what the
recorded losses claim against the recipe that was declared. The
steps are constructed; nothing here ran a model, an environment,
or a trainer. The question is only whether the recorded signal
is the signal the recipe produces.

    PYTHONPATH=src python3 examples/ppo_audit.py
"""

import math
from dataclasses import replace

from agent_eval import (
    PPOStep,
    PPOThresholds,
    approx_kl,
    audit_ppo,
    clipped_surrogate_loss,
    gae_advantages,
    ppo_ratio,
    value_loss,
)

CLIP = 0.2
GAMMA = 0.99
LAMBDA = 0.95
VALUE_CLIP = 0.2
TRAJECTORIES = 5
LENGTH = 8


def make_steps(kind="clean"):
    steps = []
    for traj_index in range(TRAJECTORIES):
        trajectory = []
        for index in range(LENGTH):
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
                done=index == LENGTH - 1,
                next_value=2.0 if index == LENGTH - 1 else None,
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
            step = replace(step, new_logprob=step.old_logprob + delta)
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


def show(label, summary):
    print(f"{label}: {summary.verdict} "
          f"(steps {summary.steps}, "
          f"clip binds {summary.steps_clip_binds}, "
          f"policy loss mismatches "
          f"{summary.policy_loss_mismatches}, "
          f"GAE mismatches {summary.gae_mismatches})")
    for reason in summary.reasons:
        print(f"  {reason}")


def main():
    show("clean recipe", audit(make_steps()))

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
    show("clean batch normalised advantages",
         audit(normalised, normalize_advantages=True))
    show("raw advantages under a normalised claim",
         audit(make_steps(), normalize_advantages=True))

    show("clipping dropped from the surrogate",
         audit(make_steps("unclipped")))
    show("old and new log probability columns swapped",
         audit(make_steps("swapped_columns")))
    show("GAE bootstrapped through the terminal step",
         audit(make_steps("through_terminal")))
    show("gamma and lambda swapped in GAE",
         audit(make_steps("swapped_gamma_lambda")))
    show("value clipping dropped from the value loss",
         audit(make_steps("unclipped_value")))
    show("k1 approximate KL recorded under a k3 claim",
         audit(make_steps("kl_k1_under_k3")))

    small = [
        replace(step, new_logprob=step.old_logprob + 0.01)
        for step in make_steps()]
    small = [
        replace(step, recorded_ratio=ppo_ratio(step),
                recorded_policy_loss=clipped_surrogate_loss(
                    step, CLIP),
                recorded_approx_kl=approx_kl(step))
        for step in small]
    show("clip range never exercised", audit(small))
    show("mean approximate KL bound claimed at 0.001",
         audit(make_steps(),
               thresholds=PPOThresholds(max_mean_approx_kl=0.001)))
    show("eight steps only", audit(make_steps()[:8]))
    show("no clip epsilon declared", audit_ppo(
        "run", make_steps(), gamma=GAMMA, gae_lambda=LAMBDA,
        value_clip_epsilon=VALUE_CLIP))


if __name__ == "__main__":
    main()
