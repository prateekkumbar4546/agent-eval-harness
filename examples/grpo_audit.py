"""GRPO advantage and objective audit on constructed groups.

Seeded groups of 32 prompts with 8 sampled completions each: what
the recorded advantages claim against the group-relative recipe
that was declared. The groups are constructed; nothing here ran a
model or a trainer. The question is only whether the recorded
signal is the signal the recipe produces.

    PYTHONPATH=src python3 examples/grpo_audit.py
"""

import math
import random
from dataclasses import replace

from agent_eval import (
    GRPOCompletion,
    aggregate_grpo_loss,
    grpo_kl_estimate,
    GRPOGroup,
    GRPOThresholds,
    audit_grpo,
    group_advantages,
)

rng = random.Random(7)
PROMPTS = 32
GROUP_SIZE = 8


def make_groups(normalisation="std", degenerate_prompts=0):
    groups = []
    for index in range(PROMPTS):
        if index < degenerate_prompts:
            rewards = [1.0] * GROUP_SIZE
        else:
            rewards = [
                1.0 if rng.random() < 0.4 else 0.0
                for _ in range(GROUP_SIZE)]
            if len(set(rewards)) == 1:
                rewards[0] = 1.0 - rewards[0]
        advantages = group_advantages(rewards, normalisation)
        members = tuple(
            GRPOCompletion(
                f"prompt-{index}-sample-{i}", rewards[i],
                advantage=advantages[i],
                length_tokens=80 + rng.randint(0, 120),
                ratio=1.0, clipped=False, kl=0.02, kl_penalty=0.001,
                content_hash=f"prompt-{index}-text-{i}")
            for i in range(GROUP_SIZE))
        groups.append(GRPOGroup(
            f"prompt-{index}", members,
            declared_group_size=GROUP_SIZE))
    return groups


def make_objective_groups():
    """Groups carrying per token objective records."""
    groups = []
    for group in make_groups():
        members = []
        for index, member in enumerate(group.completions):
            length = 2 + (index % 4)
            policy = tuple(-0.45 - 0.03 * t for t in range(length))
            behavior = tuple(
                value - 0.35 if t == 0 else value - 0.05
                for t, value in enumerate(policy))
            reference = tuple(value - 0.12 for value in policy)
            token_losses = []
            ratios = []
            for policy_value, behavior_value in zip(policy, behavior):
                ratio = math.exp(policy_value - behavior_value)
                ratios.append(ratio)
                clipped = min(max(ratio, 0.8), 1.2)
                token_losses.append(-min(
                    ratio * member.advantage,
                    clipped * member.advantage))
            kl = grpo_kl_estimate(policy, reference, "k3")
            members.append(replace(
                member, length_tokens=length,
                ratio=sum(ratios) / len(ratios),
                clipped=not 0.8 <= sum(ratios) / len(ratios) <= 1.2,
                kl=kl, kl_penalty=0.04 * kl,
                prompt_id=group.prompt_id,
                policy_logprobs=policy, behavior_logprobs=behavior,
                reference_logprobs=reference,
                token_losses=tuple(token_losses),
                recorded_surrogate_loss=(
                    sum(token_losses) / len(token_losses)),
                raw_reward=member.reward, entropy=0.5,
                recorded_entropy_term=-0.005,
                policy_version=10, behavior_version=9))
        groups.append(replace(group, completions=tuple(members)))
    return groups


def objective_kwargs(groups, **overrides):
    token_losses = [[list(member.token_losses)
                     for member in group.completions]
                    for group in groups]
    kwargs = dict(
        clip_range=(0.8, 1.2), kl_coefficient=0.04,
        kl_estimator="k3", loss_aggregation="token_mean",
        recorded_aggregate_loss=aggregate_grpo_loss(
            token_losses, "token_mean"),
        reward_bounds=(0.0, 1.0), reward_clip_bounds=(0.0, 1.0),
        entropy_coefficient=0.01, max_policy_staleness=2,
        importance_ratio_cap=3.0, require_objective_records=True)
    kwargs.update(overrides)
    return kwargs


def show(label, summary):
    print(f"{label}: {summary.verdict} "
          f"(informative {summary.informative_groups}, "
          f"degenerate {summary.degenerate_groups}, "
          f"advantage mismatches {summary.advantage_mismatches})")
    for reason in summary.reasons:
        print(f"  {reason}")


def main():
    clean = make_groups()
    show("clean std recipe", audit_grpo(
        "clean", clean, clip_range=(0.8, 1.2), kl_coefficient=0.05))
    show("mean only recipe", audit_grpo(
        "mean-only", make_groups("mean_only"),
        normalisation="mean_only"))
    show("mean only recorded, std claimed", audit_grpo(
        "wrong-recipe", make_groups("mean_only"),
        normalisation="std"))

    stale = make_groups(degenerate_prompts=4)
    members = list(stale[0].completions)
    members[0] = replace(members[0], advantage=0.75)
    stale[0] = replace(stale[0], completions=tuple(members))
    show("stale advantage in a degenerate group",
         audit_grpo("stale", stale))

    short = make_groups()
    short[0] = replace(
        short[0], completions=short[0].completions[:6])
    show("two completions dropped", audit_grpo("short", short))

    unclipped = make_groups()
    members = list(unclipped[0].completions)
    members[0] = replace(members[0], ratio=1.6, clipped=False)
    unclipped[0] = replace(unclipped[0], completions=tuple(members))
    show("ratio past the clip range, flag says no", audit_grpo(
        "unclipped", unclipped, clip_range=(0.8, 1.2)))

    half_degenerate = make_groups(degenerate_prompts=16)
    show("half the groups degenerate, bound claimed", audit_grpo(
        "degenerate", half_degenerate,
        thresholds=GRPOThresholds(max_degenerate_fraction=0.25)))
    show("four prompts only", audit_grpo("thin", make_groups()[:4]))
    show("no recipe declared", audit_grpo(
        "undeclared", make_groups(), normalisation=None))

    objective = make_objective_groups()
    show("clean objective records", audit_grpo(
        "objective", objective, **objective_kwargs(objective)))
    members = list(objective[0].completions)
    members[0] = replace(
        members[0], recorded_surrogate_loss=(
            members[0].recorded_surrogate_loss + 0.5))
    wrong_surrogate = list(objective)
    wrong_surrogate[0] = replace(
        objective[0], completions=tuple(members))
    show("surrogate past the clipped value", audit_grpo(
        "surrogate", wrong_surrogate,
        **objective_kwargs(objective)))
    token_losses = [[list(member.token_losses)
                     for member in group.completions]
                    for group in objective]
    show("sequence mean recorded, token mean claimed", audit_grpo(
        "aggregate", objective, **objective_kwargs(
            objective, recorded_aggregate_loss=aggregate_grpo_loss(
                token_losses, "sequence_mean"))))
    show("token mean claimed length unbiased", audit_grpo(
        "length-bias", objective, **objective_kwargs(
            objective, claim_length_unbiased=True)))
    show("negative entropy coefficient", audit_grpo(
        "entropy", objective, **objective_kwargs(
            objective, entropy_coefficient=-0.01)))


if __name__ == "__main__":
    main()
