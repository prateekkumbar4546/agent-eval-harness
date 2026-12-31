"""GRPO advantage audit on constructed post-training groups.

Seeded groups of 32 prompts with 8 sampled completions each: what
the recorded advantages claim against the group-relative recipe
that was declared. The groups are constructed; nothing here ran a
model or a trainer. The question is only whether the recorded
signal is the signal the recipe produces.

    PYTHONPATH=src python3 examples/grpo_audit.py
"""

import random
from dataclasses import replace

from agent_eval import (
    GRPOCompletion,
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


if __name__ == "__main__":
    main()
