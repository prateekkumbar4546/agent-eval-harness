"""DPO preference pair audit on constructed post-training pairs.

Seeded pairs for 40 prompts: what the recorded margins claim
against the recipe that was declared. The pairs are constructed;
nothing here ran a model or a trainer. The question is only whether
the recorded signal is the signal the recipe produces.

    PYTHONPATH=src python3 examples/dpo_audit.py
"""

import random
from dataclasses import replace

from agent_eval import (
    DPOThresholds,
    PreferencePair,
    audit_dpo,
    implicit_rewards,
    pair_margin,
    preference_loss,
)

rng = random.Random(11)
PROMPTS = 40
BETA = 0.1


def make_pairs(beta=BETA, loss_type="sigmoid", gamma=0.0):
    pairs = []
    for index in range(PROMPTS):
        chosen_length = rng.randint(40, 90)
        rejected_length = rng.randint(40, 90)
        pair = PreferencePair(
            f"pair-{index}", f"prompt-{index}",
            chosen_policy_logp=-0.40 * chosen_length + rng.uniform(0, 4),
            rejected_policy_logp=-0.65 * rejected_length,
            chosen_reference_logp=-0.55 * chosen_length,
            rejected_reference_logp=-0.58 * rejected_length,
            chosen_length_tokens=chosen_length,
            rejected_length_tokens=rejected_length,
            chosen_hash=f"chosen-{index}",
            rejected_hash=f"rejected-{index}")
        margin = pair_margin(pair, beta, loss_type, gamma)
        updates = {
            "recorded_margin": margin,
            "recorded_loss": preference_loss(margin),
        }
        if loss_type == "sigmoid":
            chosen_reward, rejected_reward = implicit_rewards(pair, beta)
            updates["recorded_chosen_reward"] = chosen_reward
            updates["recorded_rejected_reward"] = rejected_reward
        pairs.append(replace(pair, **updates))
    return pairs


def show(label, summary):
    print(f"{label}: {summary.verdict} "
          f"(informative {summary.informative_pairs}, "
          f"margin accuracy {summary.margin_accuracy}, "
          f"margin mismatches {summary.margin_mismatches})")
    for reason in summary.reasons:
        print(f"  {reason}")


def main():
    show("clean sigmoid recipe",
         audit_dpo("clean", make_pairs(), beta=BETA))
    show("clean simpo recipe", audit_dpo(
        "simpo", make_pairs(beta=2.0, loss_type="simpo", gamma=0.3),
        beta=2.0, loss_type="simpo", gamma=0.3))
    show("beta 0.3 recorded, beta 0.1 claimed",
         audit_dpo("wrong-beta", make_pairs(beta=0.3), beta=BETA))

    swapped = make_pairs()
    first = swapped[0]
    swapped[0] = replace(
        first,
        chosen_policy_logp=first.rejected_policy_logp,
        rejected_policy_logp=first.chosen_policy_logp,
        chosen_reference_logp=first.rejected_reference_logp,
        rejected_reference_logp=first.chosen_reference_logp)
    show("chosen and rejected columns swapped after logging",
         audit_dpo("swapped", swapped, beta=BETA))

    identical = make_pairs()
    identical[0] = replace(
        identical[0], rejected_hash=identical[0].chosen_hash)
    show("identical pair with differing log probabilities",
         audit_dpo("identical", identical, beta=BETA))

    reversed_pairs = make_pairs()
    first = reversed_pairs[0]
    reversed_pairs.append(replace(
        first, pair_id="pair-reversed",
        chosen_hash=first.rejected_hash,
        rejected_hash=first.chosen_hash))
    show("same pair recorded with labels both ways",
         audit_dpo("reversed", reversed_pairs, beta=BETA))

    sum_pairs = []
    for pair in make_pairs(beta=2.0, loss_type="simpo", gamma=0.3):
        raw = 2.0 * (pair.chosen_policy_logp
                     - pair.rejected_policy_logp) - 0.5
        sum_pairs.append(replace(pair, recorded_margin=raw))
    show("sum log probabilities under a simpo claim", audit_dpo(
        "sum-not-average", sum_pairs, beta=2.0, loss_type="simpo",
        gamma=0.3))

    show("accuracy bound claimed on clean pairs", audit_dpo(
        "accuracy", make_pairs(), beta=BETA,
        thresholds=DPOThresholds(min_margin_accuracy=0.8)))
    show("eight pairs only",
         audit_dpo("thin", make_pairs()[:8], beta=BETA))
    show("no beta declared", audit_dpo("undeclared", make_pairs()))


if __name__ == "__main__":
    main()
