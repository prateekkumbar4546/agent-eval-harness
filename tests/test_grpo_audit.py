import math
import random
import unittest
from dataclasses import replace

from agent_eval.grpo_audit import (
    GRPOCompletion,
    aggregate_grpo_loss,
    grpo_kl_estimate,
    grpo_surrogate_loss,
    GRPOGroup,
    GRPOThresholds,
    audit_grpo,
    group_advantages,
    groups_needed_for_fault_tolerance,
    grpo_markdown,
)


def clean_groups(count=32, size=8, normalisation="std", ddof=0):
    groups = []
    for g in range(count):
        rewards = [((g + i * 3) % 5) * 0.25 for i in range(size)]
        if len(set(rewards)) == 1:
            rewards[0] += 0.25
        advantages = group_advantages(
            rewards, normalisation, ddof=ddof)
        members = tuple(
            GRPOCompletion(
                f"c{g}-{i}", rewards[i], advantage=advantages[i],
                length_tokens=100 + i, ratio=1.0, clipped=False,
                kl=0.02, kl_penalty=0.001,
                content_hash=f"h{g}-{i}")
            for i in range(size))
        groups.append(GRPOGroup(
            f"prompt-{g}", members, declared_group_size=size))
    return groups


def replace_member(groups, group_index, member_index, **changes):
    groups = list(groups)
    group = groups[group_index]
    members = list(group.completions)
    members[member_index] = replace(members[member_index], **changes)
    groups[group_index] = GRPOGroup(
        group.prompt_id, tuple(members),
        declared_group_size=group.declared_group_size)
    return groups


class GroupAdvantagesTest(unittest.TestCase):
    def test_std_normalisation(self):
        advantages = group_advantages([0.0, 1.0], epsilon=0.0)
        self.assertAlmostEqual(advantages[0], -1.0)
        self.assertAlmostEqual(advantages[1], 1.0)

    def test_mean_only(self):
        self.assertEqual(
            group_advantages([0.0, 0.5, 1.0], "mean_only"),
            (-0.5, 0.0, 0.5))

    def test_degenerate_group_is_zero(self):
        self.assertEqual(
            group_advantages([1.0, 1.0, 1.0]), (0.0, 0.0, 0.0))

    def test_sample_std_ddof(self):
        population = group_advantages([0.0, 1.0], ddof=0, epsilon=0.0)
        sample = group_advantages([0.0, 1.0], ddof=1, epsilon=0.0)
        self.assertLess(abs(sample[1]), abs(population[1]))

    def test_singleton_is_zero(self):
        self.assertEqual(group_advantages([3.0]), (0.0,))

    def test_bad_inputs_raise(self):
        with self.assertRaises(ValueError):
            group_advantages([])
        with self.assertRaises(ValueError):
            group_advantages([1.0], "median")
        with self.assertRaises(ValueError):
            group_advantages([1.0], ddof=2)
        with self.assertRaises(ValueError):
            group_advantages([float("nan")])


class AuditGrpoTest(unittest.TestCase):
    def test_clean_groups_sound(self):
        summary = audit_grpo(
            "run", clean_groups(), clip_range=(0.8, 1.2),
            kl_coefficient=0.05)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.groups, 32)
        self.assertEqual(summary.completions, 256)
        self.assertEqual(summary.informative_groups, 32)
        self.assertEqual(summary.degenerate_groups, 0)
        self.assertEqual(summary.advantage_mismatches, 0)

    def test_mean_only_recipe_sound(self):
        summary = audit_grpo(
            "run", clean_groups(normalisation="mean_only"),
            normalisation="mean_only")
        self.assertEqual(summary.verdict, "sound")

    def test_wrong_recipe_unsound(self):
        summary = audit_grpo(
            "run", clean_groups(normalisation="mean_only"),
            normalisation="std")
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreater(summary.advantage_mismatches, 0)

    def test_sample_std_claimed_as_population_unsound(self):
        summary = audit_grpo("run", clean_groups(ddof=1), ddof=0)
        self.assertEqual(summary.verdict, "unsound")

    def test_one_advantage_off_unsound(self):
        groups = replace_member(clean_groups(), 0, 0, advantage=5.0)
        summary = audit_grpo("run", groups)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.advantage_mismatches, 1)
        self.assertEqual(summary.groups_with_faults, 1)
        self.assertEqual(summary.worst_groups[0].prompt_id, "prompt-0")

    def test_degenerate_nonzero_advantage_unsound(self):
        groups = clean_groups()
        members = tuple(
            GRPOCompletion(f"d-{i}", 1.0, advantage=0.5)
            for i in range(8))
        groups[0] = GRPOGroup("prompt-0", members,
                              declared_group_size=8)
        summary = audit_grpo("run", groups)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.degenerate_groups, 1)
        self.assertEqual(summary.degenerate_nonzero_advantages, 8)

    def test_degenerate_zero_advantages_reported_not_faulted(self):
        groups = clean_groups()
        members = tuple(
            GRPOCompletion(f"d-{i}", 1.0, advantage=0.0)
            for i in range(8))
        groups[0] = GRPOGroup("prompt-0", members,
                              declared_group_size=8)
        summary = audit_grpo("run", groups)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.degenerate_fraction, 1 / 32)

    def test_degenerate_fraction_gate(self):
        groups = clean_groups()
        for index in range(16):
            members = tuple(
                GRPOCompletion(f"d{index}-{i}", 1.0, advantage=0.0)
                for i in range(8))
            groups[index] = GRPOGroup(
                f"prompt-{index}", members, declared_group_size=8)
        summary = audit_grpo(
            "run", groups,
            thresholds=GRPOThresholds(max_degenerate_fraction=0.25))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.degenerate_fraction, 0.5)

    def test_short_group_unsound(self):
        groups = clean_groups()
        group = groups[0]
        groups[0] = GRPOGroup(
            group.prompt_id, group.completions[:6],
            declared_group_size=8)
        summary = audit_grpo("run", groups)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.group_size_mismatches, 1)

    def test_duplicate_hash_two_rewards_unsound(self):
        groups = clean_groups()
        first = groups[0].completions[0]
        groups = replace_member(
            groups, 0, 1, content_hash=first.content_hash,
            reward=first.reward + 1.0)
        summary = audit_grpo("run", groups)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.duplicate_reward_conflicts, 1)
        self.assertEqual(summary.duplicate_completions, 1)

    def test_exact_duplicates_reported_not_faulted(self):
        groups = clean_groups()
        group = groups[0]
        members = list(group.completions)
        members[1] = GRPOCompletion(
            members[1].completion_id, members[0].reward,
            advantage=members[1].advantage,
            content_hash=members[0].content_hash)
        rewards = [member.reward for member in members]
        advantages = group_advantages(rewards)
        members = [
            GRPOCompletion(
                member.completion_id, member.reward,
                advantage=advantages[i],
                content_hash=member.content_hash)
            for i, member in enumerate(members)]
        groups[0] = GRPOGroup(
            group.prompt_id, tuple(members), declared_group_size=8)
        summary = audit_grpo("run", groups)
        self.assertEqual(summary.duplicate_completions, 1)
        self.assertEqual(summary.duplicate_reward_conflicts, 0)

    def test_clip_flag_disagreement_unsound(self):
        groups = replace_member(
            clean_groups(), 0, 0, ratio=1.5, clipped=False)
        summary = audit_grpo("run", groups, clip_range=(0.8, 1.2))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.clip_flag_mismatches, 1)

    def test_clip_flag_agreement_sound(self):
        groups = replace_member(
            clean_groups(), 0, 0, ratio=1.5, clipped=True)
        summary = audit_grpo("run", groups, clip_range=(0.8, 1.2))
        self.assertEqual(summary.verdict, "sound")

    def test_invalid_ratio_unsound(self):
        groups = replace_member(clean_groups(), 0, 0, ratio=0.0)
        summary = audit_grpo("run", groups)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.invalid_ratios, 1)

    def test_kl_penalty_mismatch_unsound(self):
        groups = replace_member(
            clean_groups(), 0, 0, kl=0.02, kl_penalty=0.01)
        summary = audit_grpo("run", groups, kl_coefficient=0.05)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.kl_penalty_mismatches, 1)

    def test_length_correlation_gate(self):
        groups = []
        for g in range(32):
            rewards = [i * 0.125 for i in range(8)]
            advantages = group_advantages(rewards)
            members = tuple(
                GRPOCompletion(
                    f"c{g}-{i}", rewards[i], advantage=advantages[i],
                    length_tokens=50 + i * 40)
                for i in range(8))
            groups.append(GRPOGroup(f"prompt-{g}", members))
        summary = audit_grpo("run", groups)
        self.assertAlmostEqual(
            summary.length_advantage_correlation, 1.0, places=6)
        gated = audit_grpo(
            "run", groups,
            thresholds=GRPOThresholds(
                max_abs_length_correlation=0.5))
        self.assertEqual(gated.verdict, "unsound")

    def test_thin_evidence_unknown(self):
        summary = audit_grpo("run", clean_groups(count=4))
        self.assertEqual(summary.verdict, "unknown")

    def test_no_normalisation_unknown(self):
        summary = audit_grpo("run", clean_groups(), normalisation=None)
        self.assertEqual(summary.verdict, "unknown")

    def test_missing_advantages_unknown(self):
        groups = replace_member(clean_groups(), 0, 0, advantage=None)
        summary = audit_grpo("run", groups)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.missing_advantages, 1)
        scoped = audit_grpo(
            "run", groups, require_advantages=False)
        self.assertEqual(scoped.verdict, "sound")

    def test_fault_beats_thin_evidence(self):
        groups = replace_member(
            clean_groups(count=4), 0, 0, advantage=9.0)
        summary = audit_grpo("run", groups)
        self.assertEqual(summary.verdict, "unsound")

    def test_all_degenerate_unknown(self):
        groups = [
            GRPOGroup(f"prompt-{g}", tuple(
                GRPOCompletion(f"c{g}-{i}", 1.0, advantage=0.0)
                for i in range(8)))
            for g in range(32)]
        summary = audit_grpo("run", groups)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.informative_groups, 0)

    def test_reward_outlier_reported(self):
        groups = clean_groups()
        rewards = [0.0] * 7 + [10.0]
        advantages = group_advantages(rewards)
        members = tuple(
            GRPOCompletion(f"o-{i}", rewards[i],
                           advantage=advantages[i])
            for i in range(8))
        groups[0] = GRPOGroup("prompt-0", members,
                              declared_group_size=8)
        summary = audit_grpo("run", groups)
        self.assertEqual(summary.reward_outliers, 1)
        self.assertEqual(summary.verdict, "sound")

    def test_validation(self):
        with self.assertRaises(ValueError):
            audit_grpo("", clean_groups())
        with self.assertRaises(ValueError):
            audit_grpo("run", [])
        with self.assertRaises(ValueError):
            audit_grpo("run", clean_groups(), clip_range=(1.2, 0.8))
        with self.assertRaises(ValueError):
            GRPOCompletion("c", float("inf"))
        with self.assertRaises(ValueError):
            GRPOGroup("p", ())
        with self.assertRaises(ValueError):
            GRPOThresholds(max_degenerate_fraction=2.0)
        groups = clean_groups()
        with self.assertRaises(ValueError):
            audit_grpo("run", groups + groups[:1])

    def test_groups_needed_helper(self):
        needed = groups_needed_for_fault_tolerance(0.05)
        self.assertEqual(
            needed, math.ceil(math.log(0.05) / math.log(0.95)))
        with self.assertRaises(ValueError):
            groups_needed_for_fault_tolerance(1.0)

    def test_markdown(self):
        summary = audit_grpo("run", clean_groups())
        text = grpo_markdown(summary)
        self.assertIn("Verdict: **sound**", text)
        self.assertIn("| informative groups | 32 |", text)

def objective_groups(seed=0, count=20, size=4):
    rng = random.Random(seed)
    groups = []
    for g in range(count):
        raw_rewards = [rng.choice([-0.2, 0.0, 0.25, 0.5, 0.75, 1.2])
                       for _ in range(size)]
        rewards = [min(max(value, 0.0), 1.0) for value in raw_rewards]
        if len(set(rewards)) == 1:
            rewards[0] = 1.0 - rewards[0]
            raw_rewards[0] = rewards[0]
        advantages = group_advantages(rewards)
        members = []
        for i in range(size):
            length = 2 + ((g + i) % 4)
            policy = tuple(-0.45 - 0.03 * t for t in range(length))
            behavior = tuple(
                value - (0.35 if (g + i + t) % 5 == 0 else 0.05)
                for t, value in enumerate(policy))
            reference = tuple(value - 0.12 for value in policy)
            token_losses = []
            ratios = []
            for policy_value, behavior_value in zip(policy, behavior):
                ratio = math.exp(policy_value - behavior_value)
                ratios.append(ratio)
                clipped = min(max(ratio, 0.8), 1.2)
                token_losses.append(-min(
                    ratio * advantages[i], clipped * advantages[i]))
            kl = grpo_kl_estimate(policy, reference, "k3")
            members.append(GRPOCompletion(
                f"c{g}-{i}", rewards[i], advantage=advantages[i],
                length_tokens=length,
                ratio=sum(ratios) / len(ratios),
                clipped=not 0.8 <= sum(ratios) / len(ratios) <= 1.2,
                kl=kl, kl_penalty=0.04 * kl,
                content_hash=f"h{g}-{i}",
                prompt_id=f"prompt-{g}",
                policy_logprobs=policy,
                behavior_logprobs=behavior,
                reference_logprobs=reference,
                token_losses=tuple(token_losses),
                recorded_surrogate_loss=(
                    sum(token_losses) / len(token_losses)),
                raw_reward=raw_rewards[i],
                entropy=0.5, recorded_entropy_term=-0.005,
                policy_version=10, behavior_version=9))
        groups.append(GRPOGroup(
            f"prompt-{g}", tuple(members), declared_group_size=size))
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


class GRPOObjectiveTest(unittest.TestCase):
    def test_clean_objective_sound(self):
        groups = objective_groups()
        summary = audit_grpo("run", groups, **objective_kwargs(groups))
        self.assertEqual(summary.verdict, "sound", summary.reasons)
        self.assertIsNotNone(summary.aggregate_loss)

    def test_all_aggregations_sound_on_their_terms(self):
        groups = objective_groups()
        token_losses = [[list(member.token_losses)
                         for member in group.completions]
                        for group in groups]
        for mode in ("token_mean", "sequence_mean", "group_mean",
                     "constant_denominator"):
            kwargs = objective_kwargs(
                groups, loss_aggregation=mode,
                aggregation_constant=8.0,
                recorded_aggregate_loss=aggregate_grpo_loss(
                    token_losses, mode, 8.0))
            summary = audit_grpo("run", groups, **kwargs)
            self.assertEqual(summary.verdict, "sound", (mode, summary.reasons))

    def test_aggregate_helper_arithmetic(self):
        losses = [[[1.0, 3.0], [2.0]], [[4.0]]]
        self.assertAlmostEqual(
            aggregate_grpo_loss(losses, "token_mean"), 2.5)
        self.assertAlmostEqual(
            aggregate_grpo_loss(losses, "sequence_mean"), 8.0 / 3.0)
        self.assertAlmostEqual(
            aggregate_grpo_loss(losses, "group_mean"), 3.0)
        self.assertAlmostEqual(
            aggregate_grpo_loss(
                losses, "constant_denominator", 2.0), 10.0 / 6.0)

    def test_kl_estimators(self):
        policy = (-1.0, -2.0)
        reference = (-1.2, -1.8)
        self.assertAlmostEqual(
            grpo_kl_estimate(policy, reference, "k1"), 0.0)
        self.assertAlmostEqual(
            grpo_kl_estimate(policy, reference, "k2"), 0.02)
        expected_k3 = sum(
            math.exp(r) - 1.0 - r for r in (-0.2, 0.2)) / 2.0
        self.assertAlmostEqual(
            grpo_kl_estimate(policy, reference, "k3"), expected_k3)
        self.assertGreater(expected_k3, 0.0)

    def test_surrogate_token_and_sequence_levels(self):
        policy = (-0.2, -1.4)
        behavior = (-1.0, -1.0)
        token = grpo_surrogate_loss(policy, behavior, 1.0)
        sequence = grpo_surrogate_loss(
            policy, behavior, 1.0, ratio_level="sequence")
        self.assertAlmostEqual(token, -(1.2 + math.exp(-0.4)) / 2.0)
        self.assertAlmostEqual(sequence, -1.2)
        groups = objective_groups()
        member = groups[0].completions[0]
        wrong = replace_member(
            groups, 0, 0,
            recorded_surrogate_loss=grpo_surrogate_loss(
                member.policy_logprobs, member.behavior_logprobs,
                member.advantage, ratio_level="sequence"))
        # Only a fault where the two levels actually differ; force
        # one by checking the summary counter or the clean gap.
        summary = audit_grpo("run", wrong, **objective_kwargs(groups))
        if abs(member.recorded_surrogate_loss
               - wrong[0].completions[0].recorded_surrogate_loss) > 1e-3:
            self.assertEqual(summary.verdict, "unsound")
            self.assertGreaterEqual(summary.surrogate_mismatches, 1)

    def test_singleton_and_prompt_mismatch(self):
        groups = objective_groups()
        singleton = list(groups)
        singleton[0] = GRPOGroup(
            groups[0].prompt_id, groups[0].completions[:1])
        summary = audit_grpo(
            "run", singleton, **objective_kwargs(groups))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.undersized_groups, 1)
        wrong = replace_member(groups, 0, 0, prompt_id="prompt-other")
        summary = audit_grpo("run", wrong, **objective_kwargs(groups))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.prompt_mismatches, 1)

    def test_kl_wrong_estimator_and_sign(self):
        groups = objective_groups()
        member = groups[0].completions[0]
        k1 = grpo_kl_estimate(
            member.policy_logprobs, member.reference_logprobs, "k1")
        wrong = replace_member(
            groups, 0, 0, kl=k1, kl_penalty=0.04 * k1)
        summary = audit_grpo("run", wrong, **objective_kwargs(groups))
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreaterEqual(summary.kl_estimate_mismatches, 1)
        negative = replace_member(
            groups, 0, 0, kl=-0.1, kl_penalty=-0.004)
        summary = audit_grpo(
            "run", negative, **objective_kwargs(groups))
        self.assertEqual(summary.kl_sign_faults, 1)

    def test_aggregation_and_length_bias_claim(self):
        groups = objective_groups()
        token_losses = [[list(member.token_losses)
                         for member in group.completions]
                        for group in groups]
        wrong = objective_kwargs(
            groups, recorded_aggregate_loss=aggregate_grpo_loss(
                token_losses, "sequence_mean"))
        summary = audit_grpo("run", groups, **wrong)
        self.assertEqual(summary.verdict, "unsound")
        self.assertTrue(summary.aggregate_loss_mismatch)
        biased = objective_kwargs(groups, claim_length_unbiased=True)
        summary = audit_grpo("run", groups, **biased)
        self.assertEqual(summary.length_bias_flags, 1)
        self.assertEqual(summary.verdict, "unsound")

    def test_reward_entropy_stale_and_cap(self):
        groups = objective_groups()
        cases = [
            (replace_member(groups, 0, 0, raw_reward=0.1), {}, "unsound"),
            (replace_member(
                groups, 0, 0, recorded_entropy_term=0.005), {}, "unsound"),
            (groups, {"entropy_coefficient": -0.01}, "unsound"),
            (replace_member(groups, 0, 0, behavior_version=5), {},
             "unsound"),
            (replace_member(
                groups, 0, 0,
                behavior_logprobs=tuple(
                    value - 2.0
                    for value in groups[0].completions[0].behavior_logprobs)),
             {}, "unsound"),
        ]
        for mutated, overrides, verdict in cases:
            summary = audit_grpo(
                "run", mutated, **objective_kwargs(groups, **overrides))
            self.assertEqual(summary.verdict, verdict, summary.reasons)
        bounded = audit_grpo(
            "run", groups,
            **objective_kwargs(groups, reward_bounds=(0.0, 0.5)))
        self.assertGreater(bounded.reward_bound_violations, 0)

    def test_missing_objective_records_unknown(self):
        groups = objective_groups()
        missing = replace_member(
            groups, 0, 0, policy_logprobs=None,
            behavior_logprobs=None, reference_logprobs=None,
            token_losses=None, recorded_surrogate_loss=None,
            length_tokens=3)
        summary = audit_grpo(
            "run", missing, **objective_kwargs(groups))
        self.assertEqual(summary.verdict, "unknown")

    def test_seeded_fault_sweep(self):
        def mutate(groups, family):
            member = groups[0].completions[0]
            if family == "prompt":
                return replace_member(
                    groups, 0, 0, prompt_id="prompt-other"), {}
            if family == "surrogate":
                return replace_member(
                    groups, 0, 0,
                    recorded_surrogate_loss=(
                        member.recorded_surrogate_loss + 0.5)), {}
            if family == "kl_estimator":
                k1 = grpo_kl_estimate(
                    member.policy_logprobs,
                    member.reference_logprobs, "k1")
                return replace_member(
                    groups, 0, 0, kl=k1, kl_penalty=0.04 * k1), {}
            if family == "kl_sign":
                return replace_member(
                    groups, 0, 0, kl=-0.1, kl_penalty=-0.004), {}
            if family == "shaping":
                return replace_member(groups, 0, 0, raw_reward=0.1), {}
            if family == "entropy_term":
                return replace_member(
                    groups, 0, 0, recorded_entropy_term=0.005), {}
            if family == "entropy_sign":
                return groups, {"entropy_coefficient": -0.01}
            if family == "stale":
                return replace_member(
                    groups, 0, 0, behavior_version=5), {}
            if family == "ratio_cap":
                return groups, {"importance_ratio_cap": 1.1}
            if family == "length_bias":
                return groups, {"claim_length_unbiased": True}
            if family == "reward_bounds":
                return groups, {"reward_bounds": (0.0, 0.5)}
            if family == "aggregate":
                return groups, {
                    "recorded_aggregate_loss":
                        objective_kwargs(groups)[
                            "recorded_aggregate_loss"] + 0.5}
            raise AssertionError(family)

        families = (
            "prompt", "surrogate", "kl_estimator", "kl_sign",
            "shaping", "entropy_term", "entropy_sign", "stale",
            "ratio_cap", "length_bias", "reward_bounds", "aggregate")
        detected = 0
        clean_false_positives = 0
        for seed in range(10):
            groups = objective_groups(seed=seed)
            clean = audit_grpo(
                "run", groups, **objective_kwargs(groups))
            if clean.verdict != "sound":
                clean_false_positives += 1
            for family in families:
                mutated, overrides = mutate(groups, family)
                summary = audit_grpo(
                    "run", mutated,
                    **objective_kwargs(groups, **overrides))
                if summary.verdict == "unsound":
                    detected += 1
        self.assertEqual(detected, len(families) * 10)
        self.assertEqual(clean_false_positives, 0)


if __name__ == "__main__":
    unittest.main()
