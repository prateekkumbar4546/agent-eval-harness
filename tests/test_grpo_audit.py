import math
import unittest

from agent_eval.grpo_audit import (
    GRPOCompletion,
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
    old = members[member_index]
    fields = {
        "completion_id": old.completion_id,
        "reward": old.reward,
        "advantage": old.advantage,
        "length_tokens": old.length_tokens,
        "ratio": old.ratio,
        "clipped": old.clipped,
        "kl": old.kl,
        "kl_penalty": old.kl_penalty,
        "content_hash": old.content_hash,
    }
    fields.update(changes)
    members[member_index] = GRPOCompletion(**fields)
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


if __name__ == "__main__":
    unittest.main()
