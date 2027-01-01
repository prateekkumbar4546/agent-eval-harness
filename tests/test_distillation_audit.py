import math
import unittest
from dataclasses import replace

from agent_eval import (
    DistillationPosition,
    DistillationThresholds,
    audit_distillation,
    distillation_kl,
    distillation_loss,
    distillation_markdown,
    positions_needed_for_fault_tolerance,
    tempered_logprob_distribution,
)

TEMPERATURE = 2.0


def log_softmax(values):
    peak = max(values)
    total = peak + math.log(sum(math.exp(v - peak) for v in values))
    return tuple(v - total for v in values)


def make_positions(count=40, temperature=TEMPERATURE,
                   direction="forward", alpha=1.0, scale=None):
    positions = []
    for index in range(count):
        teacher_logits = [
            3.0 - 0.8 * k + 0.05 * ((index + k) % 3) for k in range(6)]
        student_logits = [
            1.2 - 0.15 * k + 0.04 * ((index * 2 + k) % 4)
            for k in range(6)]
        position = DistillationPosition(
            f"pos-{index}", f"seq-{index // 8}",
            teacher_logps=log_softmax(teacher_logits),
            student_logps=log_softmax(student_logits),
            candidate_ids=tuple(range(100, 106)),
            hard_label_ce=0.3 + 0.01 * (index % 5))
        loss = distillation_loss(
            position, temperature, direction, alpha)
        if scale is not None:
            loss = scale * distillation_kl(
                position, temperature, direction)
        positions.append(replace(
            position, recorded_loss=loss,
            recorded_kl=distillation_kl(
                position, temperature, direction)))
    return positions


class TestDistillationAudit(unittest.TestCase):
    def test_clean_forward_positions_read_sound(self):
        summary = audit_distillation(
            "run", make_positions(), temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.informative_positions, 40)
        self.assertEqual(summary.loss_mismatches, 0)
        self.assertEqual(summary.top1_agreement, 1.0)

    def test_clean_reverse_positions_read_sound(self):
        positions = make_positions(direction="reverse")
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE,
            direction="reverse")
        self.assertEqual(summary.verdict, "sound")

    def test_clean_blended_positions_read_sound(self):
        positions = make_positions(alpha=0.7)
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE, alpha=0.7)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.missing_hard_label, 0)

    def test_missing_temperature_square_reads_unsound(self):
        # Losses recorded as the bare divergence, with no square of
        # the temperature, under a temperature two claim.
        positions = make_positions(scale=1.0)
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.loss_mismatches, 40)
        self.assertGreater(summary.max_loss_error, 0.01)

    def test_untempered_loss_under_tempered_claim_reads_unsound(self):
        positions = make_positions(temperature=1.0)
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.loss_mismatches, 40)

    def test_reverse_kl_under_forward_claim_reads_unsound(self):
        positions = make_positions(direction="reverse")
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.loss_mismatches, 40)
        self.assertEqual(summary.kl_mismatches, 40)

    def test_dropped_hard_label_term_reads_unsound(self):
        positions = make_positions(alpha=1.0)
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE, alpha=0.7)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.loss_mismatches, 40)

    def test_swapped_teacher_and_student_keep_stale_loss(self):
        positions = make_positions()
        first = positions[0]
        positions[0] = replace(
            first, teacher_logps=first.student_logps,
            student_logps=first.teacher_logps)
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.loss_mismatches, 1)
        self.assertEqual(summary.worst_positions[0].position_id, "pos-0")

    def test_stale_recorded_kl_reads_unsound(self):
        positions = make_positions()
        positions[3] = replace(positions[3], recorded_kl=0.5)
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.kl_mismatches, 1)

    def test_positive_logp_is_a_fault(self):
        positions = make_positions()
        bad = list(positions[0].teacher_logps)
        bad[0] = 0.5
        positions[0] = replace(
            positions[0], teacher_logps=tuple(bad))
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreaterEqual(summary.invalid_values, 1)

    def test_support_mass_above_one_is_a_fault(self):
        positions = make_positions()
        positions[0] = replace(
            positions[0],
            teacher_logps=tuple(math.log(0.4) for _ in range(6)))
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreaterEqual(summary.invalid_values, 1)

    def test_negative_hard_label_ce_is_a_fault(self):
        positions = make_positions(alpha=0.7)
        positions[0] = replace(positions[0], hard_label_ce=-1.0)
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE, alpha=0.7)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreaterEqual(summary.invalid_values, 1)

    def test_duplicate_candidate_is_a_fault(self):
        positions = make_positions()
        positions[0] = replace(
            positions[0], candidate_ids=(100, 100, 102, 103, 104, 105))
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.duplicate_candidate_positions, 1)

    def test_single_candidate_positions_are_not_informative(self):
        positions = make_positions()
        for index in range(10):
            positions[index] = DistillationPosition(
                f"pos-{index}", "seq-0",
                teacher_logps=(math.log(0.9),),
                student_logps=(math.log(0.8),),
                recorded_loss=0.0, recorded_kl=0.0)
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(summary.single_candidate_positions, 10)
        self.assertEqual(summary.informative_positions, 30)
        self.assertEqual(summary.verdict, "unknown")

    def test_no_temperature_reads_unknown(self):
        summary = audit_distillation("run", make_positions())
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.mean_kl)

    def test_missing_hard_label_under_blend_reads_unknown(self):
        positions = [
            replace(position, hard_label_ce=None)
            for position in make_positions(alpha=0.7)]
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE, alpha=0.7)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.missing_hard_label, 40)
        self.assertEqual(summary.informative_positions, 0)

    def test_missing_recorded_reads_unknown_unless_scoped_out(self):
        positions = [
            replace(position, recorded_loss=None, recorded_kl=None)
            for position in make_positions()]
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "unknown")
        scoped = audit_distillation(
            "run", positions, temperature=TEMPERATURE,
            require_recorded=False)
        self.assertEqual(scoped.verdict, "sound")

    def test_thin_evidence_reads_unknown(self):
        summary = audit_distillation(
            "run", make_positions(8), temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.informative_positions, 8)

    def test_evidence_floor_boundary(self):
        at_floor = audit_distillation(
            "run", make_positions(32), temperature=TEMPERATURE)
        self.assertEqual(at_floor.verdict, "sound")
        below_floor = audit_distillation(
            "run", make_positions(31), temperature=TEMPERATURE)
        self.assertEqual(below_floor.verdict, "unknown")

    def test_proven_fault_reads_unsound_below_the_floor(self):
        positions = make_positions(4)
        positions[0] = replace(positions[0], recorded_loss=99.0)
        summary = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(summary.verdict, "unsound")

    def test_loss_tolerance_boundary(self):
        positions = make_positions()
        first = positions[0]
        positions[0] = replace(
            first, recorded_loss=first.recorded_loss + 0.0005)
        within = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(within.verdict, "sound")
        positions[0] = replace(
            first, recorded_loss=first.recorded_loss + 0.01)
        beyond = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(beyond.verdict, "unsound")
        self.assertEqual(beyond.loss_mismatches, 1)

    def test_support_mass_gated_only_when_claimed(self):
        positions = []
        for index in range(40):
            teacher = tuple(
                value + math.log(0.5)
                for value in log_softmax(
                    [3.0 - 0.8 * k for k in range(6)]))
            student = tuple(
                value + math.log(0.5)
                for value in log_softmax(
                    [1.2 - 0.15 * k for k in range(6)]))
            position = DistillationPosition(
                f"pos-{index}", f"seq-{index}",
                teacher_logps=teacher, student_logps=student)
            positions.append(replace(
                position,
                recorded_loss=distillation_loss(
                    position, TEMPERATURE),
                recorded_kl=distillation_kl(position, TEMPERATURE)))
        unclaimed = audit_distillation(
            "run", positions, temperature=TEMPERATURE)
        self.assertEqual(unclaimed.verdict, "sound")
        self.assertAlmostEqual(
            unclaimed.mean_teacher_support_mass, 0.5, places=6)
        claimed = audit_distillation(
            "run", positions, temperature=TEMPERATURE,
            thresholds=DistillationThresholds(
                min_teacher_support_mass=0.9))
        self.assertEqual(claimed.verdict, "unsound")

    def test_top1_agreement_and_mean_kl_gated_when_claimed(self):
        positions = make_positions()
        claimed = audit_distillation(
            "run", positions, temperature=TEMPERATURE,
            thresholds=DistillationThresholds(
                min_top1_agreement=0.9, max_mean_kl=1.0))
        self.assertEqual(claimed.verdict, "sound")
        tight = audit_distillation(
            "run", positions, temperature=TEMPERATURE,
            thresholds=DistillationThresholds(max_mean_kl=0.0001))
        self.assertEqual(tight.verdict, "unsound")

    def test_tempered_logprob_distribution_values(self):
        distribution = tempered_logprob_distribution(
            (math.log(0.7), math.log(0.3)), 1.0)
        self.assertAlmostEqual(distribution[0], 0.7)
        self.assertAlmostEqual(sum(distribution), 1.0)
        softened = tempered_logprob_distribution(
            (math.log(0.7), math.log(0.3)), 2.0)
        self.assertLess(softened[0], 0.7)
        self.assertGreater(softened[0], 0.5)

    def test_kl_and_loss_helpers(self):
        position = DistillationPosition(
            "pos", "seq",
            teacher_logps=(math.log(0.7), math.log(0.3)),
            student_logps=(math.log(0.5), math.log(0.5)),
            hard_label_ce=0.4)
        self.assertAlmostEqual(
            distillation_kl(position, 1.0),
            0.7 * math.log(0.7 / 0.5) + 0.3 * math.log(0.3 / 0.5))
        self.assertAlmostEqual(
            distillation_loss(position, 2.0),
            4.0 * distillation_kl(position, 2.0))
        self.assertAlmostEqual(
            distillation_loss(position, 2.0, alpha=0.5),
            0.5 * 4.0 * distillation_kl(position, 2.0) + 0.5 * 0.4)
        identical = replace(
            position, student_logps=position.teacher_logps)
        self.assertAlmostEqual(distillation_kl(identical, 2.0), 0.0)
        with self.assertRaises(ValueError):
            distillation_loss(
                replace(position, hard_label_ce=None), 2.0, alpha=0.5)

    def test_positions_needed_helper(self):
        self.assertEqual(
            positions_needed_for_fault_tolerance(0.05), 59)
        with self.assertRaises(ValueError):
            positions_needed_for_fault_tolerance(1.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            DistillationPosition("", "seq", (-1.0,), (-1.0,))
        with self.assertRaises(ValueError):
            DistillationPosition(
                "pos", "seq", (float("nan"),), (-1.0,))
        with self.assertRaises(ValueError):
            DistillationPosition(
                "pos", "seq", (-1.0, -2.0), (-1.0,))
        with self.assertRaises(ValueError):
            DistillationPosition("pos", "seq", (), ())
        with self.assertRaises(ValueError):
            DistillationPosition(
                "pos", "seq", (-1.0,), (-1.0,), candidate_ids=(1, 2))
        with self.assertRaises(ValueError):
            DistillationPosition(
                "pos", "seq", (-1.0,), (-1.0,), candidate_ids=(-1,))
        with self.assertRaises(ValueError):
            DistillationThresholds(min_top1_agreement=1.5)
        with self.assertRaises(ValueError):
            DistillationThresholds(max_mean_kl=-1.0)
        with self.assertRaises(ValueError):
            audit_distillation("run", [], temperature=TEMPERATURE)
        with self.assertRaises(ValueError):
            audit_distillation(
                "run", make_positions(2), temperature=0.0)
        with self.assertRaises(ValueError):
            audit_distillation(
                "run", make_positions(2), temperature=TEMPERATURE,
                direction="sideways")
        with self.assertRaises(ValueError):
            audit_distillation(
                "run", make_positions(2), temperature=TEMPERATURE,
                alpha=1.5)
        positions = make_positions(2)
        positions[1] = replace(
            positions[1], position_id=positions[0].position_id)
        with self.assertRaises(ValueError):
            audit_distillation(
                "run", positions, temperature=TEMPERATURE)

    def test_markdown(self):
        text = distillation_markdown(audit_distillation(
            "run", make_positions(), temperature=TEMPERATURE))
        self.assertIn("## Distillation audit: run", text)
        self.assertIn("**sound**", text)
        self.assertIn("| top-one agreement | 1.0000 |", text)


if __name__ == "__main__":
    unittest.main()
