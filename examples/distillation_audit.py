"""Distillation audit on constructed post-training positions.

Seeded positions for 40 recorded positions: what the recorded
losses claim against the recipe that was declared. The positions
are constructed; nothing here ran a model or a trainer. The
question is only whether the recorded signal is the signal the
recipe produces.

    PYTHONPATH=src python3 examples/distillation_audit.py
"""

import math
import random
from dataclasses import replace

from agent_eval import (
    DistillationPosition,
    DistillationThresholds,
    audit_distillation,
    distillation_kl,
    distillation_loss,
)

rng = random.Random(11)
POSITIONS = 40
TEMPERATURE = 2.0


def log_softmax(values):
    peak = max(values)
    total = peak + math.log(sum(math.exp(v - peak) for v in values))
    return tuple(v - total for v in values)


def make_positions(temperature=TEMPERATURE, direction="forward",
                   alpha=1.0, scale=None, support_mass=1.0):
    positions = []
    for index in range(POSITIONS):
        teacher_logits = [
            3.0 - 0.8 * k + rng.uniform(0, 0.1) for k in range(6)]
        student_logits = [
            1.2 - 0.15 * k + rng.uniform(0, 0.1) for k in range(6)]
        shift = math.log(support_mass)
        position = DistillationPosition(
            f"pos-{index}", f"seq-{index // 8}",
            teacher_logps=tuple(
                value + shift
                for value in log_softmax(teacher_logits)),
            student_logps=tuple(
                value + shift
                for value in log_softmax(student_logits)),
            candidate_ids=tuple(range(100, 106)),
            hard_label_ce=0.3 + rng.uniform(0, 0.2))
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


def show(label, summary):
    print(f"{label}: {summary.verdict} "
          f"(informative {summary.informative_positions}, "
          f"mean KL {summary.mean_kl}, "
          f"loss mismatches {summary.loss_mismatches})")
    for reason in summary.reasons:
        print(f"  {reason}")


def main():
    show("clean forward recipe",
         audit_distillation(
             "clean", make_positions(), temperature=TEMPERATURE))
    show("clean reverse recipe", audit_distillation(
        "reverse", make_positions(direction="reverse"),
        temperature=TEMPERATURE, direction="reverse"))
    show("clean blended recipe", audit_distillation(
        "blended", make_positions(alpha=0.7),
        temperature=TEMPERATURE, alpha=0.7))
    show("temperature square dropped", audit_distillation(
        "no-square", make_positions(scale=1.0),
        temperature=TEMPERATURE))
    show("untempered losses under a temperature two claim",
         audit_distillation(
             "untempered", make_positions(temperature=1.0),
             temperature=TEMPERATURE))
    show("reverse KL recorded under a forward claim",
         audit_distillation(
             "wrong-direction", make_positions(direction="reverse"),
             temperature=TEMPERATURE))
    show("hard label term dropped from the blend",
         audit_distillation(
             "dropped-hard", make_positions(alpha=1.0),
             temperature=TEMPERATURE, alpha=0.7))

    swapped = make_positions()
    first = swapped[0]
    swapped[0] = replace(
        first, teacher_logps=first.student_logps,
        student_logps=first.teacher_logps)
    show("teacher and student columns swapped after logging",
         audit_distillation(
             "swapped", swapped, temperature=TEMPERATURE))

    show("top-k support carrying half the teacher mass, bound claimed",
         audit_distillation(
             "truncated", make_positions(support_mass=0.5),
             temperature=TEMPERATURE,
             thresholds=DistillationThresholds(
                 min_teacher_support_mass=0.9)))
    show("eight positions only", audit_distillation(
        "thin", make_positions()[:8], temperature=TEMPERATURE))
    show("no temperature declared",
         audit_distillation("undeclared", make_positions()))


if __name__ == "__main__":
    main()
