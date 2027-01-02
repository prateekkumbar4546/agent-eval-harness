"""Adam and AdamW step audit on constructed step records.

A constructed manifest of 6 parameters over 40 optimiser steps at
AdamW betas 0.9 and 0.95, weight decay 0.1 on the four weight
matrices and none on the norm gain or the bias: whether the
recorded values and moments recompute from the recorded
gradients, and which quiet recipe change breaks them. The records
are constructed; nothing here ran a trainer.

    PYTHONPATH=src python3 examples/adam_audit.py
"""

import math

from agent_eval import AdamParameter, AdamStep, audit_adam

STEPS = 40
LEARNING_RATE = 3e-3
BETA1 = 0.9
BETA2 = 0.95
EPSILON = 1e-8
WEIGHT_DECAY = 0.1
NAMES = [f"layer{index}.weight" for index in range(4)] + [
    "norm.weight", "layer0.bias"]
DECAY = [True, True, True, True, False, False]


def gradient(index, step, position, scale=1.0):
    sign = -1.0 if (index + position) % 3 == 0 else 1.0
    base = (0.008 + 0.004 * position) * (1.0 + 0.2 * index)
    return sign * base * scale * (
        1.0 + 0.3 * math.sin(step / 4.0 + position))


def build(variant="adamw", beta1=BETA1, beta2=BETA2,
          epsilon=EPSILON, placement="outside_sqrt",
          weight_decay=WEIGHT_DECAY, steps=STEPS,
          bias_correction=True, decay_all=False,
          exponent_offset=0, restored_moments=False,
          gradient_scale=1.0, names=NAMES):
    parameters = []
    records = []
    for index, name in enumerate(names):
        decay = DECAY[NAMES.index(name)] or decay_all
        initial = tuple(0.1 * (index + 1) + 0.01 * j
                        for j in range(8))
        if restored_moments:
            moment = tuple(
                0.5 * gradient(index, 1, j, gradient_scale)
                for j in range(8))
            moment_sq = tuple(
                gradient(index, 1, j, gradient_scale) ** 2
                for j in range(8))
        else:
            moment = (0.0,) * 8
            moment_sq = (0.0,) * 8
        parameters.append(AdamParameter(
            name, 4096, initial,
            decay=DECAY[NAMES.index(name)],
            initial_exp_avg=moment if restored_moments else None,
            initial_exp_avg_sq=moment_sq
            if restored_moments else None))
        values = list(initial)
        moment = list(moment)
        moment_sq = list(moment_sq)
        for step in range(1, steps + 1):
            grads = tuple(gradient(index, step, j, gradient_scale)
                          for j in range(8))
            exponent = exponent_offset + step
            updated = []
            for position in range(8):
                effective = grads[position]
                if variant == "adam" and decay:
                    effective += weight_decay * values[position]
                moment[position] = (
                    beta1 * moment[position]
                    + (1.0 - beta1) * effective)
                moment_sq[position] = (
                    beta2 * moment_sq[position]
                    + (1.0 - beta2) * effective * effective)
                if bias_correction:
                    m_hat = moment[position] / (
                        1.0 - beta1 ** exponent)
                    v_hat = moment_sq[position] / (
                        1.0 - beta2 ** exponent)
                else:
                    m_hat = moment[position]
                    v_hat = moment_sq[position]
                if placement == "outside_sqrt":
                    denominator = math.sqrt(v_hat) + epsilon
                else:
                    denominator = math.sqrt(v_hat + epsilon)
                value = values[position]
                if variant == "adamw" and decay:
                    value -= (LEARNING_RATE * weight_decay
                              * value)
                value -= LEARNING_RATE * m_hat / denominator
                updated.append(value)
            values = updated
            records.append(AdamStep(
                step, name, grads, tuple(values),
                recorded_exp_avg=tuple(moment),
                recorded_exp_avg_sq=tuple(moment_sq),
                recorded_learning_rate=LEARNING_RATE))
    return parameters, records


def audit(parameters, records, **overrides):
    kwargs = dict(variant="adamw", beta1=BETA1, beta2=BETA2,
                  epsilon=EPSILON,
                  epsilon_placement="outside_sqrt",
                  weight_decay=WEIGHT_DECAY,
                  learning_rate=LEARNING_RATE,
                  claimed_step_count=STEPS)
    kwargs.update(overrides)
    return audit_adam("run", parameters, records, **kwargs)


def show(label, summary):
    def shown(value):
        return "n/a" if value is None else f"{value:.6g}"
    print(f"{label}: {summary.verdict} "
          f"mismatched {summary.mismatched_steps} "
          f"max_error {shown(summary.max_param_error)} "
          f"moment_mismatched {summary.mismatched_moment_steps} "
          f"mean_abs_update {shown(summary.mean_abs_update)} "
          f"max_normalized "
          f"{shown(summary.max_normalized_update_observed)}")


def main():
    parameters, records = build()
    show("clean", audit(parameters, records))

    # Weight decay folded into the gradient while the recipe
    # declares AdamW: the moments see a different gradient.
    _, coupled = build(variant="adam")
    show("coupled decay under adamw claim",
         audit(parameters, coupled))

    # Bias correction dropped.
    _, uncorrected = build(bias_correction=False)
    show("no bias correction", audit(parameters, uncorrected))

    # Decay applied to the norm gain and the bias as well.
    _, decayed_all = build(decay_all=True)
    show("decay on no-decay parameters",
         audit(parameters, decayed_all))

    # Second moment run at beta2 0.999 under a 0.95 claim.
    _, wrong_beta2 = build(beta2=0.999)
    show("beta2 0.999 under 0.95 claim",
         audit(parameters, wrong_beta2))

    # Epsilon inside the root, on gradients small enough that the
    # second moment is comparable to epsilon.
    small_parameters, inside = build(
        epsilon=1e-6, placement="inside_sqrt",
        gradient_scale=0.02)
    show("epsilon inside sqrt under outside claim",
         audit(small_parameters, inside, epsilon=1e-6))

    # Resume with moments restored and the step count declared:
    # clean. The same resume with the correction restarted from
    # step one: every step is scaled wrong.
    resumed_parameters, resumed = build(
        exponent_offset=100, restored_moments=True)
    show("clean resume", audit(resumed_parameters, resumed,
                               initial_step=100))
    _, restarted = build(exponent_offset=0,
                         restored_moments=True)
    show("resume with step count reset",
         audit(resumed_parameters, restarted, initial_step=100))

    # One step skipped for one parameter.
    skipped = [r for r in records
               if not (r.tensor == NAMES[0] and r.step == 20)]
    show("skipped step", audit(parameters, skipped))

    # Thin and undeclared records read unknown, not sound.
    show("three parameters", audit(
        parameters[:3],
        [r for r in records if r.tensor in NAMES[:3]]))
    show("recipe undeclared",
         audit_adam("undeclared", parameters, records))


if __name__ == "__main__":
    main()
