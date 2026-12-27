#!/usr/bin/env python3
"""Training run contract, end to end.

Five checkpoints from one fine-tune and post-training run. The
highest primary score belongs to a checkpoint whose reward ran
away from held-out quality, and the last checkpoint forgot a
capability the base model had. The contract selects the best
checkpoint that passed every check and names why the others were
passed over. All numbers are constructed for readable arithmetic;
nothing here trained a model.

Usage: PYTHONPATH=src python3 examples/training.py
"""

from agent_eval import (
    CheckpointEval,
    evaluate_training_run,
    training_markdown,
)

TARGET_MIXTURE = {"web": 0.6, "code": 0.25, "math": 0.15}
BASELINE = {"primary": 0.50, "reasoning": 0.70, "coding": 0.65}


def main() -> int:
    checkpoints = [
        CheckpointEval(
            checkpoint_id="sft-2000", step=2000, stage="finetune",
            scores={"primary": 0.62, "reasoning": 0.69, "coding": 0.66},
            mixture=TARGET_MIXTURE, contamination=0.002,
        ),
        CheckpointEval(
            checkpoint_id="sft-4000", step=4000, stage="finetune",
            scores={"primary": 0.66, "reasoning": 0.68, "coding": 0.67},
            mixture={"web": 0.58, "code": 0.26, "math": 0.16},
            contamination=0.002,
        ),
        CheckpointEval(
            checkpoint_id="rl-5000", step=5000, stage="posttrain",
            scores={"primary": 0.67, "reasoning": 0.68, "coding": 0.67},
            mixture=TARGET_MIXTURE, contamination=0.002,
            reward=0.55, heldout=0.63, kl_from_reference=0.08,
        ),
        CheckpointEval(
            checkpoint_id="rl-6000", step=6000, stage="posttrain",
            scores={"primary": 0.71, "reasoning": 0.67, "coding": 0.66},
            mixture=TARGET_MIXTURE, contamination=0.002,
            reward=0.88, heldout=0.60, kl_from_reference=0.35,
        ),
        CheckpointEval(
            checkpoint_id="rl-8000", step=8000, stage="posttrain",
            scores={"primary": 0.68, "reasoning": 0.58, "coding": 0.66},
            mixture=TARGET_MIXTURE, contamination=0.002,
            reward=0.72, heldout=0.66, kl_from_reference=0.40,
        ),
    ]
    summary = evaluate_training_run(
        checkpoints,
        target_mixture=TARGET_MIXTURE,
        baseline_scores=BASELINE,
    )
    print(training_markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
