"""Checkpoint resume audit on constructed restore snapshots.

Three resumes from the same checkpoint at step 5250. The first
restores everything and is equivalent to the uninterrupted run.
The second loads the weights with a fresh optimiser, so the
momentum and variance buffers and the optimiser step count reset
while the loss curve still looks continuous. The third restores
the state but trains under an edited config and a rewound data
cursor, so 500 batches replay at a learning rate nobody declared.

The numbers are constructed to show the checks. Nothing here
trained a model or read a checkpoint file.

    PYTHONPATH=src python3 examples/resume_audit.py
"""

from dataclasses import replace

from agent_eval import (
    CheckpointState,
    ResumeConfig,
    audit_resume,
    resume_markdown,
)

config = ResumeConfig(
    learning_rate=3e-4, weight_decay=0.1, warmup_steps=500,
    total_steps=20000, batch_size=64, accumulation_steps=2,
    optimizer="adamw", mixed_precision=True)

checkpoint = CheckpointState(
    step=5250, epoch=10, data_cursor=500, config=config,
    optimizer_step=5250, parameter_tensors=200,
    momentum_buffers=200, variance_buffers=200,
    momentum_norm=12.5, variance_norm=0.75,
    scheduler_step=5250, current_lr=1.8e-4,
    rng_state_hash="rng-abc", weights_hash="weights-abc",
    ema_hash="ema-abc", grad_scaler_scale=1024.0,
    batches_per_epoch=1000)

fresh_optimizer = replace(
    checkpoint, optimizer_step=0, momentum_buffers=0,
    variance_buffers=0, momentum_norm=0.0, variance_norm=0.0)

edited_config = replace(
    checkpoint,
    config=replace(config, learning_rate=2e-4, warmup_steps=100),
    data_cursor=0)

for name, resumed in (
        ("clean-resume", checkpoint),
        ("fresh-optimizer", fresh_optimizer),
        ("edited-config", edited_config)):
    print(resume_markdown(audit_resume(name, checkpoint, resumed)))
