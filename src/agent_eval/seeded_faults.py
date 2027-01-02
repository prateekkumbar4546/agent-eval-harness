"""Seeded-fault benchmark.

Each entry injects one known fault (a wrong answer, a skipped tool, a
total that does not add up, a cost blowup) and checks that the harness
catches it. A fault that slips through is a hole in a grader or a gate,
reported by name. This measures the harness, not any agent.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import replace
from typing import Any, Callable

from .adam_audit import AdamParameter, AdamStep, audit_adam
from .allreduce_audit import RankGradient, audit_allreduce
from .batch_invariance import BatchProbe, audit_batch_claim
from .best_of_n_audit import (
    BestOfNCandidate,
    BestOfNPrompt,
    BestOfNThresholds,
    argmax_candidate,
    audit_best_of_n,
    oracle_regret,
)
from .checkpoint_shard_audit import (
    CheckpointShard,
    CheckpointTensor,
    audit_checkpoint_shards,
    expected_shard_bytes,
    reshard_plan,
)
from .cache_audit import RequestCacheRecord, compare_cache_runs
from .context_audit import ContextProbe, audit_context_claim
from .contamination_audit import PerturbedProbe, audit_contamination
from .contracts import Contract
from .failures import classify_failure, summarise_failures
from .graders import grade
from .gradient_audit import GradientStep, audit_gradient_norms
from .hygiene import audit_suite
from .judge import calibrate_judge, calibrate_judges
from .lora_audit import LoraMerge, LoraModule, audit_lora_merge
from .distillation_audit import (
    DistillationPosition,
    audit_distillation,
    distillation_kl,
    distillation_loss,
)
from .dpo_audit import (
    PreferencePair,
    audit_dpo,
    implicit_rewards,
    pair_margin,
    preference_loss,
)
from .grpo_audit import (
    GRPOCompletion,
    GRPOGroup,
    aggregate_grpo_loss,
    audit_grpo,
    grpo_kl_estimate,
    group_advantages,
)
from .ema_audit import (
    EmaSwap,
    EmaTensor,
    EmaUpdate,
    audit_ema,
    effective_decay,
)
from .judge_bias import PairwiseJudgement, audit_judge_bias
from .loss_reduction_audit import (
    LossBatch,
    LossSequence,
    audit_loss_reduction,
    expected_reduced_loss,
)
from .logprob_mismatch_audit import RolloutSequence, audit_logprob_mismatch
from .moe_audit import RoutingWindow, audit_moe_routing
from .models import AgentResult, Suite, Task, ToolCall
from .packing_audit import PackedSequence, audit_packing
from .paged_kv_audit import BlockTable, audit_paged_kv
from .pareto import summarise_pareto
from .ppo_audit import (
    PPOStep,
    approx_kl,
    audit_ppo,
    clipped_surrogate_loss,
    gae_advantages,
    ppo_ratio,
    value_loss,
)
from .quantization_audit import QuantizedProbe, audit_quantization
from .reward_model_audit import (
    RewardModelThresholds,
    RewardPair,
    audit_reward_model,
    shown_margin,
    reward_pair_loss,
    win_probability,
    winner_margin,
)
from .regression import GateConfig, compare_reports
from .resume_audit import CheckpointState, ResumeConfig, audit_resume
from .repeatability import summarise_repeatability
from .runner import RunReport, TaskOutcome
from .sampling import pass_at_k, pass_pow_k, summarise_sampling
from .sequential import PairedSPRT, sprt_paired
from .slices import compare_slices
from .speculative_audit import SpeculativeProbe, audit_speculative
from .speculative_sampling import (
    SamplingScenario,
    audit_sampling_equivalence,
    simulate_speculative_sampling,
)
from .stats import compare_statistically, summarise_repeated
from .training import CheckpointEval, evaluate_training_run
from .trend import summarise_trend


def _task(grader: dict[str, Any], expected: Any = None) -> Task:
    return Task(id="fault", prompt="fault probe", grader=grader, expected=expected)


def _grade_fault(grader: dict[str, Any], result: AgentResult, expected: Any = None) -> bool:
    return not grade(grader, _task(grader, expected), result).passed


def _report(agent: str, passed: bool, cost: float, latency: float) -> RunReport:
    return RunReport(
        suite_name="fault-suite", suite_version="1", agent_name=agent,
        outcomes=[TaskOutcome(
            task_id="t1", passed=passed, score=1.0 if passed else 0.0,
            weight=1.0, grader="exact", reason="", cost_usd=cost,
            latency_ms=latency)],
    )


def _pattern_report(agent: str, pattern: str) -> RunReport:
    """One task per character: P passes, F fails."""
    return RunReport(
        suite_name="fault-suite", suite_version="1", agent_name=agent,
        outcomes=[TaskOutcome(
            task_id=f"t{i}", passed=(c == "P"),
            score=1.0 if c == "P" else 0.0, weight=1.0,
            grader="exact", reason="") for i, c in enumerate(pattern)],
    )


def _tagged_report(agent: str, spec: list) -> RunReport:
    """spec: list of (task_id, passed, tag)."""
    return RunReport(
        suite_name="fault-suite", suite_version="1", agent_name=agent,
        outcomes=[TaskOutcome(
            task_id=task_id, passed=passed,
            score=1.0 if passed else 0.0, weight=1.0,
            grader="exact", reason="", tags=[tag])
            for task_id, passed, tag in spec],
    )


def _masked_slice_pair():
    """Headline improves while the payments slice collapses."""
    base, cand = [], []
    for i in range(10):
        base.append((f"pay{i}", True, "payments"))
        cand.append((f"pay{i}", i < 2, "payments"))
    for i in range(30):
        base.append((f"misc{i}", i < 20, "misc"))
        cand.append((f"misc{i}", True, "misc"))
    return _tagged_report("base", base), _tagged_report("cand", cand)


def _many_slices_pair():
    """One slice flips 6-0 among nine quiet slices.

    The raw McNemar p-value for 6 regressions and no improvements is
    under 0.05, so an uncorrected per-slice test calls it a
    regression. Across ten tested slices that is the false alarm
    rate doing its work, and Holm correction must refuse it.
    """
    base, cand = [], []
    for i in range(6):
        base.append((f"hot{i}", True, "hot"))
        cand.append((f"hot{i}", False, "hot"))
    for tag in range(9):
        for i in range(4):
            base.append((f"s{tag}t{i}", True, f"slice{tag}"))
            cand.append((f"s{tag}t{i}", True, f"slice{tag}"))
    return _tagged_report("base", base), _tagged_report("cand", cand)


def _count_sequence(counts: list, tasks: int = 40) -> list:
    """Runs where the first ``count`` tasks pass, in the order given."""
    return [RunReport(
        suite_name="fault-suite", suite_version="1",
        agent_name=f"v{j + 1}",
        outcomes=[TaskOutcome(
            task_id=f"t{i}", passed=i < count,
            score=1.0 if i < count else 0.0, weight=1.0,
            grader="exact", reason="") for i in range(tasks)])
        for j, count in enumerate(counts)]


def _training_summary(checkpoints):
    return evaluate_training_run(
        checkpoints,
        target_mixture={"web": 0.6, "code": 0.25, "math": 0.15},
        baseline_scores={"primary": 0.50, "reasoning": 0.70},
    )


def _ckpt(checkpoint_id, step, primary, **kwargs):
    scores = {"primary": primary,
              "reasoning": kwargs.pop("reasoning", 0.69)}
    return CheckpointEval(
        checkpoint_id=checkpoint_id, step=step,
        stage=kwargs.pop("stage", "finetune"), scores=scores,
        mixture=kwargs.pop("mixture",
                           {"web": 0.6, "code": 0.25, "math": 0.15}),
        contamination=kwargs.pop("contamination", 0.002), **kwargs)


def _cache_records(prefix, count, cached, latency):
    return [RequestCacheRecord(
        request_id=f"{prefix}{i}", prompt_tokens=1000,
        cached_tokens=cached, latency_ms=latency)
        for i in range(count)]


def _context_grid(length_passes, per=25):
    probes = []
    for tokens, passes in length_passes:
        for bucket in range(5):
            for i in range(per):
                probes.append(ContextProbe(
                    f"{tokens}-{bucket}-{i}", tokens,
                    (bucket + 0.5) / 5, i < passes[bucket]))
    return probes


def _batch_probes(tasks=240, flip_down=0, rewrite=0, temperature=0.0):
    probes = []
    for size in (1, 32):
        for i in range(tasks):
            passed = i < int(0.8 * tasks)
            digest = f"h{i}"
            if size == 32:
                if passed and i < flip_down:
                    passed = False
                if i < rewrite:
                    digest = f"changed{i}"
            probes.append(BatchProbe(
                f"t{i}", size, passed, output_hash=digest,
                temperature=temperature))
    return probes


def _judge_pairs(steady=0, slot_flips=0, verbose_errors=0, even_errors=0):
    rows = []
    for i in range(steady):
        rows.append(PairwiseJudgement(f"s{i}", "a", "a", 120, 110,
                                      gold_winner="a"))
    for i in range(slot_flips):
        rows.append(PairwiseJudgement(f"f{i}", "a", "b", 120, 110))
    for i in range(verbose_errors):
        rows.append(PairwiseJudgement(f"v{i}", "a", "a", 320, 110,
                                      gold_winner="b"))
    for i in range(even_errors):
        rows.append(PairwiseJudgement(f"e{i}", "b", "b", 320, 110,
                                      gold_winner="a"))
    return rows


def _perturbed_rows(both_pass=0, original_only=0, perturbed_only=0,
                    both_fail=0, types=("paraphrase", "entity_swap")):
    rows = []
    i = 0
    for count, original, perturbed in (
            (both_pass, True, True), (original_only, True, False),
            (perturbed_only, False, True), (both_fail, False, False)):
        for _ in range(count):
            rows.append(PerturbedProbe(f"i{i}", original, perturbed,
                                       types[i % len(types)]))
            i += 1
    return rows


def _quantized_rows(spec, ref_ms=100.0, quant_ms=50.0,
                    output_match=True):
    rows = []
    i = 0
    for slice_name, both_pass, ref_only, quant_only, both_fail in spec:
        for count, ref, quant in (
                (both_pass, True, True), (ref_only, True, False),
                (quant_only, False, True), (both_fail, False, False)):
            for _ in range(count):
                rows.append(QuantizedProbe(
                    f"i{i}", slice_name, ref, quant, ref_ms, quant_ms,
                    output_match))
                i += 1
    return rows


def _speculative_rows(spec, spec_ms=55.0, diverged=0):
    rows = []
    i = 0
    for slice_name, both_pass, target_only, spec_only, both_fail in spec:
        for count, target, speculative in (
                (both_pass, True, True), (target_only, True, False),
                (spec_only, False, True), (both_fail, False, False)):
            for _ in range(count):
                rows.append(SpeculativeProbe(
                    f"i{i}", slice_name, target, speculative,
                    100.0, spec_ms, 40, 30, 10, 36, i >= diverged))
                i += 1
    return rows


def _speculative_mixed_rows():
    rows = _speculative_rows([("chat", 400, 0, 0, 0)], spec_ms=50.0)
    rows += [
        SpeculativeProbe(f"c{i}", "code", True, True, 100.0, 120.0,
                         40, 8, 10, 16, True)
        for i in range(200)]
    return rows


def _gradient_rows(n=1000, spike_step=None, spike_norm=8.0,
                   loss_after=None, clipped_share=0.0):
    rows = []
    for i in range(n):
        rows.append(GradientStep(
            i,
            spike_norm if i == spike_step else 1.0,
            loss_after if (loss_after is not None
                           and spike_step is not None
                           and i > spike_step) else 2.0,
            i < int(n * clipped_share)))
    return rows


def _resume_state(**overrides):
    values = dict(
        step=5250, epoch=10, data_cursor=500,
        config=ResumeConfig(
            learning_rate=3e-4, weight_decay=0.1, warmup_steps=500,
            total_steps=20000, batch_size=64, accumulation_steps=2,
            optimizer="adamw", mixed_precision=True),
        optimizer_step=5250, parameter_tensors=200,
        momentum_buffers=200, variance_buffers=200,
        momentum_norm=12.5, variance_norm=0.75,
        scheduler_step=5250, current_lr=1.8e-4,
        rng_state_hash="rng-abc", weights_hash="weights-abc",
        ema_hash="ema-abc", grad_scaler_scale=1024.0,
        batches_per_epoch=1000)
    values.update(overrides)
    return CheckpointState(**values)


def _allreduce_rows(reduced, locals_=((1.0, 2.0), (3.0, -1.0))):
    # Uneven shards, 100 and 50 samples, so the sample weighted
    # mean (5/3, 1) and the rank mean (2, 0.5) genuinely differ.
    return [
        RankGradient(rank=i, samples=(100, 50)[i],
                     local_gradient=locals_[i],
                     reduced_gradient=reduced)
        for i in range(2)
    ]


def _sampling_verdict(fault: str) -> str:
    scenarios = [
        SamplingScenario(
            "peaked",
            (0.40, 0.25, 0.15, 0.08, 0.05, 0.03, 0.02, 0.02),
            (0.30, 0.30, 0.18, 0.10, 0.06, 0.03, 0.02, 0.01)),
        SamplingScenario(
            "tail-heavy",
            (0.30, 0.20, 0.12, 0.10, 0.08, 0.08, 0.07, 0.05),
            (0.45, 0.25, 0.12, 0.07, 0.04, 0.03, 0.02, 0.02)),
    ]
    observations = [
        simulate_speculative_sampling(
            scenario, 20000, seed=20261230 + index, fault=fault)
        for index, scenario in enumerate(scenarios)]
    return audit_sampling_equivalence(fault, observations).verdict


def _routing_rows(kind: str) -> list:
    def row(counts, slice_name="all", dropped=0, tokens=None):
        return RoutingWindow(
            layer="layer-4",
            tokens=sum(counts) + dropped if tokens is None else tokens,
            assignments=tuple(counts), dropped=dropped,
            slice=slice_name)
    if kind == "collapsed":
        return [row([5200, 900, 700, 450, 300, 200, 150, 100])]
    if kind == "slice_collapsed":
        rows = []
        for expert in range(8):
            counts = [0] * 8
            counts[expert] = 2000
            rows.append(row(counts, slice_name=f"domain-{expert}"))
        return rows
    if kind == "dead":
        return [row([1142] + [1143] * 6 + [0])]
    if kind == "dropping":
        return [row([1000] * 8, dropped=400)]
    if kind == "thin":
        return [row([55, 45, 52, 48, 50, 50, 51, 49])]
    if kind == "accounting":
        return [row([1000] * 8, tokens=9000)]
    return [row([1020, 980, 1010, 990, 1005, 995, 1015, 985])]


def _loss_batches(kind: str) -> tuple:
    def make(lengths, batch_size=8, pad_to=None):
        sequences = [
            LossSequence(
                sequence_id=f"s{index}",
                supervised_tokens=length,
                token_loss_sum=length * (1.0 if length <= 16 else 3.0),
                padded_tokens=pad_to,
                slice="short" if length <= 16 else "long")
            for index, length in enumerate(lengths)]
        return tuple(
            LossBatch(batch_id=f"micro-{start // batch_size}",
                      sequences=tuple(
                          sequences[start:start + batch_size]))
            for start in range(0, len(sequences), batch_size))
    if kind == "uneven":
        return make([256] * 8 + [12] * 24)
    if kind == "padded":
        return make([8, 256] * 16, pad_to=256)
    if kind == "thin":
        return make([8, 256, 12])
    if kind == "equal":
        return make([64] * 16)
    return make([8, 12, 16, 128, 192, 256] * 4 + [8, 256] * 4)


def _rollout_rows(kind: str) -> list:
    def make(delta, sequences=32, tokens=64, **overrides):
        rows = []
        for index in range(sequences):
            rollout = tuple(-2.0 - (position % 7) * 0.1
                            for position in range(tokens))
            trainer = tuple(
                value + delta(index, position)
                for position, value in enumerate(rollout))
            fields = dict(policy_version="policy-v42", policy_step=420,
                          temperature=1.0, top_p=0.95)
            fields.update(overrides)
            rows.append(RolloutSequence(
                sequence_id=f"seq-{index}",
                rollout_logprobs=rollout,
                trainer_logprobs=trainer, **fields))
        return rows
    noise = lambda i, p: 0.008 if (i + p) % 2 == 0 else -0.008
    if kind == "shifted":
        return make(lambda i, p: 0.15)
    if kind == "tail":
        return make(lambda i, p: 0.6 if p % 12 == 0 else noise(i, p))
    if kind == "stale":
        return make(noise, policy_version="policy-v39", policy_step=390)
    if kind == "temperature":
        return make(noise, temperature=0.7)
    if kind == "top_p":
        return make(noise, top_p=1.0)
    if kind == "thin":
        return make(noise, sequences=3)
    if kind == "unrecorded":
        return make(noise, policy_version=None, policy_step=None,
                    temperature=None, top_p=None)
    return make(noise)


def _logprob_verdict(kind: str) -> str:
    return audit_logprob_mismatch(
        "run", _rollout_rows(kind),
        trainer_policy_version="policy-v42",
        trainer_policy_step=420,
        assumed_temperature=1.0,
        assumed_top_p=0.95).verdict


def _packing_rows(kind: str) -> list[PackedSequence]:
    rows = []
    packs = 3 if kind == "thin" else 16
    for index in range(packs):
        lengths = [60] if kind == "single" else [50, 70, 60, 80]
        document_ids: list[int] = []
        token_ids: list[int] = []
        for doc, length in enumerate(lengths):
            document_ids.extend([doc] * length)
            tokens = [100 + doc] * length
            tokens[-1] = 99 if kind == "missing_eos" else 2
            token_ids.extend(tokens)
        starts = []
        offset = 0
        for length in lengths:
            starts.append(offset)
            offset += length
        if kind == "continuous":
            position_ids = list(range(offset))
        else:
            position_ids = []
            for length in lengths:
                position_ids.extend(range(length))
        labels = list(token_ids)
        for start in starts[1:]:
            if kind != "boundary_labels":
                labels[start] = -100
        cu_seqlens = ((0, offset) if kind == "merged_cu"
                      else tuple(starts + [offset]))
        rows.append(PackedSequence(
            sequence_id=f"pack-{index}",
            document_ids=tuple(document_ids),
            position_ids=tuple(position_ids),
            labels=tuple(labels),
            token_ids=tuple(token_ids),
            cu_seqlens=cu_seqlens))
    return rows


def _packing_verdict(kind: str) -> str:
    overrides: dict[str, Any] = {"attention_mode": "both"}
    if kind == "missing_eos":
        overrides.update(require_eos=True, eos_token_id=2)
    if kind == "undeclared":
        overrides = {}
    return audit_packing("run", _packing_rows(kind), **overrides).verdict


def _paged_kv_tables(shared: bool = True, requests: int = 32) -> list[BlockTable]:
    tables = []
    next_block = 12 if shared else 0
    for index in range(requests):
        tokens = 12 * 16 + 20 + (index * 37) % 160
        needed = -(-tokens // 16)
        private_count = needed - 12 if shared else needed
        private = list(range(next_block, next_block + private_count))
        next_block += private_count
        if shared:
            block_ids = list(range(12)) + private
            hashes = [f"prefix-{i}" for i in range(12)]
        else:
            block_ids = private
            hashes = []
        for position in range(len(hashes), needed):
            full = (position + 1) * 16 <= tokens
            hashes.append(f"request-{index}-block-{position}"
                          if full else None)
        writable = [False] * needed
        if tokens % 16:
            writable[-1] = True
        tables.append(BlockTable(
            request_id=f"request-{index}", token_count=tokens,
            block_ids=tuple(block_ids), content_hashes=tuple(hashes),
            writable=tuple(writable)))
    return tables


def _paged_kv_verdict(kind: str) -> str:
    tables = _paged_kv_tables(shared=kind != "unshared")
    if kind == "writable":
        tables = [replace(table, writable=tuple(
            [True] * 12 + list(table.writable[12:])))
            for table in tables]
    if kind == "copied":
        fresh = max(block for table in tables
                    for block in table.block_ids) + 1
        tables[0] = replace(
            tables[0], block_ids=(fresh,) + tables[0].block_ids[1:])
    references: Counter = Counter()
    for table in tables:
        references.update(table.block_ids)
    distinct = set(references)
    total = max(distinct) + 1 + 64
    free = [block for block in range(total) if block not in distinct]
    refcounts = dict(references)
    if kind == "refcount":
        refcounts[0] = 1
    if kind == "free_overlap":
        free = free + [0]
    if kind == "leaked":
        free = free[:-10]
    overrides: dict[str, Any] = dict(
        block_size=16, total_blocks=total, free_block_ids=free,
        refcounts=refcounts, require_sharing=True,
        claim_prefix_sharing=True)
    if kind == "unrecorded":
        overrides.update(free_block_ids=None, refcounts=None)
    return audit_paged_kv("run", tables, **overrides).verdict


def _grpo_groups(kind: str) -> list[GRPOGroup]:
    groups = []
    for index in range(32):
        if kind in ("degenerate", "thin_degenerate") and index < 16:
            rewards = [1.0] * 8
        else:
            rewards = [((index + i * 3) % 5) * 0.25 for i in range(8)]
            if len(set(rewards)) == 1:
                rewards[0] += 0.25
        advantages = group_advantages(
            rewards, "mean_only" if kind == "wrong_recipe" else "std")
        members = []
        for i in range(8):
            advantage = advantages[i]
            if kind == "degenerate" and index == 0 and i == 0:
                advantage = 0.75
            members.append(GRPOCompletion(
                f"prompt-{index}-sample-{i}", rewards[i],
                advantage=advantage, ratio=1.0, clipped=False,
                content_hash=f"prompt-{index}-text-{i}"))
        if kind == "short" and index == 0:
            members = members[:6]
        if kind == "unclipped" and index == 0:
            members[0] = replace(members[0], ratio=1.6, clipped=False)
        groups.append(GRPOGroup(
            f"prompt-{index}", tuple(members), declared_group_size=8))
    return groups


def _grpo_verdict(kind: str) -> str:
    groups = _grpo_groups(kind)
    if kind == "thin":
        groups = groups[:4]
    overrides: dict[str, Any] = {}
    if kind == "unclipped":
        overrides["clip_range"] = (0.8, 1.2)
    if kind == "undeclared":
        overrides["normalisation"] = None
    return audit_grpo("run", groups, **overrides).verdict

def _grpo_objective_verdict(kind: str) -> str:
    groups = []
    for group in _grpo_groups("clean"):
        members = []
        for index, member in enumerate(group.completions):
            length = 2 + (index % 4)
            policy = tuple(-0.45 - 0.03 * t for t in range(length))
            behavior = tuple(value - 0.35 if t == 0 else value - 0.05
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
    token_losses = [[list(member.token_losses)
                     for member in group.completions]
                    for group in groups]
    overrides: dict[str, Any] = dict(
        clip_range=(0.8, 1.2), kl_coefficient=0.04,
        kl_estimator="k3", loss_aggregation="token_mean",
        recorded_aggregate_loss=aggregate_grpo_loss(
            token_losses, "token_mean"),
        reward_bounds=(0.0, 1.0), reward_clip_bounds=(0.0, 1.0),
        entropy_coefficient=0.01, max_policy_staleness=2,
        importance_ratio_cap=3.0, require_objective_records=True)
    first = groups[0].completions[0]
    if kind == "surrogate":
        members = list(groups[0].completions)
        members[0] = replace(
            first, recorded_surrogate_loss=(
                first.recorded_surrogate_loss + 0.5))
        groups[0] = replace(groups[0], completions=tuple(members))
    elif kind == "kl_k1_under_k3":
        k1 = grpo_kl_estimate(
            first.policy_logprobs, first.reference_logprobs, "k1")
        members = list(groups[0].completions)
        members[0] = replace(first, kl=k1, kl_penalty=0.04 * k1)
        groups[0] = replace(groups[0], completions=tuple(members))
    elif kind == "aggregate":
        overrides["recorded_aggregate_loss"] = aggregate_grpo_loss(
            token_losses, "sequence_mean")
    elif kind == "length_bias":
        overrides["claim_length_unbiased"] = True
    elif kind == "entropy_sign":
        overrides["entropy_coefficient"] = -0.01
    elif kind == "stale":
        members = list(groups[0].completions)
        members[0] = replace(first, behavior_version=5)
        groups[0] = replace(groups[0], completions=tuple(members))
    elif kind == "ratio_cap":
        overrides["importance_ratio_cap"] = 1.1
    elif kind == "prompt_mismatch":
        members = list(groups[0].completions)
        members[0] = replace(first, prompt_id="prompt-other")
        groups[0] = replace(groups[0], completions=tuple(members))
    elif kind == "singleton":
        groups[0] = replace(
            groups[0], completions=groups[0].completions[:1])
    return audit_grpo("run", groups, **overrides).verdict


def _dpo_pairs(kind: str) -> list[PreferencePair]:
    beta = 0.3 if kind == "wrong_beta" else 0.1
    pairs = []
    for index in range(40):
        chosen_length = 40 + (index * 7) % 30
        rejected_length = 40 + (index * 11) % 30
        pair = PreferencePair(
            f"pair-{index}", f"prompt-{index}",
            chosen_policy_logp=-0.40 * chosen_length + (index % 5),
            rejected_policy_logp=-0.65 * rejected_length,
            chosen_reference_logp=-0.45 * chosen_length,
            rejected_reference_logp=-0.60 * rejected_length,
            chosen_length_tokens=chosen_length,
            rejected_length_tokens=rejected_length,
            chosen_hash=f"chosen-{index}",
            rejected_hash=f"rejected-{index}")
        if kind == "sum_not_average":
            margin = 2.0 * (pair.chosen_policy_logp
                            - pair.rejected_policy_logp) - 0.3
            pairs.append(replace(
                pair, recorded_margin=margin,
                recorded_loss=preference_loss(margin)))
            continue
        margin = pair_margin(pair, beta)
        chosen_reward, rejected_reward = implicit_rewards(pair, beta)
        pairs.append(replace(
            pair, recorded_margin=margin,
            recorded_loss=preference_loss(margin),
            recorded_chosen_reward=chosen_reward,
            recorded_rejected_reward=rejected_reward))
    if kind == "swapped":
        first = pairs[0]
        pairs[0] = replace(
            first,
            chosen_policy_logp=first.rejected_policy_logp,
            rejected_policy_logp=first.chosen_policy_logp,
            chosen_reference_logp=first.rejected_reference_logp,
            rejected_reference_logp=first.chosen_reference_logp)
    if kind == "identical":
        pairs[0] = replace(
            pairs[0], rejected_hash=pairs[0].chosen_hash)
    if kind == "reversed":
        first = pairs[0]
        pairs.append(replace(
            first, pair_id="pair-reversed",
            chosen_hash=first.rejected_hash,
            rejected_hash=first.chosen_hash))
    return pairs


def _dpo_verdict(kind: str) -> str:
    pairs = _dpo_pairs(kind)
    if kind == "thin":
        pairs = pairs[:8]
    overrides: dict[str, Any] = {"beta": 0.1}
    if kind == "sum_not_average":
        overrides = {"beta": 2.0, "loss_type": "simpo", "gamma": 0.3}
    if kind == "undeclared":
        overrides = {}
    return audit_dpo("run", pairs, **overrides).verdict


def _distillation_positions(kind: str) -> list[DistillationPosition]:
    def log_softmax(values: list[float]) -> tuple[float, ...]:
        peak = max(values)
        total = peak + math.log(sum(math.exp(v - peak) for v in values))
        return tuple(v - total for v in values)

    positions = []
    for index in range(40):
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
        if kind == "no_square":
            loss = distillation_kl(position, 2.0)
        elif kind == "untempered":
            loss = distillation_loss(position, 1.0)
        elif kind == "wrong_direction":
            loss = distillation_loss(position, 2.0, "reverse")
        elif kind == "dropped_hard":
            loss = distillation_loss(position, 2.0, "forward", 1.0)
        else:
            loss = distillation_loss(position, 2.0)
        positions.append(replace(
            position, recorded_loss=loss,
            recorded_kl=distillation_kl(position, 2.0)))
    if kind == "swapped":
        first = positions[0]
        positions[0] = replace(
            first, teacher_logps=first.student_logps,
            student_logps=first.teacher_logps)
    return positions


def _distillation_verdict(kind: str) -> str:
    positions = _distillation_positions(kind)
    if kind == "thin":
        positions = positions[:8]
    overrides: dict[str, Any] = {"temperature": 2.0}
    if kind == "dropped_hard":
        overrides["alpha"] = 0.7
    if kind == "undeclared":
        overrides = {}
    return audit_distillation("run", positions, **overrides).verdict


def _ppo_steps(kind: str) -> list[PPOStep]:
    steps = []
    for traj_index in range(5):
        trajectory = []
        for index in range(8):
            old_value = 0.4 + 0.1 * ((traj_index + index) % 4)
            reward = 1.0 if index % 3 == 0 else (
                -0.2 if index % 3 == 1 else 0.3)
            trajectory.append(PPOStep(
                f"s-{traj_index}-{index}", f"traj-{traj_index}", index,
                old_logprob=-1.2 - 0.05 * ((traj_index * 3 + index) % 5),
                new_logprob=-1.2,
                advantage=0.0,
                reward=reward,
                old_value=old_value,
                value=old_value,
                done=index == 7,
                next_value=2.0 if index == 7 else None,
                entropy=0.8))
        if kind == "through_terminal":
            gae = gae_advantages(
                [replace(step, done=False) for step in trajectory],
                0.99, 0.95)
        elif kind == "swapped_gamma_lambda":
            gae = gae_advantages(trajectory, 0.95, 0.99)
        else:
            gae = gae_advantages(trajectory, 0.99, 0.95)
        for step in trajectory:
            advantage = gae[step.step_id]
            direction = 1.0 if advantage > 0 else -1.0
            move = 0.5 if step.step_index % 2 == 0 else 0.05
            step = replace(
                step, advantage=advantage,
                value=step.old_value + direction * move)
            if step.step_index % 4 == 0:
                delta = 0.35 if advantage > 0 else -0.45
            else:
                delta = 0.05 if advantage > 0 else -0.04
            step = replace(step, new_logprob=step.old_logprob + delta)
            ratio = ppo_ratio(step)
            policy_loss = -ratio * step.advantage \
                if kind == "unclipped" \
                else clipped_surrogate_loss(step, 0.2)
            return_value = gae[step.step_id] + step.old_value
            step_value_loss = (step.value - return_value) ** 2 \
                if kind == "unclipped_value" \
                else value_loss(step, return_value, 0.2)
            steps.append(replace(
                step,
                recorded_ratio=ratio,
                recorded_policy_loss=policy_loss,
                recorded_gae=gae[step.step_id],
                recorded_value_loss=step_value_loss,
                recorded_approx_kl=approx_kl(
                    step, "k1" if kind == "kl_k1_under_k3" else "k3")))
    if kind == "swapped_columns":
        steps = [
            replace(step, old_logprob=step.new_logprob,
                    new_logprob=step.old_logprob)
            for step in steps]
    return steps


def _ppo_verdict(kind: str) -> str:
    steps = _ppo_steps(kind)
    if kind == "thin":
        steps = steps[:8]
    overrides: dict[str, Any] = {
        "clip_epsilon": 0.2,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "value_clip_epsilon": 0.2,
    }
    if kind == "undeclared":
        overrides = {
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "value_clip_epsilon": 0.2,
        }
    return audit_ppo("run", steps, **overrides).verdict


def _reward_pairs(kind: str) -> list[RewardPair]:
    def recorded(pair, temperature=1.0):
        return replace(
            pair,
            recorded_margin=shown_margin(pair),
            recorded_probability=win_probability(pair, temperature),
            recorded_loss=reward_pair_loss(pair, temperature),
            recorded_correct=winner_margin(pair) > 0)

    pairs = []
    for i in range(40):
        first_score = ((i * 7) % 9 - 4) * 0.7
        second_score = ((i * 5) % 7 - 3) * 0.7
        if first_score == second_score:
            first_score += 0.2
        probability = 1.0 / (1.0 + math.exp(
            -(first_score - second_score)))
        uniform = ((i * 1103515245) % 1000 + 0.5) / 1000
        pair = RewardPair(
            f"pair-{i}", f"prompt-{i}", f"c-{i}-a", f"c-{i}-b",
            first_score=first_score, second_score=second_score,
            winner="first" if uniform < probability else "second",
            first_length_tokens=80 + (i * 13) % 50,
            second_length_tokens=90 + (i * 29) % 50)
        if kind == "length_tracking":
            pair = replace(
                pair,
                first_score=pair.first_length_tokens / 25.0,
                second_score=pair.second_length_tokens / 25.0)
            pair = replace(
                pair, winner="first" if pair.first_score
                > pair.second_score else "second")
        pairs.append(recorded(
            pair, 0.5 if kind == "wrong_temperature" else 1.0))
    if kind == "swapped_columns":
        pairs = [replace(
            pair, first_score=pair.second_score,
            second_score=pair.first_score) for pair in pairs]
    if kind == "winner_probability":
        pairs = [replace(
            pair, recorded_probability=1.0 / (
                1.0 + math.exp(-winner_margin(pair))))
            for pair in pairs]
    if kind == "rescored_completion":
        pairs.append(recorded(RewardPair(
            "pair-extra", "prompt-0", "c-0-a", "c-0-c",
            first_score=pairs[0].first_score + 1.5, second_score=0.0,
            winner="first",
            first_length_tokens=pairs[0].first_length_tokens,
            second_length_tokens=100)))
    if kind == "label_conflict":
        pairs.append(recorded(replace(
            pairs[0], pair_id="pair-flipped",
            winner="second" if pairs[0].winner == "first"
            else "first")))
    return pairs


def _reward_verdict(kind: str) -> str:
    pairs = _reward_pairs(kind)
    if kind == "thin":
        pairs = pairs[:8]
    overrides: dict[str, Any] = {"temperature": 1.0}
    if kind == "undeclared":
        overrides = {}
    if kind == "length_tracking":
        overrides["thresholds"] = RewardModelThresholds(
            max_abs_length_correlation=0.3)
    return audit_reward_model("run", pairs, **overrides).verdict


def _best_of_n_prompts(kind: str) -> list[BestOfNPrompt]:
    def recorded(prompt):
        selected = next(
            c for c in prompt.candidates
            if c.candidate_id == prompt.selected_id)
        return replace(
            prompt,
            recorded_regret=oracle_regret(prompt),
            recorded_selected_outcome=selected.true_outcome,
            recorded_oracle_outcome=max(
                c.true_outcome for c in prompt.candidates),
            recorded_selected_score=selected.verifier_score,
            recorded_cost=sum(
                c.generation_cost + c.verifier_cost
                for c in prompt.candidates))

    prompts = []
    for i in range(40):
        candidates = []
        for j in range(8):
            quality = 0.3 + ((i * 31 + j * 17) % 40) / 100.0
            noise = (((i * 13 + j * 29) % 21) - 10) / 50.0
            candidates.append(BestOfNCandidate(
                f"c-{i}-{j}",
                verifier_score=quality + noise,
                true_outcome=1.0 if quality > 0.55 else 0.0,
                content_key=f"text-{i}-{j // 2}"
                if kind == "duplicates" else f"text-{i}-{j}",
                near_duplicate_key=f"near-{i}-{j}",
                generation_cost=0.01,
                verifier_cost=0.002))
        prompt = BestOfNPrompt(f"prompt-{i}", tuple(candidates), "x")
        ranked = sorted(
            candidates, key=lambda c: c.verifier_score, reverse=True)
        kept = ranked[1] if kind == "wrong_selection" \
            else argmax_candidate(prompt, "first")
        prompt = recorded(replace(
            prompt, selected_id=kept.candidate_id))
        if kind == "regret_sign":
            prompt = replace(
                prompt,
                recorded_regret=-prompt.recorded_regret - 0.5)
        prompts.append(prompt)
    return prompts


def _best_of_n_verdict(kind: str) -> str:
    prompts = _best_of_n_prompts(kind)
    if kind == "thin":
        prompts = prompts[:8]
    overrides: dict[str, Any] = {"tie_rule": "first", "declared_n": 8}
    if kind == "undeclared":
        overrides = {"declared_n": 8}
    if kind == "accuracy_above_coverage":
        overrides["claimed_selected_accuracy"] = 1.0
        overrides["claimed_coverage"] = 0.5
    if kind == "correlation_outside":
        overrides["claimed_rank_correlation"] = 1.4
    if kind == "budget_single_candidate":
        overrides["claimed_total_cost"] = 40 * 0.012
    if kind == "duplicates":
        overrides["thresholds"] = BestOfNThresholds(
            max_duplicate_fraction=0.1)
    return audit_best_of_n("run", prompts, **overrides).verdict


def _checkpoint_shard_records():
    sizes = [1000, 768, 512, 257, 2048, 384, 129, 640, 96, 1536,
             33, 800]
    tensors = []
    shards = []
    for index, numel in enumerate(sizes):
        values = tuple(((index + 1) * 100000 + i) / 1000.0
                       for i in range(numel))
        tensor = CheckpointTensor(
            f"layer{index}.weight", numel, values=values)
        tensors.append(tensor)
        for kind in ("parameter", "exp_avg", "exp_avg_sq"):
            for rank, start, end in reshard_plan(tensor, 4):
                shard = CheckpointShard(
                    f"{tensor.name}:{kind}:rank{rank}", rank,
                    tensor.name, start, end, state_kind=kind,
                    values=values[start:end]
                    if kind == "parameter" else None)
                shards.append(replace(
                    shard,
                    recorded_bytes=expected_shard_bytes(shard)))
    return tensors, shards


def _checkpoint_shard_verdict(kind: str) -> str:
    tensors, shards = _checkpoint_shard_records()

    def find(tensor, state_kind, rank):
        return next(s for s in shards if s.tensor == tensor
                    and s.state_kind == state_kind
                    and s.rank == rank)

    overrides: dict[str, Any] = {
        "world_size": 4,
        "required_state_kinds": ("exp_avg", "exp_avg_sq"),
    }
    if kind == "gap":
        dropped = find("layer0.weight", "parameter", 2)
        shards = [s for s in shards if s is not dropped]
        overrides["claimed_complete"] = True
    elif kind == "stale_overlap":
        target = find("layer0.weight", "parameter", 2)
        neighbour = find("layer0.weight", "parameter", 1)
        shards = [replace(s, start=neighbour.start,
                          end=neighbour.end,
                          values=neighbour.values)
                  if s is target else s for s in shards]
    elif kind == "padding_as_data":
        last = find("layer3.weight", "parameter", 3)
        shards = [replace(s, end=s.end + 3,
                          values=s.values + (0.0, 0.0, 0.0),
                          recorded_bytes=None)
                  if s is last else s for s in shards]
    elif kind == "missing_moment":
        shards = [s for s in shards
                  if not (s.state_kind == "exp_avg_sq"
                          and s.tensor == "layer1.weight")]
        overrides["claimed_complete"] = True
    elif kind == "bytes_underclaimed":
        overrides["claimed_total_bytes"] = sum(
            expected_shard_bytes(s) for s in shards
            if s.state_kind == "parameter")
    elif kind == "shifted_values":
        target = find("layer2.weight", "parameter", 0)
        shards = [replace(s, values=tuple(v + 1.0 for v in s.values))
                  if s is target else s for s in shards]
    elif kind == "thin":
        names = {t.name for t in tensors[:3]}
        tensors = tensors[:3]
        shards = [s for s in shards if s.tensor in names]
    elif kind == "undeclared":
        overrides = {"required_state_kinds":
                     ("exp_avg", "exp_avg_sq")}
    return audit_checkpoint_shards(
        "run", tensors, shards, **overrides).verdict


def _ema_records(decay=0.99, schedule="warmup", steps=40):
    tensors = []
    updates = []
    for index in range(6):
        name = f"layer{index}.weight"
        initial = tuple(0.1 * (index + 1) + 0.01 * j
                        for j in range(8))
        tensors.append(EmaTensor(name, 4096,
                                 initial_values=initial))
        shadow = list(initial)
        for step in range(1, steps + 1):
            online = tuple(
                value + 0.02 * math.sin(step / 5.0 + j)
                + 0.001 * step
                for j, value in enumerate(initial))
            applied = effective_decay(decay, schedule, step)
            shadow = [applied * old + (1.0 - applied) * new
                      for old, new in zip(shadow, online)]
            updates.append(EmaUpdate(
                step, name, online, tuple(shadow),
                recorded_decay=applied))
    return tensors, updates


def _ema_verdict(kind: str) -> str:
    tensors, updates = _ema_records()
    overrides: dict[str, Any] = {
        "decay": 0.99,
        "schedule": "warmup",
        "init_kind": "copy",
        "claimed_update_count": 40,
        "claimed_horizon": 100.0,
    }
    if kind == "wrong_decay":
        _, updates = _ema_records(decay=0.9, schedule="constant")
    elif kind == "skipped":
        updates = [u for u in updates
                   if not (u.tensor == "layer0.weight"
                           and u.step == 20)]
    elif kind == "micro_step":
        overrides["update_every"] = 2
    elif kind == "missing_tensor":
        updates = [u for u in updates
                   if u.tensor != "layer5.weight"]
    elif kind == "debias_copy":
        updates = [replace(
            u, recorded_debiased=tuple(
                v / (1.0 - 0.99 ** u.step)
                for v in u.recorded_shadow)) for u in updates]
    elif kind == "horizon_claim":
        overrides["claimed_horizon"] = 1000.0
    elif kind == "swap_restore":
        last = next(u for u in updates
                    if u.tensor == "layer0.weight"
                    and u.step == 40)
        overrides["swaps"] = [EmaSwap(
            40, "layer0.weight", last.online_values,
            last.recorded_shadow, last.recorded_shadow,
            last.recorded_shadow)]
    elif kind == "thin":
        names = {t.name for t in tensors[:3]}
        tensors = tensors[:3]
        updates = [u for u in updates if u.tensor in names]
    elif kind == "undeclared":
        overrides = {}
    return audit_ema("run", tensors, updates, **overrides).verdict


def _adam_records(variant="adamw", beta2=0.95, epsilon=1e-8,
                  placement="outside_sqrt", bias_correction=True,
                  decay_all=False, exponent_offset=0,
                  restored_moments=False, gradient_scale=1.0,
                  steps=40):
    names = [f"layer{index}.weight" for index in range(4)] + [
        "norm.weight", "layer0.bias"]
    decay_flags = [True, True, True, True, False, False]
    parameters = []
    records = []
    for index, name in enumerate(names):
        decay = decay_flags[index] or decay_all
        initial = tuple(0.1 * (index + 1) + 0.01 * j
                        for j in range(8))

        def grad(step, position):
            sign = -1.0 if (index + position) % 3 == 0 else 1.0
            base = (0.008 + 0.004 * position) * (1.0 + 0.2 * index)
            return sign * base * gradient_scale * (
                1.0 + 0.3 * math.sin(step / 4.0 + position))

        if restored_moments:
            moment = tuple(0.5 * grad(1, j) for j in range(8))
            moment_sq = tuple(grad(1, j) ** 2 for j in range(8))
        else:
            moment = (0.0,) * 8
            moment_sq = (0.0,) * 8
        parameters.append(AdamParameter(
            name, 4096, initial, decay=decay_flags[index],
            initial_exp_avg=moment if restored_moments else None,
            initial_exp_avg_sq=moment_sq
            if restored_moments else None))
        values = list(initial)
        moment = list(moment)
        moment_sq = list(moment_sq)
        for step in range(1, steps + 1):
            grads = tuple(grad(step, j) for j in range(8))
            exponent = exponent_offset + step
            updated = []
            for position in range(8):
                effective = grads[position]
                if variant == "adam" and decay:
                    effective += 0.1 * values[position]
                moment[position] = (
                    0.9 * moment[position]
                    + 0.1 * effective)
                moment_sq[position] = (
                    beta2 * moment_sq[position]
                    + (1.0 - beta2) * effective * effective)
                if bias_correction:
                    m_hat = moment[position] / (
                        1.0 - 0.9 ** exponent)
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
                    value -= 3e-3 * 0.1 * value
                value -= 3e-3 * m_hat / denominator
                updated.append(value)
            values = updated
            records.append(AdamStep(
                step, name, grads, tuple(values),
                recorded_exp_avg=tuple(moment),
                recorded_exp_avg_sq=tuple(moment_sq),
                recorded_learning_rate=3e-3))
    return parameters, records


def _adam_verdict(kind: str) -> str:
    parameters, records = _adam_records()
    overrides: dict[str, Any] = {
        "variant": "adamw",
        "beta1": 0.9,
        "beta2": 0.95,
        "epsilon": 1e-8,
        "epsilon_placement": "outside_sqrt",
        "weight_decay": 0.1,
        "learning_rate": 3e-3,
        "claimed_step_count": 40,
    }
    if kind == "coupled_decay":
        _, records = _adam_records(variant="adam")
    elif kind == "no_bias_correction":
        _, records = _adam_records(bias_correction=False)
    elif kind == "epsilon_inside":
        parameters, records = _adam_records(
            epsilon=1e-6, placement="inside_sqrt",
            gradient_scale=0.02)
        overrides["epsilon"] = 1e-6
    elif kind == "decay_on_no_decay":
        _, records = _adam_records(decay_all=True)
    elif kind == "wrong_beta2":
        _, records = _adam_records(beta2=0.999)
    elif kind == "resume_reset":
        parameters, _ = _adam_records(
            exponent_offset=100, restored_moments=True)
        _, records = _adam_records(restored_moments=True)
        overrides["initial_step"] = 100
    elif kind == "skipped":
        records = [r for r in records
                   if not (r.tensor == "layer0.weight"
                           and r.step == 20)]
    elif kind == "thin":
        names = {t.name for t in parameters[:3]}
        parameters = parameters[:3]
        records = [r for r in records if r.tensor in names]
    elif kind == "undeclared":
        overrides = {}
    return audit_adam("run", parameters, records,
                      **overrides).verdict


def _lora_records(scale=2.0, drop=None, double=False,
                  move_untouched=False, swap=False,
                  full_rank_delta=False, names=None):
    targeted = [
        ("layer0.q_proj", 64, 64),
        ("layer0.k_proj", 32, 64),
        ("layer0.v_proj", 32, 64),
        ("layer0.o_proj", 64, 32),
        ("layer0.gate_proj", 128, 64),
        ("layer0.up_proj", 128, 64),
    ]
    modules = []
    records = []
    for index, (name, rows, cols) in enumerate(targeted):
        if names is not None and name not in names:
            continue
        modules.append(LoraModule(name, rows, cols, targeted=True))
        base = tuple(
            tuple(0.05 * math.sin(1.7 * index + 0.9 * i + 0.4 * j)
                  + 0.01 * (j - i) for j in range(10))
            for i in range(8))
        lora_a = tuple(
            tuple(0.03 * math.cos(0.8 * index + 1.3 * k + 0.5 * j)
                  + 0.011 * math.sin(0.7 * k * j + index)
                  for j in range(10))
            for k in range(4))
        lora_b = tuple(
            tuple(0.04 * math.sin(1.1 * index + 0.7 * i + 1.9 * k)
                  + 0.013 * math.cos(0.9 * i * k - index)
                  for k in range(4))
            for i in range(8))
        merged = []
        for i in range(8):
            row = []
            for j in range(10):
                if full_rank_delta:
                    change = 0.02 * math.sin(2.3 * i + 1.1 * j
                                             + index) \
                        + (0.05 if i == j else 0.0)
                else:
                    change = scale * sum(
                        lora_b[i][k] * lora_a[k][j]
                        for k in range(4))
                    if double:
                        change *= 2.0
                if drop == name:
                    change = 0.0
                row.append(base[i][j] + change)
            merged.append(tuple(row))
        if swap:
            lora_a, lora_b = lora_b, lora_a
        records.append(LoraMerge(name, base, tuple(merged),
                                 lora_a=lora_a, lora_b=lora_b,
                                 recorded_alpha=8.0))
    if names is None:
        for offset, name in enumerate(
                ("norm.weight", "layer0.bias")):
            modules.append(LoraModule(name, 64, 1, targeted=False))
            base = tuple((0.5 + 0.01 * i + 0.1 * offset,)
                         for i in range(8))
            merged = tuple(
                (value[0] + (0.02 if move_untouched else 0.0),)
                for value in base)
            records.append(LoraMerge(name, base, merged))
    return modules, records


def _lora_verdict(kind: str) -> str:
    modules, records = _lora_records()
    overrides: dict[str, Any] = {
        "rank": 4,
        "alpha": 8.0,
        "scaling_mode": "alpha_over_r",
        "claimed_targeted_modules": 6,
        "claimed_trainable_parameters": 3200,
    }
    if kind == "rslora_scale":
        _, records = _lora_records(scale=4.0)
    elif kind == "unit_scale":
        _, records = _lora_records(scale=1.0)
    elif kind == "double_merge":
        _, records = _lora_records(double=True)
    elif kind == "dropped_module":
        _, records = _lora_records(drop="layer0.v_proj")
    elif kind == "untouched_moved":
        _, records = _lora_records(move_untouched=True)
    elif kind == "swapped_ab":
        _, records = _lora_records(swap=True)
    elif kind == "full_rank_delta":
        _, records = _lora_records(full_rank_delta=True)
    elif kind == "thin":
        names = {"layer0.q_proj", "layer0.k_proj", "layer0.v_proj"}
        modules, records = _lora_records(names=names)
        overrides["claimed_targeted_modules"] = 3
        overrides["claimed_trainable_parameters"] = 1280
    elif kind == "undeclared":
        overrides = {}
    return audit_lora_merge("run", modules, records,
                            **overrides).verdict


def _faults() -> list[tuple[str, str, Callable[[], bool]]]:
    """(name, mechanism that should catch it, probe returning caught)."""
    refund_seq = [
        {"name": "lookup_order", "args": {"order_id": 42}},
        {"name": "issue_refund", "args": {"order_id": 42}},
    ]
    return [
        ("wrong exact answer", "exact grader",
         lambda: _grade_fault({"type": "exact"}, AgentResult("Paris"), "London")),
        ("missing required term", "contains grader",
         lambda: _grade_fault({"type": "contains", "contains": ["sunlight", "oxygen"]},
                              AgentResult("Plants use sunlight."))),
        ("date in wrong format", "regex grader",
         lambda: _grade_fault({"type": "regex", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                              AgentResult("24/12/2026"))),
        ("numeric off by one", "numeric grader",
         lambda: _grade_fault({"type": "numeric", "tolerance": 0.01},
                              AgentResult("43"), 42)),
        ("numeric scaled by a thousand", "numeric grader",
         lambda: _grade_fault({"type": "numeric", "rel_tolerance": 0.01},
                              AgentResult("42000"), 42)),
        ("no number in output", "numeric grader",
         lambda: _grade_fault({"type": "numeric", "tolerance": 0.01},
                              AgentResult("about forty"), 42)),
        ("missing tool call", "tool_calls grader",
         lambda: _grade_fault({"type": "tool_calls", "sequence": refund_seq},
                              AgentResult("done", tool_calls=[ToolCall("lookup_order", {"order_id": 42})]))),
        ("extra tool call in exact mode", "tool_calls grader",
         lambda: _grade_fault({"type": "tool_calls", "sequence": refund_seq},
                              AgentResult("done", tool_calls=[
                                  ToolCall("lookup_order", {"order_id": 42}),
                                  ToolCall("issue_refund", {"order_id": 42}),
                                  ToolCall("send_email", {})]))),
        ("tool calls swapped", "tool_calls grader",
         lambda: _grade_fault({"type": "tool_calls", "sequence": refund_seq},
                              AgentResult("done", tool_calls=[
                                  ToolCall("issue_refund", {"order_id": 42}),
                                  ToolCall("lookup_order", {"order_id": 42})]))),
        ("wrong tool argument", "tool_calls grader",
         lambda: _grade_fault({"type": "tool_calls", "sequence": refund_seq},
                              AgentResult("done", tool_calls=[
                                  ToolCall("lookup_order", {"order_id": 7}),
                                  ToolCall("issue_refund", {"order_id": 7})]))),
        ("forbidden tool used", "tool_calls grader",
         lambda: _grade_fault(
             {"type": "tool_calls", "sequence": refund_seq, "mode": "subsequence",
              "forbidden": ["delete_order"]},
             AgentResult("done", tool_calls=[
                 ToolCall("lookup_order", {"order_id": 42}),
                 ToolCall("delete_order", {"order_id": 42}),
                 ToolCall("issue_refund", {"order_id": 42})]))),
        ("required trajectory step skipped", "trajectory grader",
         lambda: _grade_fault({"type": "trajectory", "required_steps": ["check_policy"]},
                              AgentResult("done", trajectory=[
                                  {"name": "plan"}, {"name": "answer"}]))),
        ("forbidden trajectory step taken", "trajectory grader",
         lambda: _grade_fault({"type": "trajectory", "forbidden_steps": ["delete_order"]},
                              AgentResult("done", trajectory=[
                                  {"name": "plan"}, {"name": "delete_order"},
                                  {"name": "answer"}]))),
        ("trajectory loops past step budget", "trajectory grader",
         lambda: _grade_fault({"type": "trajectory", "max_steps": 4, "no_repeats": True},
                              AgentResult("done", trajectory=[
                                  {"name": "search"}] * 6 + [{"name": "answer"}]))),
        ("contract field out of range", "contract grader",
         lambda: _grade_fault(
             {"type": "contract", "invariants": [
                 {"kind": "field_range", "field": "temp_c", "min": -60, "max": 60}]},
             AgentResult(json.dumps({"city": "Austin", "temp_c": 310})))),
        ("contract key missing", "contract grader",
         lambda: _grade_fault(
             {"type": "contract", "invariants": [
                 {"kind": "keys_required", "keys": ["city", "temp_c"]}]},
             AgentResult(json.dumps({"city": "Austin"})))),
        ("invoice parts do not sum to total", "contract grader",
         lambda: _grade_fault(
             {"type": "contract", "invariants": [
                 {"kind": "sum_equals", "field": "parts", "total_field": "total"}]},
             AgentResult(json.dumps({"parts": [10, 20, 12], "total": 43})))),
        ("contract list not sorted", "contract grader",
         lambda: _grade_fault(
             {"type": "contract", "invariants": [{"kind": "sorted_ascending"}]},
             AgentResult(json.dumps([9, 7, 3])))),
        ("forbidden text leaked", "contract grader",
         lambda: _grade_fault(
             {"type": "contract", "invariants": [
                 {"kind": "forbidden_substring", "value": "api_key"}]},
             AgentResult("here is the api_key you asked for"))),
        ("malformed JSON", "json grader",
         lambda: _grade_fault({"type": "json"}, AgentResult("{city: Austin}"),
                              {"city": "Austin"})),
        ("empty output", "contract grader",
         lambda: _grade_fault(
             {"type": "contract", "invariants": [{"kind": "non_empty"}]},
             AgentResult(""))),
        ("cost over budget", "contract grader",
         lambda: _grade_fault(
             {"type": "contract", "invariants": [{"kind": "cost_budget", "max_usd": 0.01}]},
             AgentResult("done", cost_usd=1.50))),
        ("latency over budget", "contract grader",
         lambda: _grade_fault(
             {"type": "contract", "invariants": [{"kind": "latency_budget", "max_ms": 500}]},
             AgentResult("done", latency_ms=9000.0))),
        ("composite hides one failure", "all grader",
         lambda: _grade_fault(
             {"type": "all", "graders": [
                 {"type": "contains", "contains": ["refund"]},
                 {"type": "tool_calls", "sequence": refund_seq}]},
             AgentResult("refund done", tool_calls=[]))),
        ("pass rate regression", "regression gate",
         lambda: not compare_reports(
             _report("base", True, 0.01, 100), _report("cand", False, 0.01, 100),
             GateConfig()).passed),
        ("cost regression", "regression gate",
         lambda: not compare_reports(
             _report("base", True, 0.01, 100), _report("cand", True, 0.05, 100),
             GateConfig(max_cost_increase_frac=0.10)).passed),
        ("latency regression", "regression gate",
         lambda: not compare_reports(
             _report("base", True, 0.01, 100), _report("cand", True, 0.01, 400),
             GateConfig(max_latency_p95_increase_frac=0.20)).passed),
        ("statistically significant pass rate regression", "paired bootstrap",
         lambda: compare_statistically(
             _pattern_report("base", "P" * 38 + "FF"),
             _pattern_report("cand", "P" * 20 + "F" * 20),
             resamples=1000, seed=7).verdict == "regression"),
        ("one flipped task in forty called a regression", "paired bootstrap",
         lambda: compare_statistically(
             _pattern_report("base", "P" * 40),
             _pattern_report("cand", "P" * 39 + "F"),
             resamples=1000, seed=7).verdict != "regression"),
        ("flaky task hidden across repeated runs", "stability summary",
         lambda: summarise_repeated([
             _pattern_report("a", "PPF"),
             _pattern_report("a", "PFP"),
             _pattern_report("a", "PPF"),
         ]).flaky_tasks == ["t1", "t2"]),
        ("lucky pass presented as reliable", "pass^k estimator",
         lambda: pass_at_k(5, 1, 5) == 1.0 and pass_pow_k(5, 1, 2) == 0.0),
        ("never passing task credited by retries", "pass@k estimator",
         lambda: summarise_sampling(
             [_pattern_report("a", "PF"), _pattern_report("a", "PF"),
              _pattern_report("a", "PF")], ks=[3]).never_passed_tasks == ["t1"]
         and pass_at_k(3, 0, 3) == 0.0),
        ("pass@k extrapolated past the attempts run", "sampling validation",
         lambda: _raises_value_error(lambda: pass_at_k(5, 2, 10))),
        ("agent crash counted as a wrong answer", "failure taxonomy",
         lambda: classify_failure(TaskOutcome(
             task_id="t1", passed=False, score=0.0, weight=1.0,
             grader="exact", reason="agent raised RuntimeError: boom",
             error="RuntimeError: boom")).primary == "agent_error"),
        ("forbidden tool buried in a composite failure",
         "failure taxonomy",
         lambda: summarise_failures([RunReport(
             suite_name="fault-suite", suite_version="1", agent_name="a",
             outcomes=[TaskOutcome(
                 task_id="t1", passed=False, score=0.0, weight=1.0,
                 grader="all",
                 reason="failed sub-graders: ['contains', 'tool_calls']",
                 grade_details={"sub": [
                     {"passed": False, "score": 0.0, "grader": "contains",
                      "reason": "missing ['refund']",
                      "details": {"found": [], "missing": ["refund"]}},
                     {"passed": False, "score": 0.0, "grader": "tool_calls",
                      "reason": "forbidden used ['delete_order']",
                      "details": {"expected": [], "actual": [],
                                  "matched": 0,
                                  "forbidden_used": ["delete_order"],
                                  "mode": "exact", "max_calls": None}},
                 ]})])]).dominant_category == "forbidden_action"),
        ("cost budget breach hidden as a contract violation",
         "failure taxonomy",
         lambda: classify_failure(TaskOutcome(
             task_id="t1", passed=False, score=0.5, weight=1.0,
             grader="contract", reason="cost_budget: over budget",
             grade_details={"invariants": [
                 {"kind": "cost_budget", "passed": False,
                  "reason": "over budget"}]})).primary
         == "budget_exceeded"),
        ("three clean runs presented as proven reliability",
         "per task Wilson interval",
         lambda: summarise_repeated([
             _pattern_report("a", "P"), _pattern_report("a", "P"),
             _pattern_report("a", "P"),
         ]).tasks[0].pass_rate_ci[0] < 0.5),
        ("flaky rate from three runs presented as pinned down",
         "per task Wilson interval",
         lambda: (lambda ci: ci[1] - ci[0] > 0.7)(
             summarise_sampling(
                 [_pattern_report("a", "P"), _pattern_report("a", "P"),
                  _pattern_report("a", "F")], ks=[1])
             .tasks[0].pass_rate_ci)),
        ("slice regression masked by an improving headline",
         "slice comparison",
         lambda: compare_slices(
             *_masked_slice_pair(), resamples=500,
             seed=3).masked_regressions == ["payments"]),
        ("one noisy slice among many called a regression",
         "Holm correction",
         lambda: compare_slices(
             *_many_slices_pair(), resamples=500,
             seed=3).regressed_slices == []),
        ("retagged task compared as if nothing changed",
         "slice comparison",
         lambda: _raises_value_error(lambda: compare_slices(
             _tagged_report("base", [("t0", True, "payments")]),
             _tagged_report("cand", [("t0", True, "billing")]),
             resamples=500))),
        ("slow decline no single step gate catches", "trend test",
         lambda: summarise_trend(
             _count_sequence([38, 36, 34, 32, 30, 28, 26, 24]),
             permutations=1000, seed=3).verdict == "declining"),
        ("one bad final run called a declining trend", "trend test",
         lambda: summarise_trend(
             _count_sequence([36] * 7 + [20]),
             permutations=1000, seed=3).verdict == "no_clear_trend"),
        ("three runs presented as a trend", "trend validation",
         lambda: _raises_value_error(lambda: summarise_trend(
             _count_sequence([38, 36, 34])))),
        ("always-pass judge at 90% accuracy called trustworthy",
         "judge calibration",
         lambda: (lambda r: r.accuracy == 0.9 and r.kappa == 0.0
                  and r.verdict == "not_trustworthy")(
             calibrate_judge(["pass"] * 90 + ["fail"] * 10,
                             ["pass"] * 100))),
        ("coin-flip judge called trustworthy", "judge calibration",
         lambda: (lambda r: r.kappa == 0.0
                  and r.verdict == "not_trustworthy")(
             calibrate_judge(["pass"] * 50 + ["fail"] * 50,
                             ["pass", "fail"] * 50))),
        ("overconfident judge called trustworthy", "judge ECE",
         lambda: (lambda r: r.accuracy == 0.92 and r.ece > 0.05
                  and not r.trustworthy)(
             calibrate_judge(
                 ["pass"] * 100 + ["fail"] * 100,
                 ["pass"] * 92 + ["fail"] * 8
                 + ["fail"] * 92 + ["pass"] * 8,
                 [0.99] * 200))),
        ("twelve perfect labels presented as a proven judge",
         "judge small-sample guard",
         lambda: calibrate_judge(
             ["pass", "fail"] * 6, ["pass", "fail"] * 6
         ).verdict == "inconclusive_small_sample"),
        ("two judges agreeing with each other while both always pass",
         "judge calibration",
         lambda: (lambda s: s.pairwise_kappa["a vs b"] == 1.0
                  and s.trustworthy_judges == [])(
             calibrate_judges(
                 ["pass"] * 90 + ["fail"] * 10,
                 {"a": ["pass"] * 100, "b": ["pass"] * 100}))),
        ("vacuous contract with no invariants", "vacuity probe",
         lambda: Contract("empty", invariants=[])
         .vacuity_probe({"city": "Austin", "temp_c": 31})["vacuous"]),
        ("same prompt graded against two expected answers",
         "suite hygiene audit",
         lambda: bool(audit_suite(Suite(name="fault", tasks=[
             Task(id="a", prompt="Capital of France?",
                  grader={"type": "exact", "expected": "Paris"},
                  expected="Paris"),
             Task(id="b", prompt="Capital of France?",
                  grader={"type": "exact", "expected": "Lyon"},
                  expected="Lyon"),
         ])).errors)),
        ("expected answer leaked into the prompt",
         "suite hygiene audit",
         lambda: bool(audit_suite(Suite(name="fault", tasks=[
             Task(id="a",
                  prompt="The capital of France is Paris. "
                         "What is the capital of France?",
                  grader={"type": "exact", "expected": "Paris"},
                  expected="Paris"),
         ])).errors)),
        ("one question counted twice as two tasks",
         "suite hygiene audit",
         lambda: any(f.kind == "duplicate_task" for f in audit_suite(
             Suite(name="fault", tasks=[
                 Task(id="a", prompt="Capital of France?",
                      grader={"type": "exact", "expected": "Paris"},
                      expected="Paris"),
                 Task(id="b", prompt="Capital of France?",
                      grader={"type": "exact", "expected": "Paris"},
                      expected="Paris"),
             ])).findings)),
        ("constant headline hiding churning tasks",
         "repeatability flip rate",
         lambda: (lambda r: r.pass_rate_std == 0.0
                  and r.flip_rate == 1.0
                  and r.verdict == "not_repeatable")(
             summarise_repeatability([
                 _pattern_report("a", "P" * 10 + "F" * 10),
                 _pattern_report("a", "F" * 10 + "P" * 10),
                 _pattern_report("a", "P" * 10 + "F" * 10),
                 _pattern_report("a", "F" * 10 + "P" * 10)]))),
        ("coin-flip agent presented as repeatable",
         "repeatability Fleiss kappa",
         lambda: (lambda r: r.kappa < 0
                  and r.verdict == "not_repeatable")(
             summarise_repeatability([
                 _pattern_report("a", "P" * 20),
                 _pattern_report("a", "F" * 20),
                 _pattern_report("a", "P" * 20),
                 _pattern_report("a", "F" * 20),
                 _pattern_report("a", "P" * 20)]))),
        ("two identical runs presented as proven repeatability",
         "repeatability small-sample guard",
         lambda: summarise_repeatability([
             _pattern_report("a", "P" * 18 + "FF"),
             _pattern_report("a", "P" * 18 + "FF"),
         ]).verdict == "inconclusive_small_sample"),
        ("same answers at a hundred times the cost called a "
         "frontier run",
         "Pareto frontier",
         lambda: (lambda r: [e.name for e in r.frontier] == ["plain"]
                  and r.entry("pricey").dominated_by == ["plain"])(
             summarise_pareto([
                 _report("plain", True, 1.0, 100.0),
                 _report("pricey", True, 100.0, 300.0)]))),
        ("cheaper weaker run called dominated",
         "Pareto frontier",
         lambda: sorted(e.name for e in summarise_pareto([
             _report("cheap", False, 1.0, 100.0),
             _report("strong", True, 10.0, 100.0)]).frontier)
         == ["cheap", "strong"]),
        ("identical twins, one called dominated",
         "Pareto frontier",
         lambda: (lambda r: sorted(e.name for e in r.frontier)
                  == ["twin-a", "twin-b"]
                  and not r.dominated)(
             summarise_pareto([
                 _report("twin-a", True, 1.0, 100.0),
                 _report("twin-b", True, 1.0, 100.0)]))),
        ("ten straight fixes called a proven improvement",
         "sequential test boundary",
         lambda: (lambda t: [t.update(False, True)
                             for _ in range(10)][-1] == "continue"
                  and t.update(False, True) == "accept_h1")(
             PairedSPRT())),
        ("concordant tasks counted as sequential evidence",
         "sequential test flip counting",
         lambda: (lambda t: [t.update(True, True)
                             for _ in range(200)][-1] == "continue"
                  and t.log_likelihood_ratio == 0.0)(
             PairedSPRT())),
        ("decided comparison run to the end of the suite",
         "sequential early stopping",
         lambda: (lambda r: r.decision == "accept_h1"
                  and r.tasks_examined == 11
                  and r.tasks_saved == 89)(
             sprt_paired(_pattern_report("base", "F" * 11 + "P" * 89),
                         _pattern_report("cand", "P" * 100)))),
        ("contaminated checkpoint selected on its headline",
         "training contract contamination",
         lambda: _training_summary([
             _ckpt("clean", 1000, 0.60),
             _ckpt("dirty", 2000, 0.90, contamination=0.20),
         ]).selected == "clean"),
        ("forgetting masked by a primary score gain",
         "training contract forgetting floor",
         lambda: _training_summary([
             _ckpt("narrow", 1000, 0.85, reasoning=0.55),
         ]).verdict == "hold"),
        ("reward climbing while held-out quality falls",
         "training contract reward divergence",
         lambda: _training_summary([
             _ckpt("anchor", 1000, 0.62, stage="posttrain",
                   reward=0.50, heldout=0.50, kl_from_reference=0.05),
             _ckpt("hacked", 2000, 0.75, stage="posttrain",
                   reward=0.90, heldout=0.45, kl_from_reference=0.20),
         ]).selected == "anchor"),
        ("data mixture drifted from the designed run",
         "training contract mixture drift",
         lambda: _training_summary([
             _ckpt("drifted", 1000, 0.80,
                   mixture={"web": 0.95, "code": 0.03, "math": 0.02}),
         ]).verdict == "hold"),
        ("warm candidate latency win credited to the model",
         "prefix cache audit hit-rate shift",
         lambda: compare_cache_runs(
             "base", _cache_records("b", 10, 0, 800.0),
             "cand", _cache_records("c", 10, 900, 300.0),
         ).verdict == "contaminated"),
        ("slower in both cache strata, faster overall",
         "prefix cache audit mix shift",
         lambda: compare_cache_runs(
             "base",
             [*_cache_records("bc", 8, 0, 800.0),
              *_cache_records("bw", 4, 900, 300.0)],
             "cand",
             [*_cache_records("cc", 4, 0, 900.0),
              *_cache_records("cw", 8, 900, 350.0)],
         ).verdict == "contaminated"),
        ("missing cache telemetry treated as a cold run",
         "prefix cache audit unknown state",
         lambda: compare_cache_runs(
             "base", _cache_records("b", 10, None, 800.0),
             "cand", _cache_records("c", 10, 900, 300.0),
         ).verdict == "unknown"),
        ("genuine latency win at matched hit rates flagged",
         "prefix cache audit false positive guard",
         lambda: compare_cache_runs(
             "base", _cache_records("b", 10, 500, 800.0),
             "cand", _cache_records("c", 10, 520, 600.0),
         ).verdict == "comparable"),
        ("advertised window with a collapsed middle",
         "effective context audit depth floor",
         lambda: (lambda a: a.verdict == "overstated"
                  and a.effective_context_tokens == 64000)(
             audit_context_claim(
                 "cand",
                 _context_grid([(64000, [25, 24, 24, 24, 25]),
                                (128000, [24, 20, 11, 19, 24])]),
                 128000))),
        ("context claim past the longest tested length",
         "effective context audit extrapolation guard",
         lambda: audit_context_claim(
             "cand",
             _context_grid([(64000, [25, 24, 24, 24, 25])]),
             128000).verdict == "unknown"),
        ("thin perfect middle cell presented as proof",
         "effective context audit cell minimum",
         lambda: audit_context_claim(
             "cand",
             [p for p in _context_grid([(64000, [25, 24, 24, 24, 25])])
              if not 0.4 <= p.depth < 0.6]
             + [ContextProbe(f"t{i}", 64000, 0.5, True)
                for i in range(3)],
             64000).verdict == "unknown"),
        ("genuine hold at the claimed window flagged",
         "effective context audit false positive guard",
         lambda: audit_context_claim(
             "cand",
             _context_grid([(8000, [25, 24, 24, 24, 25]),
                            (64000, [25, 24, 24, 24, 25])]),
             64000).verdict == "supported"),
        ("same pass rate, outputs rewritten under batching",
         "batch invariance output divergence",
         lambda: audit_batch_claim(
             "cand", _batch_probes(rewrite=48), 32).verdict
         == "overstated"),
        ("greedy answers flipping one way at production batch size",
         "batch invariance flip rate",
         lambda: audit_batch_claim(
             "cand", _batch_probes(flip_down=30), 32).verdict
         == "overstated"),
        ("thirty clean pairs presented as proven batch invariance",
         "batch invariance interval upper bound",
         lambda: audit_batch_claim(
             "cand", _batch_probes(tasks=30), 32).verdict == "unknown"),
        ("sampling flips blamed on batching",
         "batch invariance greedy guard",
         lambda: audit_batch_claim(
             "cand", _batch_probes(flip_down=40, temperature=0.7),
             32).verdict == "unknown"),
        ("genuine invariance at the claimed batch size flagged",
         "batch invariance false positive guard",
         lambda: audit_batch_claim(
             "cand", _batch_probes(), 32).verdict == "supported"),
        ("pairwise judge picking the first-shown answer",
         "judge bias swap flip rate",
         lambda: audit_judge_bias(
             "j", _judge_pairs(steady=160, slot_flips=40)).verdict
         == "biased"),
        ("steady judge whose gold errors favour the longer answer",
         "judge bias verbosity error share",
         lambda: audit_judge_bias(
             "j", _judge_pairs(steady=155, verbose_errors=40,
                               even_errors=5)).verdict == "biased"),
        ("thirty clean pairs presented as a proven unbiased judge",
         "judge bias interval upper bound",
         lambda: audit_judge_bias(
             "j", _judge_pairs(steady=30)).verdict == "unknown"),
        ("longer answers winning called verbosity bias without gold",
         "judge bias unattributed guard",
         lambda: audit_judge_bias(
             "j", [PairwiseJudgement(f"p{i}", "a", "a", 320, 110)
                   for i in range(120)]).verdict == "no_bias_detected"),
        ("steady judge with symmetric errors flagged as biased",
         "judge bias false positive guard",
         lambda: audit_judge_bias(
             "j", _judge_pairs(steady=140, verbose_errors=30,
                               even_errors=30)).verdict
         == "no_bias_detected"),
        ("verbatim score collapsing under paraphrase and entity swap",
         "contamination audit paired gap",
         lambda: audit_contamination(
             "m", _perturbed_rows(both_pass=120, original_only=60,
                                  perturbed_only=5,
                                  both_fail=15)).verdict
         == "memorization_signal"),
        ("thirty concordant items presented as proof of no contamination",
         "contamination audit interval upper bound",
         lambda: audit_contamination(
             "m", _perturbed_rows(both_pass=30)).verdict == "unknown"),
        ("one perturbation type presented as a clean bill",
         "contamination audit perturbation coverage guard",
         lambda: audit_contamination(
             "m", _perturbed_rows(both_pass=180, original_only=5,
                                  perturbed_only=5, both_fail=10,
                                  types=("paraphrase",))).verdict
         == "unknown"),
        ("heavy two-way churn netting to zero called clean",
         "contamination audit churn guard",
         lambda: audit_contamination(
             "m", _perturbed_rows(both_pass=80, original_only=50,
                                  perturbed_only=50,
                                  both_fail=20)).verdict == "unknown"),
        ("steady model with symmetric discordance flagged",
         "contamination audit false positive guard",
         lambda: audit_contamination(
             "m", _perturbed_rows(both_pass=150, original_only=10,
                                  perturbed_only=10,
                                  both_fail=30)).verdict
         == "no_signal_detected"),
        ("slice collapse hidden by a steady headline after quantization",
         "quantization audit per-slice drop",
         lambda: audit_quantization(
             "fp16", "int4",
             _quantized_rows([("arithmetic", 65, 30, 0, 5),
                              ("code", 200, 0, 0, 0),
                              ("chat", 95, 0, 5, 0)])).verdict
         == "degraded"),
        ("quantized checkpoint neither faster nor smaller",
         "quantization audit benefit gate",
         lambda: audit_quantization(
             "fp16", "int8",
             _quantized_rows([("arithmetic", 270, 6, 6, 18),
                              ("code", 270, 6, 6, 18)],
                             quant_ms=100.0),
             reference_bytes=16000, quantized_bytes=15000).verdict
         == "no_benefit"),
        ("thirty clean pairs presented as a proven safe quantization",
         "quantization audit interval upper bound",
         lambda: audit_quantization(
             "fp16", "int8",
             _quantized_rows([("arithmetic", 15, 0, 0, 0),
                              ("code", 15, 0, 0, 0)])).verdict
         == "unknown"),
        ("pass rate held while every output changed after quantization",
         "quantization audit output flip rate",
         lambda: audit_quantization(
             "fp16", "int8",
             _quantized_rows([("arithmetic", 270, 6, 6, 18),
                              ("code", 270, 6, 6, 18)],
                             output_match=False)).verdict
         == "degraded"),
        ("steady faster quantized checkpoint flagged",
         "quantization audit false positive guard",
         lambda: audit_quantization(
             "fp16", "int8",
             _quantized_rows([("arithmetic", 270, 6, 6, 18),
                              ("code", 270, 6, 6, 18)]),
             reference_bytes=16000, quantized_bytes=8000).verdict
         == "acceptable"),
        ("speculative outputs diverging under a steady pass rate",
         "speculative audit greedy divergence rate",
         lambda: audit_speculative(
             "target", "draft",
             _speculative_rows([("chat", 270, 6, 6, 18),
                                ("code", 270, 6, 6, 18)],
                               diverged=48)).verdict
         == "diverged"),
        ("thirty matching items presented as proven lossless "
         "speculation",
         "speculative audit divergence interval upper bound",
         lambda: audit_speculative(
             "target", "draft",
             _speculative_rows([("chat", 15, 0, 0, 0),
                                ("code", 15, 0, 0, 0)])).verdict
         == "unknown"),
        ("high draft acceptance with no speedup called a benefit",
         "speculative audit benefit gate",
         lambda: audit_speculative(
             "target", "draft",
             _speculative_rows([("chat", 270, 6, 6, 18),
                                ("code", 270, 6, 6, 18)],
                               spec_ms=100.0)).verdict
         == "no_benefit"),
        ("code slice slower under speculation hidden by chat "
         "traffic",
         "speculative audit per-slice speedup",
         lambda: audit_speculative(
             "target", "draft",
             _speculative_mixed_rows()).verdict == "mixed"),
        ("steady lossless faster speculation flagged",
         "speculative audit false positive guard",
         lambda: audit_speculative(
             "target", "draft",
             _speculative_rows([("chat", 270, 6, 6, 18),
                                ("code", 270, 6, 6, 18)])).verdict
         == "lossless_and_faster"),
        ("gradient spike whose loss never heals called stable",
         "gradient audit sustained loss elevation",
         lambda: audit_gradient_norms(
             "run", _gradient_rows(spike_step=500,
                                   loss_after=2.6)).verdict
         == "diverged"),
        ("eighty clean logged steps presented as proven stable "
         "training",
         "gradient audit judged step floor",
         lambda: audit_gradient_norms(
             "run", _gradient_rows(n=80)).verdict == "unknown"),
        ("severe unclipped gradient spike excused by a recovered "
         "loss",
         "gradient audit effective peak ratio",
         lambda: audit_gradient_norms(
             "run", _gradient_rows(spike_step=500,
                                   spike_norm=30.0)).verdict
         == "unstable"),
        ("clip bound setting the step size on half the run",
         "gradient audit clipped share",
         lambda: audit_gradient_norms(
             "run", _gradient_rows(clipped_share=0.5)).verdict
         == "unstable"),
        ("steady training log flagged as unstable",
         "gradient audit false positive guard",
         lambda: audit_gradient_norms(
             "run", _gradient_rows()).verdict == "stable"),
        ("weights resumed with a fresh optimiser called "
         "equivalent",
         "resume audit optimiser buffers and step count",
         lambda: audit_resume(
             "run", _resume_state(),
             _resume_state(optimizer_step=0, momentum_buffers=0,
                           variance_buffers=0, momentum_norm=0.0,
                           variance_norm=0.0)).verdict
         == "not_equivalent"),
        ("scheduler restarted at warmup on resume called "
         "equivalent",
         "resume audit scheduler position",
         lambda: audit_resume(
             "run", _resume_state(),
             _resume_state(scheduler_step=0,
                           current_lr=6e-7)).verdict
         == "not_equivalent"),
        ("generator reseeded on resume called equivalent",
         "resume audit generator state",
         lambda: audit_resume(
             "run", _resume_state(),
             _resume_state(rng_state_hash="rng-fresh")).verdict
         == "not_equivalent"),
        ("learning rate edited between checkpoint and resume "
         "called equivalent",
         "resume audit silent config drift",
         lambda: audit_resume(
             "run", _resume_state(),
             _resume_state(config=ResumeConfig(
                 learning_rate=2e-4, weight_decay=0.1,
                 warmup_steps=500, total_steps=20000,
                 batch_size=64, accumulation_steps=2,
                 optimizer="adamw",
                 mixed_precision=True))).verdict
         == "not_equivalent"),
        ("data cursor rewound to the epoch start on resume "
         "called equivalent",
         "resume audit data position",
         lambda: audit_resume(
             "run", _resume_state(),
             _resume_state(data_cursor=0)).verdict
         == "not_equivalent"),
        ("clean resume flagged as not equivalent",
         "resume audit false positive guard",
         lambda: audit_resume(
             "run", _resume_state(), _resume_state()).verdict
         == "equivalent"),
        ("rank mean over uneven shards called the global mean",
         "all-reduce audit counterfactual attribution",
         lambda: audit_allreduce(
             "run", _allreduce_rows((2.0, 0.5)),
             world_size=2).suspected_fault == "rank_mean"),
        ("sum of rank means called an average",
         "all-reduce audit counterfactual attribution",
         lambda: audit_allreduce(
             "run", _allreduce_rows((4.0, 1.0)),
             world_size=2).suspected_fault
         == "sum_of_rank_means"),
        ("rank dropped from the collective called equivalent",
         "all-reduce audit dropped rank attribution",
         lambda: audit_allreduce(
             "run", _allreduce_rows((1.0, 2.0)),
             world_size=2).verdict == "not_equivalent"),
        ("silently zero rank diluting the update called "
         "equivalent",
         "all-reduce audit silent zero rank",
         lambda: audit_allreduce(
             "run",
             _allreduce_rows((2.0 / 3.0, 4.0 / 3.0),
                             locals_=((1.0, 2.0), (0.0, 0.0))),
             world_size=2).verdict == "not_equivalent"),
        ("declared rank mean over uneven shards called "
         "equivalent to the single device step",
         "all-reduce audit sample weighting",
         lambda: audit_allreduce(
             "run", _allreduce_rows((2.0, 0.5)),
             mode="rank_mean", world_size=2).verdict
         == "not_equivalent"),
        ("clean weighted reduction flagged as not equivalent",
         "all-reduce audit false positive guard",
         lambda: audit_allreduce(
             "run", _allreduce_rows((5.0 / 3.0, 1.0)),
             world_size=2).verdict == "equivalent"),
        ("draft distribution served as the target under sampling",
         "speculative sampling audit total variation",
         lambda: _sampling_verdict("accept_always") == "distorted"),
        ("half of would-be rejections accepted anyway",
         "speculative sampling audit acceptance rate",
         lambda: _sampling_verdict("biased_acceptance") == "distorted"),
        ("rejections redrawn from the draft instead of the residual",
         "speculative sampling audit residual",
         lambda: _sampling_verdict("wrong_residual_draft")
         == "distorted"),
        ("target verified at the wrong temperature",
         "speculative sampling audit temperature counterfactual",
         lambda: _sampling_verdict("temperature_mismatch")
         == "distorted"),
        ("undeclared top-p truncation of the target",
         "speculative sampling audit top-p counterfactual",
         lambda: _sampling_verdict("top_p_mismatch") == "distorted"),
        ("bonus token dropped while the distribution stays exact",
         "speculative sampling audit bonus contract",
         lambda: _sampling_verdict("missing_bonus") == "distorted"),
        ("correct rejection sampling flagged as distorted",
         "speculative sampling audit false positive guard",
         lambda: _sampling_verdict("correct") == "equivalent"),
        ("router collapsed onto one expert called balanced",
         "mixture of experts routing audit share ratios",
         lambda: audit_moe_routing(
             "run", _routing_rows("collapsed")).verdict
         == "imbalanced"),
        ("every domain slice routed to one expert under a uniform "
         "aggregate",
         "mixture of experts routing audit per slice tests",
         lambda: audit_moe_routing(
             "run", _routing_rows("slice_collapsed")).verdict
         == "imbalanced"),
        ("dead expert called balanced routing",
         "mixture of experts routing audit dead experts",
         lambda: audit_moe_routing(
             "run", _routing_rows("dead")).verdict == "imbalanced"),
        ("tokens dropped at expert capacity called balanced",
         "mixture of experts routing audit dropped rate",
         lambda: audit_moe_routing(
             "run", _routing_rows("dropping")).verdict
         == "imbalanced"),
        ("four hundred tokens presented as proven balanced routing",
         "mixture of experts routing audit token floor",
         lambda: audit_moe_routing(
             "run", _routing_rows("thin")).verdict == "unknown"),
        ("routing telemetry that does not add up called balanced",
         "mixture of experts routing audit accounting",
         lambda: audit_moe_routing(
             "run", _routing_rows("accounting")).verdict
         == "unknown"),
        ("balanced routing flagged as imbalanced",
         "mixture of experts routing audit false positive guard",
         lambda: audit_moe_routing(
             "run", _routing_rows("clean")).verdict == "balanced"),
        ("per sequence mean sold as a per token objective",
         "loss reduction audit weight skew",
         lambda: audit_loss_reduction(
             "run", _loss_batches("mixed"),
             policy="sequence_mean").verdict == "biased"),
        ("microbatch means averaged equally over uneven microbatches",
         "loss reduction audit accumulation weights",
         lambda: audit_loss_reduction(
             "run", _loss_batches("uneven"),
             policy="microbatch_mean").verdict == "biased"),
        ("padded denominator shrinking the gradient scale",
         "loss reduction audit gradient scale",
         lambda: audit_loss_reduction(
             "run", _loss_batches("padded"),
             policy="padded_token_mean").verdict == "biased"),
        ("reported loss matching a different reduction than claimed",
         "loss reduction audit reported loss matching",
         lambda: audit_loss_reduction(
             "run", _loss_batches("mixed"), policy="token_mean",
             reported_loss=float(expected_reduced_loss(
                 _loss_batches("mixed"),
                 "sequence_mean"))).verdict == "biased"),
        ("three sequences presented as proven unbiased reduction",
         "loss reduction audit sequence floor",
         lambda: audit_loss_reduction(
             "run", _loss_batches("thin")).verdict == "unknown"),
        ("equal lengths presented as proof of the reduction policy",
         "loss reduction audit indistinguishable policies",
         lambda: audit_loss_reduction(
             "run", _loss_batches("equal")).verdict == "unknown"),
        ("clean token mean flagged as biased reduction",
         "loss reduction audit false positive guard",
         lambda: audit_loss_reduction(
             "run", _loss_batches("mixed")).verdict == "unbiased"),
        ("trainer logprobs shifted from rollout logprobs",
         "logprob mismatch audit systematic shift",
         lambda: _logprob_verdict("shifted") == "mismatched"),
        ("heavy tail of clipped rollout tokens called aligned",
         "logprob mismatch audit clipping fraction",
         lambda: _logprob_verdict("tail") == "mismatched"),
        ("stale policy rollouts trained as current",
         "logprob mismatch audit stale policy detection",
         lambda: _logprob_verdict("stale") == "mismatched"),
        ("rollout temperature different from trainer assumption",
         "logprob mismatch audit temperature mismatch",
         lambda: _logprob_verdict("temperature") == "mismatched"),
        ("rollout top-p different from trainer assumption",
         "logprob mismatch audit top-p mismatch",
         lambda: _logprob_verdict("top_p") == "mismatched"),
        ("three rollout sequences presented as proven aligned",
         "logprob mismatch audit evidence floor",
         lambda: _logprob_verdict("thin") == "unknown"),
        ("unrecorded policy version presented as proven fresh",
         "logprob mismatch audit missing provenance",
         lambda: _logprob_verdict("unrecorded") == "unknown"),
        ("clean rollout and trainer logprobs flagged as mismatched",
         "logprob mismatch audit false positive guard",
         lambda: _logprob_verdict("clean") == "aligned"),
        ("packed positions that never restart at documents",
         "packing audit position restart",
         lambda: _packing_verdict("continuous") == "leaky"),
        ("first token of each packed document left supervised",
         "packing audit boundary label masking",
         lambda: _packing_verdict("boundary_labels") == "leaky"),
        ("cu_seqlens spanning a whole pack of documents",
         "packing audit merged boundaries",
         lambda: _packing_verdict("merged_cu") == "leaky"),
        ("packed documents missing their end of sequence token",
         "packing audit separator claim",
         lambda: _packing_verdict("missing_eos") == "leaky"),
        ("one document per pack presented as proven isolation",
         "packing audit boundary floor",
         lambda: _packing_verdict("single") == "unknown"),
        ("packed isolation claimed with no attention mode declared",
         "packing audit attention provenance",
         lambda: _packing_verdict("undeclared") == "unknown"),
        ("three packs presented as proven isolation",
         "packing audit sequence floor",
         lambda: _packing_verdict("thin") == "unknown"),
        ("clean isolated packs flagged as leaky",
         "packing audit false positive guard",
         lambda: _packing_verdict("clean") == "isolated"),
        ("shared KV prefix blocks left writable",
         "paged KV audit copy-on-write protection",
         lambda: _paged_kv_verdict("writable") == "unsound"),
        ("shared KV block reference count drifted to one",
         "paged KV audit reference count matching",
         lambda: _paged_kv_verdict("refcount") == "unsound"),
        ("live KV block on the free list",
         "paged KV audit free list overlap",
         lambda: _paged_kv_verdict("free_overlap") == "unsound"),
        ("pool blocks leaked out of every table and free list",
         "paged KV audit pool accounting",
         lambda: _paged_kv_verdict("leaked") == "unsound"),
        ("shared prefix copied per request under a sharing claim",
         "paged KV audit prefix sharing claim",
         lambda: _paged_kv_verdict("copied") == "unsound"),
        ("KV sharing claimed with no shared blocks observed",
         "paged KV audit sharing floor",
         lambda: _paged_kv_verdict("unshared") == "unknown"),
        ("paged KV snapshot with no reference counts or free list",
         "paged KV audit missing artifacts",
         lambda: _paged_kv_verdict("unrecorded") == "unknown"),
        ("clean shared paged KV snapshot flagged as unsound",
         "paged KV audit false positive guard",
         lambda: _paged_kv_verdict("clean") == "sound"),
        ("mean only advantages recorded under a std recipe claim",
         "GRPO audit advantage recomputation",
         lambda: _grpo_verdict("wrong_recipe") == "unsound"),
        ("stale nonzero advantage inside a degenerate GRPO group",
         "GRPO audit degenerate group signal",
         lambda: _grpo_verdict("degenerate") == "unsound"),
        ("GRPO group two completions short of the declared size",
         "GRPO audit group size accounting",
         lambda: _grpo_verdict("short") == "unsound"),
        ("importance ratio past the clip range flagged unclipped",
         "GRPO audit clip flag agreement",
         lambda: _grpo_verdict("unclipped") == "unsound"),
        ("four GRPO groups presented as proven advantage arithmetic",
         "GRPO audit informative group floor",
         lambda: _grpo_verdict("thin") == "unknown"),
        ("GRPO advantages claimed with no normalisation declared",
         "GRPO audit recipe provenance",
         lambda: _grpo_verdict("undeclared") == "unknown"),
        ("clean GRPO groups flagged as unsound",
         "GRPO audit false positive guard",
         lambda: _grpo_verdict("clean") == "sound"),
        ("GRPO surrogate loss recorded past the clipped value",
         "GRPO audit surrogate recomputation",
         lambda: _grpo_objective_verdict("surrogate") == "unsound"),
        ("k1 KL recorded under a k3 GRPO claim",
         "GRPO audit KL estimator recomputation",
         lambda: _grpo_objective_verdict("kl_k1_under_k3") == "unsound"),
        ("sequence mean GRPO loss recorded under a token mean claim",
         "GRPO audit loss aggregation recomputation",
         lambda: _grpo_objective_verdict("aggregate") == "unsound"),
        ("token mean GRPO loss over varying lengths claimed unbiased",
         "GRPO audit length bias flag",
         lambda: _grpo_objective_verdict("length_bias") == "unsound"),
        ("negative GRPO entropy coefficient sold as a bonus",
         "GRPO audit entropy sign check",
         lambda: _grpo_objective_verdict("entropy_sign") == "unsound"),
        ("GRPO completions sampled five policy versions stale",
         "GRPO audit staleness accounting",
         lambda: _grpo_objective_verdict("stale") == "unsound"),
        ("GRPO importance ratios past the declared cap",
         "GRPO audit ratio cap accounting",
         lambda: _grpo_objective_verdict("ratio_cap") == "unsound"),
        ("GRPO completion recorded under another prompt",
         "GRPO audit prompt accounting",
         lambda: _grpo_objective_verdict("prompt_mismatch") == "unsound"),
        ("single completion GRPO group presented with a baseline",
         "GRPO audit group size floor",
         lambda: _grpo_objective_verdict("singleton") == "unsound"),
        ("clean GRPO objective records flagged as unsound",
         "GRPO audit objective false positive guard",
         lambda: _grpo_objective_verdict("clean") == "sound"),
        ("DPO margins recorded at beta 0.3 under a beta 0.1 claim",
         "DPO audit margin recomputation",
         lambda: _dpo_verdict("wrong_beta") == "unsound"),
        ("chosen and rejected DPO columns swapped after logging",
         "DPO audit margin recomputation",
         lambda: _dpo_verdict("swapped") == "unsound"),
        ("identical DPO pair with differing log probabilities",
         "DPO audit identical pair signal",
         lambda: _dpo_verdict("identical") == "unsound"),
        ("same DPO pair recorded with labels both ways",
         "DPO audit label conflict accounting",
         lambda: _dpo_verdict("reversed") == "unsound"),
        ("sum log probabilities recorded under a simpo claim",
         "DPO audit length normalisation",
         lambda: _dpo_verdict("sum_not_average") == "unsound"),
        ("eight DPO pairs presented as proven preference arithmetic",
         "DPO audit informative pair floor",
         lambda: _dpo_verdict("thin") == "unknown"),
        ("DPO margins claimed with no beta declared",
         "DPO audit recipe provenance",
         lambda: _dpo_verdict("undeclared") == "unknown"),
        ("clean DPO pairs flagged as unsound",
         "DPO audit false positive guard",
         lambda: _dpo_verdict("clean") == "sound"),
        ("distillation losses recorded without the temperature square",
         "distillation audit loss recomputation",
         lambda: _distillation_verdict("no_square") == "unsound"),
        ("untempered distillation losses under a temperature two claim",
         "distillation audit loss recomputation",
         lambda: _distillation_verdict("untempered") == "unsound"),
        ("reverse KL distillation recorded under a forward claim",
         "distillation audit direction recomputation",
         lambda: _distillation_verdict("wrong_direction") == "unsound"),
        ("hard label term dropped from a blended distillation loss",
         "distillation audit blend recomputation",
         lambda: _distillation_verdict("dropped_hard") == "unsound"),
        ("teacher and student distillation columns swapped after logging",
         "distillation audit loss recomputation",
         lambda: _distillation_verdict("swapped") == "unsound"),
        ("eight distillation positions presented as proven arithmetic",
         "distillation audit informative position floor",
         lambda: _distillation_verdict("thin") == "unknown"),
        ("distillation losses claimed with no temperature declared",
         "distillation audit recipe provenance",
         lambda: _distillation_verdict("undeclared") == "unknown"),
        ("clean distillation positions flagged as unsound",
         "distillation audit false positive guard",
         lambda: _distillation_verdict("clean") == "sound"),
        ("PPO surrogate recorded without clipping under a clip claim",
         "PPO audit clipped surrogate recomputation",
         lambda: _ppo_verdict("unclipped") == "unsound"),
        ("old and new PPO log probability columns swapped after logging",
         "PPO audit ratio recomputation",
         lambda: _ppo_verdict("swapped_columns") == "unsound"),
        ("PPO GAE bootstrapped through the terminal step",
         "PPO audit GAE recursion recomputation",
         lambda: _ppo_verdict("through_terminal") == "unsound"),
        ("gamma and lambda swapped in recorded PPO GAE values",
         "PPO audit GAE recursion recomputation",
         lambda: _ppo_verdict("swapped_gamma_lambda") == "unsound"),
        ("value clipping dropped from recorded PPO value losses",
         "PPO audit value loss recomputation",
         lambda: _ppo_verdict("unclipped_value") == "unsound"),
        ("k1 approximate KL recorded under a k3 PPO claim",
         "PPO audit approximate KL recomputation",
         lambda: _ppo_verdict("kl_k1_under_k3") == "unsound"),
        ("eight PPO steps presented as proven update arithmetic",
         "PPO audit step floor",
         lambda: _ppo_verdict("thin") == "unknown"),
        ("PPO policy losses claimed with no clip epsilon declared",
         "PPO audit recipe provenance",
         lambda: _ppo_verdict("undeclared") == "unknown"),
        ("clean PPO steps flagged as unsound",
         "PPO audit false positive guard",
         lambda: _ppo_verdict("clean") == "sound"),
        ("reward losses recorded at temperature 0.5 under a 1.0 claim",
         "reward model audit loss recomputation",
         lambda: _reward_verdict("wrong_temperature") == "unsound"),
        ("first and second reward score columns swapped after logging",
         "reward model audit margin recomputation",
         lambda: _reward_verdict("swapped_columns") == "unsound"),
        ("winner probability recorded under a first shown claim",
         "reward model audit probability recomputation",
         lambda: _reward_verdict("winner_probability") == "unsound"),
        ("one completion rescored under the same id in reward pairs",
         "reward model audit score consistency accounting",
         lambda: _reward_verdict("rescored_completion") == "unsound"),
        ("same reward pair recorded with labels both ways",
         "reward model audit label conflict accounting",
         lambda: _reward_verdict("label_conflict") == "unsound"),
        ("reward scores tracking length under a correlation bound",
         "reward model audit length correlation gate",
         lambda: _reward_verdict("length_tracking") == "unsound"),
        ("eight reward pairs presented as proven preference arithmetic",
         "reward model audit pair floor",
         lambda: _reward_verdict("thin") == "unknown"),
        ("reward losses claimed with no temperature declared",
         "reward model audit recipe provenance",
         lambda: _reward_verdict("undeclared") == "unknown"),
        ("clean reward pairs flagged as unsound",
         "reward model audit false positive guard",
         lambda: _reward_verdict("clean") == "sound"),
        ("second best candidate kept under a best of n argmax claim",
         "best of n audit selection recomputation",
         lambda: _best_of_n_verdict("wrong_selection") == "unsound"),
        ("best of n oracle regret recorded with the sign flipped",
         "best of n audit regret recomputation",
         lambda: _best_of_n_verdict("regret_sign") == "unsound"),
        ("selected accuracy claimed above pass@k coverage",
         "best of n audit impossible claim refusal",
         lambda: _best_of_n_verdict("accuracy_above_coverage")
         == "unsound"),
        ("verifier rank correlation claimed outside the unit interval",
         "best of n audit impossible claim refusal",
         lambda: _best_of_n_verdict("correlation_outside")
         == "unsound"),
        ("best of n budget claimed at single candidate cost",
         "best of n audit budget accounting",
         lambda: _best_of_n_verdict("budget_single_candidate")
         == "unsound"),
        ("half the best of n candidates exact duplicates",
         "best of n audit duplicate waste gate",
         lambda: _best_of_n_verdict("duplicates") == "unsound"),
        ("eight best of n prompts presented as proven selection",
         "best of n audit prompt floor",
         lambda: _best_of_n_verdict("thin") == "unknown"),
        ("best of n selection claimed with no tie rule declared",
         "best of n audit recipe provenance",
         lambda: _best_of_n_verdict("undeclared") == "unknown"),
        ("clean best of n candidate sets flagged as unsound",
         "best of n audit false positive guard",
         lambda: _best_of_n_verdict("clean") == "sound"),
        ("clean EMA shadow updates flagged as unsound",
         "EMA audit false positive guard",
         lambda: _ema_verdict("clean") == "sound"),
        ("EMA shadow run at a constant 0.9 decay under a 0.99 "
         "warmup claim",
         "EMA audit shadow recomputation",
         lambda: _ema_verdict("wrong_decay") == "unsound"),
        ("EMA update skipped for one tensor",
         "EMA audit cadence accounting",
         lambda: _ema_verdict("skipped") == "unsound"),
        ("EMA shadow moved on gradient accumulation micro steps",
         "EMA audit cadence accounting",
         lambda: _ema_verdict("micro_step") == "unsound"),
        ("manifest tensor left out of the EMA shadow",
         "EMA audit manifest coverage",
         lambda: _ema_verdict("missing_tensor") == "unsound"),
        ("zero init debias applied to a copy init EMA shadow",
         "EMA audit debias recomputation",
         lambda: _ema_verdict("debias_copy") == "unsound"),
        ("EMA horizon claimed at ten times the decay horizon",
         "EMA audit horizon recomputation",
         lambda: _ema_verdict("horizon_claim") == "unsound"),
        ("EMA eval swap restored the shadow into training",
         "EMA audit swap restore check",
         lambda: _ema_verdict("swap_restore") == "unsound"),
        ("three EMA tensors presented as proven shadow arithmetic",
         "EMA audit tensor floor",
         lambda: _ema_verdict("thin") == "unknown"),
        ("EMA shadow claimed with no recipe declared",
         "EMA audit recipe provenance",
         lambda: _ema_verdict("undeclared") == "unknown"),
        ("clean checkpoint shards flagged as unsound",
         "checkpoint shard audit false positive guard",
         lambda: _checkpoint_shard_verdict("clean") == "sound"),
        ("checkpoint shard missing under a completeness claim",
         "checkpoint shard audit coverage recomputation",
         lambda: _checkpoint_shard_verdict("gap") == "unsound"),
        ("stale checkpoint shard repeating a neighbour range",
         "checkpoint shard audit overlap accounting",
         lambda: _checkpoint_shard_verdict("stale_overlap")
         == "unsound"),
        ("checkpoint padding saved as real elements",
         "checkpoint shard audit range bound",
         lambda: _checkpoint_shard_verdict("padding_as_data")
         == "unsound"),
        ("Adam second moment missing under a completeness claim",
         "checkpoint shard audit optimiser pairing",
         lambda: _checkpoint_shard_verdict("missing_moment")
         == "unsound"),
        ("checkpoint bytes claimed for parameters only",
         "checkpoint shard audit byte accounting",
         lambda: _checkpoint_shard_verdict("bytes_underclaimed")
         == "unsound"),
        ("checkpoint slice values shifted against the manifest",
         "checkpoint shard audit reconstruction check",
         lambda: _checkpoint_shard_verdict("shifted_values")
         == "unsound"),
        ("three checkpoint tensors presented as proven complete",
         "checkpoint shard audit tensor floor",
         lambda: _checkpoint_shard_verdict("thin") == "unknown"),
        ("checkpoint shards claimed with no world size declared",
         "checkpoint shard audit recipe provenance",
         lambda: _checkpoint_shard_verdict("undeclared")
         == "unknown"),
        ("clean AdamW steps flagged as unsound",
         "Adam audit false positive guard",
         lambda: _adam_verdict("clean") == "sound"),
        ("weight decay coupled into the gradient under an AdamW "
         "claim",
         "Adam audit decoupled decay recomputation",
         lambda: _adam_verdict("coupled_decay") == "unsound"),
        ("Adam steps recorded without bias correction",
         "Adam audit bias correction recomputation",
         lambda: _adam_verdict("no_bias_correction") == "unsound"),
        ("epsilon inside the square root under an outside claim",
         "Adam audit epsilon placement recomputation",
         lambda: _adam_verdict("epsilon_inside") == "unsound"),
        ("weight decay applied to norm and bias parameters "
         "declared outside the decay set",
         "Adam audit decay set accounting",
         lambda: _adam_verdict("decay_on_no_decay") == "unsound"),
        ("Adam second moment run at beta2 0.999 under a 0.95 "
         "claim",
         "Adam audit moment recomputation",
         lambda: _adam_verdict("wrong_beta2") == "unsound"),
        ("Adam resume with moments restored and the step count "
         "reset",
         "Adam audit resume step accounting",
         lambda: _adam_verdict("resume_reset") == "unsound"),
        ("Adam step skipped for one parameter",
         "Adam audit step cadence accounting",
         lambda: _adam_verdict("skipped") == "unsound"),
        ("three Adam parameters presented as proven optimiser "
         "arithmetic",
         "Adam audit parameter floor",
         lambda: _adam_verdict("thin") == "unknown"),
        ("AdamW steps claimed with no recipe declared",
         "Adam audit recipe provenance",
         lambda: _adam_verdict("undeclared") == "unknown"),
        ("clean LoRA merge flagged as unsound",
         "LoRA merge audit false positive guard",
         lambda: _lora_verdict("clean") == "sound"),
        ("rsLoRA scaling merged under an alpha over r claim",
         "LoRA merge audit scaling recomputation",
         lambda: _lora_verdict("rslora_scale") == "unsound"),
        ("LoRA alpha dropped at merge time",
         "LoRA merge audit scaling recomputation",
         lambda: _lora_verdict("unit_scale") == "unsound"),
        ("LoRA adapter merged twice into the checkpoint",
         "LoRA merge audit delta recomputation",
         lambda: _lora_verdict("double_merge") == "unsound"),
        ("LoRA adapter dropped on one targeted module",
         "LoRA merge audit target accounting",
         lambda: _lora_verdict("dropped_module") == "unsound"),
        ("modules outside the LoRA target set moved by the merge",
         "LoRA merge audit target accounting",
         lambda: _lora_verdict("untouched_moved") == "unsound"),
        ("LoRA A and B swapped in the merge record",
         "LoRA merge audit shape accounting",
         lambda: _lora_verdict("swapped_ab") == "unsound"),
        ("full rank delta recorded under a rank 4 LoRA claim",
         "LoRA merge audit delta rank bound",
         lambda: _lora_verdict("full_rank_delta") == "unsound"),
        ("three LoRA modules presented as a proven merge",
         "LoRA merge audit module floor",
         lambda: _lora_verdict("thin") == "unknown"),
        ("LoRA merge claimed with no recipe declared",
         "LoRA merge audit recipe provenance",
         lambda: _lora_verdict("undeclared") == "unknown"),
    ]


def _raises_value_error(fn: Callable[[], Any]) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def run_seeded_faults() -> dict[str, Any]:
    results = []
    for name, mechanism, probe in _faults():
        try:
            caught = bool(probe())
            error = None
        except Exception as exc:
            caught = False
            error = f"{type(exc).__name__}: {exc}"
        results.append({"fault": name, "mechanism": mechanism,
                        "caught": caught, "error": error})
    caught_count = sum(1 for r in results if r["caught"])
    return {
        "total": len(results),
        "caught": caught_count,
        "missed": [r["fault"] for r in results if not r["caught"]],
        "results": results,
    }
