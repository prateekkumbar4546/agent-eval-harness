"""agent_eval: a small, honest eval harness for agents.

Run a JSON task suite against any callable agent, grade answers, tool
calls, trajectories, and output contracts, account for cost and
latency, and gate regressions against a baseline run. Standard library
only.
"""

from .accounting import PriceTable, percentile, summarise
from .allreduce_audit import (
    AllReduceCheck,
    AllReduceSummary,
    AllReduceThresholds,
    RankGradient,
    ShardAssignment,
    ShardingSummary,
    allreduce_markdown,
    audit_allreduce,
    audit_sharding,
    compute_reduction,
    sharding_markdown,
    weight_distortion,
)
from .cache_audit import (
    CacheAuditThresholds,
    CacheComparison,
    CacheRunSummary,
    RequestCacheRecord,
    cache_audit_markdown,
    compare_cache_runs,
    summarise_cache_run,
)
from .agents import AGENTS, bad_agent, empty_agent, expensive_agent, good_agent
from .batch_invariance import (
    BatchClaimAudit,
    BatchInvarianceSummary,
    BatchInvarianceThresholds,
    BatchProbe,
    BatchSizeSummary,
    audit_batch_claim,
    batch_invariance_markdown,
    pairs_needed_for_tolerance,
    summarise_batch_invariance,
)
from .context_audit import (
    ContextAuditSummary,
    ContextAuditThresholds,
    ContextCell,
    ContextClaimAudit,
    ContextLengthSummary,
    ContextProbe,
    audit_context_claim,
    context_audit_markdown,
    probes_needed_for_floor,
    summarise_context_probes,
)
from .contamination_audit import (
    ContaminationSummary,
    ContaminationThresholds,
    PerturbationSummary,
    PerturbedProbe,
    audit_contamination,
    contamination_markdown,
    pairs_needed_for_gap_tolerance,
)
from .contracts import Contract, check_invariant
from .demo import load_bundled_suite, run_demo
from .failures import (
    CATEGORY_DESCRIPTIONS,
    FAILURE_CATEGORIES,
    CategorySummary,
    FailureClassification,
    FailureSummary,
    classify_failure,
    failures_markdown,
    summarise_failures,
)
from .graders import GRADERS, extract_number, grade
from .gradient_audit import (
    GradientStep,
    GradientSummary,
    GradientThresholds,
    SpikeEpisode,
    audit_gradient_norms,
    gradient_markdown,
    steps_needed_for_spike_rate,
)
from .hygiene import HygieneFinding, HygieneReport, audit_suite, hygiene_markdown
from .judge_bias import (
    JudgeBiasSummary,
    JudgeBiasThresholds,
    PairwiseJudgement,
    audit_judge_bias,
    judge_bias_markdown,
    pairs_needed_for_bias_tolerance,
)
from .judge import (
    CalibrationBin,
    ClassMetrics,
    JudgeCalibration,
    JudgeCalibrationSummary,
    JudgeGateThresholds,
    calibrate_judge,
    calibrate_judges,
    cohens_kappa,
    expected_calibration_error,
    judge_markdown,
)
from .leaderboard import leaderboard_markdown, report_markdown
from .loss_reduction_audit import (
    POLICIES,
    LossBatch,
    LossReductionSummary,
    LossReductionThresholds,
    LossSequence,
    SequenceWeight,
    SliceWeightSummary,
    audit_loss_reduction,
    expected_reduced_loss,
    loss_reduction_markdown,
    policy_weights,
    weight_skew,
)
from .logprob_mismatch_audit import (
    LogprobMismatchSummary,
    LogprobMismatchThresholds,
    RolloutSequence,
    SequenceDrift,
    audit_logprob_mismatch,
    clipping_fraction,
    kl_estimates,
    logprob_mismatch_markdown,
    sequence_drift,
    tokens_needed_for_delta_tolerance,
)
from .moe_audit import (
    ExpertShare,
    LayerRoutingSummary,
    MoeRoutingSummary,
    MoeRoutingThresholds,
    RoutingWindow,
    audit_moe_routing,
    effective_experts,
    load_balance_loss,
    moe_routing_markdown,
    tokens_needed_for_share_tolerance,
)
from .models import AgentInput, AgentResult, GradeResult, Suite, Task, ToolCall
from .packing_audit import (
    ATTENTION_MODES,
    PackedSequence,
    PackingSequenceSummary,
    PackingSummary,
    PackingThresholds,
    audit_packing,
    boundaries_needed_for_leak_tolerance,
    document_segments,
    expected_cu_seqlens,
    expected_position_ids,
    packing_markdown,
)
from .paged_kv_audit import (
    BlockTable,
    BlockTableSummary,
    PagedKVSummary,
    PagedKVThresholds,
    audit_paged_kv,
    blocks_needed,
    paged_kv_markdown,
    shared_blocks_needed_for_fault_tolerance,
)
from .distillation_audit import (
    DIRECTIONS,
    DistillationPosition,
    DistillationPositionSummary,
    DistillationSummary,
    DistillationThresholds,
    audit_distillation,
    distillation_kl,
    distillation_loss,
    distillation_markdown,
    positions_needed_for_fault_tolerance,
    tempered_logprob_distribution,
)
from .dpo_audit import (
    DPOPairSummary,
    DPOSummary,
    DPOThresholds,
    PreferencePair,
    audit_dpo,
    dpo_markdown,
    implicit_rewards,
    pair_margin,
    preference_loss,
    preference_pairs_needed_for_fault_tolerance,
)
from .grpo_audit import (
    GRPOCompletion,
    GRPOGroup,
    GRPOGroupSummary,
    GRPOSummary,
    GRPOThresholds,
    audit_grpo,
    group_advantages,
    groups_needed_for_fault_tolerance,
    grpo_markdown,
)
from .pareto import ParetoEntry, ParetoSummary, ParetoTradeoff, pareto_markdown, summarise_pareto
from .quantization_audit import (
    QuantizationSliceSummary,
    QuantizationSummary,
    QuantizationThresholds,
    QuantizedProbe,
    audit_quantization,
    pairs_needed_for_drop_tolerance,
    quantization_markdown,
)
from .regression import GateConfig, GateResult, compare_reports
from .resume_audit import (
    CheckpointState,
    ResumeCheck,
    ResumeConfig,
    ResumeSummary,
    ResumeThresholds,
    audit_resume,
    config_drift,
    resume_markdown,
)
from .repeatability import (
    RepeatabilitySummary,
    RepeatabilityThresholds,
    TaskRepeatability,
    fleiss_kappa,
    repeatability_markdown,
    runs_needed,
    summarise_repeatability,
)
from .runner import RunReport, TaskOutcome, read_traces, run_suite
from .sampling import (
    SamplingResult,
    SamplingSummary,
    TaskSampling,
    pass_at_k,
    pass_pow_k,
    run_sampling,
    summarise_sampling,
)
from .seeded_faults import run_seeded_faults
from .sequential import (
    PairedSPRT,
    SPRTPlan,
    SPRTResult,
    plan_sprt,
    sprt_markdown,
    sprt_paired,
    theta1_for_delta,
)
from .slices import SliceComparison, SliceSummary, compare_slices, holm_adjust, slices_markdown
from .speculative_audit import (
    SpeculativeProbe,
    SpeculativeSliceSummary,
    SpeculativeSummary,
    SpeculativeThresholds,
    audit_speculative,
    best_draft_length,
    expected_tokens_per_step,
    implied_acceptance_probability,
    pairs_needed_for_divergence_tolerance,
    speculative_markdown,
)
from .speculative_sampling import (
    SAMPLING_FAULTS,
    SamplingEquivalenceSummary,
    SamplingObservation,
    SamplingScenario,
    SamplingScenarioSummary,
    SamplingThresholds,
    audit_sampling_equivalence,
    residual_distribution,
    sampling_equivalence_markdown,
    simulate_speculative_sampling,
    tempered_distribution,
    theoretical_acceptance_rate,
    top_p_distribution,
    total_variation_distance,
    trials_needed_for_tv_tolerance,
)
from .stats import (
    RepeatedSummary,
    StatisticalComparison,
    TaskStability,
    compare_statistically,
    mcnemar_exact_p,
    summarise_repeated,
    wilson_interval,
)
from .suites import SuiteError, load_suite, save_suite, suite_from_dict, validate_suite
from .training import (
    CheckpointEval,
    CheckpointVerdict,
    TrainingContract,
    TrainingRunSummary,
    evaluate_training_run,
    mixture_drift,
    training_markdown,
)
from .trend import TaskTrend, TrendSummary, summarise_trend, trend_markdown

__version__ = "0.33.0"

__all__ = [
    "AGENTS", "CATEGORY_DESCRIPTIONS", "FAILURE_CATEGORIES", "GRADERS", "AgentInput", "AgentResult", "Contract",
    "BatchClaimAudit", "BatchInvarianceSummary",
    "BatchInvarianceThresholds", "BatchProbe", "BatchSizeSummary",
    "CacheAuditThresholds", "CacheComparison", "CacheRunSummary",
    "ContaminationSummary", "ContaminationThresholds", "PerturbationSummary", "PerturbedProbe",
    "CalibrationBin", "CategorySummary", "ClassMetrics",
    "ContextAuditSummary", "ContextAuditThresholds", "ContextCell",
    "ContextClaimAudit", "ContextLengthSummary", "ContextProbe",
    "FailureClassification", "FailureSummary",
    "GateConfig", "GateResult", "GradeResult", "GradientStep", "GradientSummary", "GradientThresholds", "SpikeEpisode", "JudgeBiasSummary",
    "CheckpointState", "ResumeCheck", "ResumeConfig", "ResumeSummary", "ResumeThresholds",
    "ExpertShare", "LayerRoutingSummary", "MoeRoutingSummary",
    "POLICIES", "LossBatch", "LossReductionSummary",
    "LossReductionThresholds", "LossSequence", "SequenceWeight",
    "SliceWeightSummary",
    "MoeRoutingThresholds", "RoutingWindow",
    "JudgeBiasThresholds", "JudgeCalibration",
    "LogprobMismatchSummary", "LogprobMismatchThresholds",
    "DPOPairSummary", "DPOSummary", "DPOThresholds", "PreferencePair",
    "DIRECTIONS", "DistillationPosition", "DistillationPositionSummary",
    "DistillationSummary", "DistillationThresholds",
    "BlockTable", "BlockTableSummary", "PagedKVSummary",
    "PagedKVThresholds",
    "ATTENTION_MODES", "PackedSequence", "PackingSequenceSummary",
    "PackingSummary", "PackingThresholds",
    "RolloutSequence", "SequenceDrift",
    "JudgeCalibrationSummary", "JudgeGateThresholds", "ParetoEntry", "ParetoSummary", "ParetoTradeoff", "PriceTable",
    "PairedSPRT", "RepeatedSummary", "RequestCacheRecord", "RepeatabilitySummary",
    "SPRTPlan", "SPRTResult", "RepeatabilityThresholds", "RunReport",
    "PairwiseJudgement", "QuantizationSliceSummary", "QuantizationSummary",
    "QuantizationThresholds", "QuantizedProbe", "SamplingResult", "SamplingSummary", "SliceComparison", "SliceSummary",
    "SAMPLING_FAULTS", "SamplingEquivalenceSummary", "SamplingObservation",
    "SamplingScenario", "SamplingScenarioSummary", "SamplingThresholds",
    "SpeculativeProbe", "SpeculativeSliceSummary", "SpeculativeSummary", "SpeculativeThresholds",
    "StatisticalComparison", "TaskRepeatability", "TaskSampling", "TaskStability", "TaskTrend", "TrendSummary",
    "CheckpointEval", "CheckpointVerdict", "Suite", "SuiteError", "Task", "TaskOutcome", "ToolCall", "TrainingContract", "TrainingRunSummary",
    "audit_batch_claim", "audit_contamination", "audit_gradient_norms", "gradient_markdown", "steps_needed_for_spike_rate", "audit_judge_bias", "audit_quantization", "audit_speculative",
    "audit_resume", "config_drift", "resume_markdown",
    "AllReduceCheck", "AllReduceSummary", "AllReduceThresholds",
    "RankGradient", "ShardAssignment", "ShardingSummary",
    "allreduce_markdown", "audit_allreduce", "audit_sharding",
    "compute_reduction", "sharding_markdown", "weight_distortion",
    "best_draft_length", "expected_tokens_per_step", "implied_acceptance_probability",
    "pairs_needed_for_divergence_tolerance", "speculative_markdown",
    "audit_sampling_equivalence", "residual_distribution",
    "sampling_equivalence_markdown", "simulate_speculative_sampling",
    "tempered_distribution", "theoretical_acceptance_rate",
    "top_p_distribution", "total_variation_distance",
    "trials_needed_for_tv_tolerance",
    "pairs_needed_for_drop_tolerance", "quantization_markdown", "contamination_markdown", "pairs_needed_for_gap_tolerance", "bad_agent", "batch_invariance_markdown",
    "cache_audit_markdown", "calibrate_judge", "calibrate_judges",
    "check_invariant", "classify_failure", "cohens_kappa",
    "compare_cache_runs", "compare_reports", "evaluate_training_run", "mixture_drift", "training_markdown",
    "compare_slices", "compare_statistically", "empty_agent",
    "expensive_agent", "expected_calibration_error",
    "extract_number", "failures_markdown", "fleiss_kappa", "good_agent",
    "HygieneFinding", "HygieneReport",
    "audit_context_claim", "audit_moe_routing", "audit_suite",
    "context_audit_markdown", "effective_experts",
    "load_balance_loss", "moe_routing_markdown",
    "tokens_needed_for_share_tolerance",
    "audit_distillation", "distillation_kl", "distillation_loss",
    "distillation_markdown", "positions_needed_for_fault_tolerance",
    "tempered_logprob_distribution",
    "audit_dpo", "dpo_markdown", "implicit_rewards", "pair_margin",
    "preference_loss", "preference_pairs_needed_for_fault_tolerance",
    "audit_grpo", "group_advantages",
    "groups_needed_for_fault_tolerance", "grpo_markdown",
    "audit_paged_kv", "blocks_needed", "paged_kv_markdown",
    "shared_blocks_needed_for_fault_tolerance",
    "audit_packing", "boundaries_needed_for_leak_tolerance",
    "document_segments", "expected_cu_seqlens",
    "expected_position_ids", "packing_markdown",
    "audit_logprob_mismatch", "clipping_fraction", "kl_estimates",
    "logprob_mismatch_markdown", "sequence_drift",
    "tokens_needed_for_delta_tolerance",
    "audit_loss_reduction", "expected_reduced_loss",
    "loss_reduction_markdown", "policy_weights", "weight_skew",
    "grade", "holm_adjust", "hygiene_markdown", "probes_needed_for_floor",
    "summarise_context_probes",
    "judge_bias_markdown", "judge_markdown", "pairs_needed_for_bias_tolerance",
    "pairs_needed_for_tolerance",
    "leaderboard_markdown", "load_bundled_suite", "load_suite", "mcnemar_exact_p", "pareto_markdown", "pass_at_k",
    "pass_pow_k", "percentile", "plan_sprt",
    "read_traces",
    "repeatability_markdown", "report_markdown", "run_demo", "run_sampling", "run_seeded_faults", "run_suite", "runs_needed",
    "save_suite", "suite_from_dict", "summarise", "summarise_cache_run", "summarise_repeated",
    "slices_markdown", "sprt_markdown", "sprt_paired", "summarise_failures", "summarise_pareto", "summarise_repeatability", "summarise_sampling",
    "summarise_batch_invariance", "summarise_trend", "trend_markdown",
    "theta1_for_delta", "validate_suite",
    "wilson_interval", "__version__",
]
