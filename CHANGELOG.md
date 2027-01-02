# Changelog

## 0.41.0 (2027-01-02)

LoRA adapter merge audit. A merged LoRA checkpoint usually rests
on a config line, rank and alpha and target modules, but the
arithmetic behind that line fails quietly. The scaling factor is
where most of it hides: alpha over r and the rsLoRA alpha over
sqrt(r) differ by a factor of sqrt(r), alpha dropped entirely
leaves the adapter at unit scale, and a merge run twice on an
already merged checkpoint adds the adapter twice while the config
still reads merged once. An adapter applied outside the target
set, a target module whose adapter was dropped on export, and A
and B swapped in the record all produce a checkpoint that loads,
runs, and is not the model the config describes.

- `LoraModule` carries a manifest name, full row and column
  counts, and whether the module is in the declared target set;
  `LoraMerge` carries base and merged probe blocks, the adapter
  matrices A and B over the matching probe rows and columns, and
  optionally the alpha the merge actually used. `audit_lora_merge`
  recomputes each targeted module as `base + scale * B @ A` under
  the declared scaling mode, `alpha_over_r`, `alpha_over_sqrt_r`,
  or `unit`. A recorded alpha against a declared one, a module
  outside the target set that moved or carries an adapter, a
  targeted module with no adapter, a manifest module with no
  record, a repeated or stray record, probe and adapter shape
  disagreement, an adapter rank against the declared rank, and a
  claimed trainable parameter or targeted module count that does
  not recompute from the manifest are faults. The recorded delta
  is also rank checked: `merged - base` for a rank r adapter has
  probe rank at most r, computed by Gaussian elimination with a
  pivot floor that respects the value tolerance, so a full fine
  tuning delta or a drifted base under a LoRA claim is priced by
  the rank it shows. Mean and largest absolute delta and the
  relative delta norm are gated when bounds are claimed.
  Undeclared recipe fields read `unknown` only where they could
  change the recomputation, so rank one makes the alpha mode
  immaterial and an alpha recorded on every targeted module needs
  no declared alpha; too few targeted modules, a thin probe
  block, and a delta that is zero on every targeted module also
  read `unknown`. A proven fault reads `unsound` at any sample
  size.
- Helpers: `lora_scaling`, `adapter_parameter_count`,
  `expected_merged`, `delta_matrix`, `matrix_rank`, and
  `modules_needed_for_floor`, plus the scaling mode table.
- `examples/lora_audit.py` works a constructed manifest of 6
  targeted modules at rank 4 and alpha 8 under alpha over r
  scaling, with a norm gain and a bias outside the target set.
  Clean records read `sound` at mean absolute delta 0.00247155,
  relative delta norm 0.0559896, largest delta rank 4, and 3200
  trainable parameters; rsLoRA scaling under the alpha over r
  claim reads `unsound` at 6 mismatched modules and 480
  mismatched probe elements with largest error 0.00664334, alpha
  dropped at 480 elements with largest error 0.00332167, a
  double merge at 480, the adapter dropped on v_proj at 1 module
  and 80 elements, the norm gain and bias moved at 2 modules and
  16 elements, A and B swapped on shape accounting, and a full
  rank delta at probe rank 8 under the rank 4 claim. Three
  targeted modules and an undeclared recipe each read `unknown`.
- Seeded-fault benchmark grows to 260 faults: LoRA rsLoRA scaling
  under an alpha over r claim, alpha dropped, double merge,
  dropped adapter module, untouched modules moved, swapped A and
  B, and full rank delta faults, thin manifest and undeclared
  recipe guards, plus a clean false positive guard. 260 of 260
  caught. A seeded sweep in the tests runs 12 LoRA fault families
  across 10 seeds each, 120 of 120 detected, with 10 clean record
  sets and 0 false positives.
- Records are constructed; nothing loaded a checkpoint, ran a
  model, or touched a device, and base values, adapter values,
  and merged values are taken as given. The audit checks recorded
  probe values, not the checkpoint: base values recorded from the
  wrong module, a scaling misreported the same way in every
  record, and faults touching unrecorded probe rows or columns
  pass as long as the recorded arithmetic is consistent. Only the
  three named scaling modes are recomputed, so DoRA magnitude
  vectors and merges that dequantise a quantised base first must
  be declared as what they are rather than borrowed under a plain
  LoRA claim. The rank bound only bites where the probe block is
  larger than the rank in both dimensions, and tolerance must sit
  below the size of the delta to see a wrong scaling at all.

## 0.40.0 (2027-01-02)

Adam and AdamW optimiser step audit. An Adam claim usually rests
on a config line, AdamW with betas and a weight decay, but the
arithmetic behind that line fails quietly. Weight decay folded
into the gradient is Adam with an L2 penalty rather than AdamW,
bias correction dropped or restarted after a resume that restored
the moments scales the early updates by the wrong factor, epsilon
inside the square root is a different optimiser from epsilon
outside it once the second moment is small, and decay applied to
biases and norm gains shrinks the tensors most recipes exclude
while the config still reads no decay.

- `AdamParameter` carries a manifest name, element count, initial
  probe values, whether weight decay applies, and optionally the
  moments a resumed run restored; `AdamStep` carries the step
  number, gradient probe values, recorded values after the step,
  and optionally recorded moments and the learning rate the step
  used. `audit_adam` recomputes each step under the declared
  variant, `adam` with decay coupled through the gradient or
  `adamw` with decay decoupled and scaled by the learning rate,
  the declared betas with bias correction at `initial_step` plus
  the recorded step number, and epsilon placed `outside_sqrt` or
  `inside_sqrt`. Recorded values or moments that disagree, a
  recorded second moment below zero, a step gap or repeat, a
  manifest parameter with no steps, a recorded learning rate
  against a declared fixed rate, and a claimed step count or mean
  update bound that does not recompute are faults. From zero
  moments the normalised update is also checked against the bound
  the declared betas allow at each step, net of decoupled decay.
  Undeclared recipe fields read `unknown` only where they could
  change the recomputation, so zero weight decay makes the
  variant immaterial and an empty decay set makes the decay value
  immaterial; too few parameters or steps per parameter and a
  step with no learning rate recorded or declared also read
  `unknown`. A proven fault reads `unsound` at any sample size.
- Helpers: `bias_correction`, `max_normalized_update` for the
  largest normalised update the declared betas can produce from
  zero moments, `decay_shrinkage` for the factor decoupled decay
  alone leaves, `expected_adam_step`, and
  `steps_needed_for_floor`, plus the variant and epsilon
  placement tables.
- `examples/adam_audit.py` works a constructed manifest of 6
  parameters over 40 steps at AdamW betas 0.9 and 0.95, weight
  decay 0.1 on the four weight matrices only. Clean records read
  `sound` at mean absolute update 0.00295246 and largest
  normalised update 1.03584; decay coupled into the gradient
  under the AdamW claim reads `unsound` at 160 mismatched steps
  with largest error 0.228245, bias correction dropped at 240
  mismatched steps, decay on the norm gain and bias at 80, beta2
  run at 0.999 under a 0.95 claim at 234 mismatched steps and 240
  mismatched moment steps, epsilon inside the root where the
  second moment is comparable to epsilon at 240, and a resume
  with moments restored but the step count reset at 240, while
  the same resume with the step count declared reads `sound`.
  Three parameters and an undeclared recipe each read `unknown`.
- Seeded-fault benchmark grows to 250 faults: Adam coupled decay
  under an AdamW claim, missing bias correction, epsilon inside
  the root, decay on no-decay parameters, wrong beta2, resume
  step reset, and skipped step faults, thin manifest and
  undeclared recipe guards, plus a clean false positive guard.
  250 of 250 caught. A seeded sweep in the tests runs 12 Adam
  fault families across 10 seeds each, 120 of 120 detected, with
  10 clean record sets and 0 false positives.
- Records are constructed; nothing ran a trainer, and gradients,
  recorded values, and recorded moments are taken as given. The
  audit checks recorded probe values, not the training run:
  gradients recorded from the wrong parameter, a schedule
  misreported in every record, and faults touching unrecorded
  probe elements pass as long as the recorded arithmetic is
  consistent. Only the two named variants and epsilon placements
  are recomputed, epsilon placement is only observable once the
  second moment is comparable to epsilon, and tolerance must sit
  below the size of one update to see a wrong update at all.

## 0.39.0 (2027-01-01)

EMA shadow audit. An exponential moving average claim usually rests
on a config line, decay and a swap for evaluation, but the
arithmetic behind that line fails quietly. A decay applied per
micro step under gradient accumulation averages over a far shorter
horizon than the config says, a shadow updated before the optimiser
step lags its own log, a constant decay where the recipe declared
warmup changes the horizon early in training, a zero init shadow
evaluated without debiasing is shrunk toward zero while the same
debias on a copy init shadow inflates it, an eval swap that
restores the shadow into training corrupts the run, and a tensor
left out of the shadow set is evaluated at online values under an
EMA headline.

- `EmaTensor` carries a manifest name, element count, and
  optionally initial probe values; `EmaUpdate` carries the
  optimiser step, tensor, online probe values, recorded shadow,
  and optionally recorded decay and debiased shadow; `EmaSwap`
  carries what evaluation ran on and what training resumed from.
  `audit_ema` recomputes the shadow update by update per tensor
  under the declared schedule, `constant` or `warmup` at
  `min(decay, (1 + n) / (10 + n))`, from a `copy` or `zero` init.
  Recorded decays and shadows that disagree, a step gap wider or
  narrower than the declared `update_every` cadence, a repeated
  step, a manifest tensor with no updates, a claimed update count
  or horizon that does not recompute, initialisation weight or
  final shadow to online gap past a claimed bound, a recorded
  shadow outside the range spanned by the initialisation and
  online values, debiased values that do not match the init kind
  factor, and a swap that evaluated on the wrong source or
  restored anything but the online values are faults. Too few
  tensors, too few updates per tensor, an undeclared decay,
  schedule, or init kind, and missing initial values for a copy
  init read `unknown`; a proven fault reads `unsound` at any
  sample size.
- Helpers: `effective_decay`, `effective_horizon`, `ema_weights`
  for the weight each update and the initialisation carry in the
  final shadow, `debias_factor`, `expected_shadow`, and
  `updates_needed_for_floor`, plus the schedule, init kind, and
  swap source tables.
- `examples/ema_audit.py` works a constructed manifest of 6 tensors
  over 40 steps at decay 0.99 warmup from a copy init. Clean
  records read `sound` at horizon 100 updates, initialisation
  weight 3.99132e-09, and mean final gap 0.00817166; a shadow run
  at a constant 0.9 decay reads `unsound` at 240 mismatched updates
  with largest error 0.0178893, one skipped update at 20
  mismatched updates, micro step updates under an every-two
  cadence, zero init debias on the copy init shadow, a horizon
  claimed at 1000 updates, evaluation on online values under an
  EMA claim, and a restore that left the shadow in place. Three
  tensors and an undeclared recipe each read `unknown`.
- Seeded-fault benchmark grows to 240 faults: EMA wrong decay,
  skipped update, micro step cadence, missing tensor, debias on
  copy init, horizon claim, and swap restore faults, thin manifest
  and undeclared recipe guards, plus a clean false positive guard.
  240 of 240 caught. A seeded sweep in the tests runs 12 EMA fault
  families across 10 seeds each, 120 of 120 detected, with 10 clean
  record sets and 0 false positives.
- Records are constructed; nothing ran a trainer, and online
  values, recorded shadows, and swap records are taken as given.
  The audit checks recorded probe values, not the training run:
  online values recorded from the wrong tensor, a shadow updated
  on tensors outside the manifest, and faults touching unrecorded
  probe elements pass as long as the recorded arithmetic is
  consistent. The warmup schedule is the one named formula, so a
  different ramp must be declared as run rather than borrowed.

## 0.38.0 (2027-01-01)

Checkpoint shard audit. A ZeRO or FSDP style sharded checkpoint is
usually declared complete because every rank wrote a file and the
loader did not raise, but completeness is slice arithmetic: the
flattened element ranges saved across ranks must partition each
tensor exactly once. A boundary computed from a padded flattened
size saves padding as real data, an off by one drops one element
and duplicates its neighbour, a stale shard leaves one range
covered twice and another missing, and optimiser moments sharded
on a different partition than their parameters resume attached to
the wrong elements. None of that shows in a file count, and
training resumes either way.

- `CheckpointTensor` carries a manifest name, flattened element
  count, dtype, and optionally expected probe values;
  `CheckpointShard` carries the rank, tensor, half open element
  range, state kind (`parameter`, `exp_avg`, `exp_avg_sq`, or
  `other`), dtype, optional trailing padding count, recorded byte
  size, and optional slice values. `audit_checkpoint_shards`
  recomputes coverage per tensor and state kind with gap and
  overlapped elements counted separately, padding never counting
  as coverage, stored bytes from stored elements at the dtype
  width, padding fraction, and rank balance ratio. A slice past
  the tensor end, a tensor outside the manifest, a repeated shard
  id, a rank outside the declared world, a dtype differing from
  the manifest, recorded or claimed bytes disagreeing with the
  recomputed sums, and padding or balance past a claimed bound
  are faults. Required optimiser state kinds must cover the same
  full range as the parameters, and where probe values are
  supplied the parameter slices concatenated in range order must
  reconstruct the manifest values, with mismatch count and
  largest error reported. Completeness claimed with no state
  requirement declared, too few manifest tensors, no world size
  declared, and reconstruction required without values read
  `unknown`; a proven fault reads `unsound` at any sample size.
- Helpers: `coverage_gaps`, `slices_overlap_elements`,
  `expected_shard_bytes`, `reconstruct_values`, `reshard_plan`
  for the balanced slices a resume at a different world size
  needs, and `tensors_needed_for_floor`, plus the state kind and
  dtype width tables.
- `examples/checkpoint_shard_audit.py` works a constructed
  manifest of 12 tensors over 4 ranks with Adam state beside the
  parameters, 144 shards in all. Clean records read `sound` at
  8203 of 8203 elements covered, balance ratio 1.0015, and 98436
  stored bytes; a stale shard repeating its neighbour range reads
  `unsound` at 250 gap and 250 overlapped elements, padding saved
  as three real elements past a tensor end, the Adam second
  moment missing for two tensors under a completeness claim,
  total bytes claimed for parameters only at 32812 against the
  recomputed 98436, and one slice holding shifted values at 128
  reconstruction mismatches. Three tensors, no world size
  declared, and completeness claimed with optimiser state
  undeclared each read `unknown`.
- Seeded-fault benchmark grows to 230 faults: checkpoint shard
  gap, stale overlap, padding as data, missing moment, bytes
  underclaimed, and shifted values faults, thin manifest and
  undeclared world size guards, plus a clean false positive
  guard. 230 of 230 caught. A seeded sweep in the tests runs 12
  checkpoint shard fault families across 10 seeds each, 120 of
  120 detected, with 10 clean shard sets and 0 false positives.
- Records are constructed; nothing read a checkpoint file or ran
  a trainer, and ranges, dtypes, byte counts, and probe values
  are taken as given. The audit checks recorded ranges, not the
  bytes on disk: a correctly ranged shard holding stale or
  corrupt values passes unless probe values were supplied for
  that tensor, checksums are not recomputed, and a tensor missing
  from both the manifest and the shards cannot be ruled out.

## 0.37.0 (2027-01-01)

Best of n selection audit. Sampling n candidates and keeping the
verifier argmax is the cheapest accuracy on offer, and the recorded
sets behind it carry arithmetic that fails quietly. The kept
candidate may not be the argmax of the logged scores, or ties may
have been broken by a rule nobody declared. Selected accuracy
cannot exceed pass@k coverage over the same sets, because a kept
candidate that passes is one of the candidates coverage counts, so
a claim above coverage is impossible rather than optimistic.
Oracle regret recorded with the sign flipped turns verifier misses
into verifier wins, and a budget priced at one candidate next to
best of n accuracy prices a procedure nobody ran.

- `BestOfNPrompt` carries a prompt id, its candidates, and the id
  selection kept; `BestOfNCandidate` carries the verifier score,
  optionally the held out true outcome in [0, 1], exact and near
  duplicate content keys, and generation and verifier costs. The
  prompt may carry recorded regret, selected and oracle outcomes,
  selected score, and total cost. `audit_best_of_n` recomputes
  selection as the argmax under the declared `tie_rule` (`first`,
  `last`, `lowest_id`, or `highest_id`), and recomputes oracle
  regret, selected accuracy at `pass_threshold`, pass@k coverage
  and the coverage gap, the single sample baseline with selection
  and oracle gains, mean per prompt Spearman rank correlation
  between verifier score and true outcome, the winner's curse
  estimate as mean selected score percentile among all recorded
  candidate scores minus mean selected outcome, duplicate and near
  duplicate waste with effective candidates per prompt, and total
  cost from recorded candidate costs or declared unit costs. A
  selected id naming no candidate, a candidate id repeated inside
  one prompt, one candidate id carrying different scores or
  outcomes across prompts, a set size other than `declared_n`,
  recorded values disagreeing with the recomputed ones, and
  outcomes or regret outside their possible range are faults.
  Claimed selected accuracy above claimed or recorded coverage, a
  negative claimed mean regret, a claimed rank correlation outside
  [-1, 1], and claimed statistics disagreeing with the recomputed
  values read `unsound`. No tie rule declared, too few prompts,
  single candidate sets, missing true outcomes, recorded values
  missing while required, and cost or duplicate bounds claimed
  without the inputs to recompute them read `unknown`; a proven
  fault reads `unsound` at any sample size.
- Helpers: `argmax_candidate`, `oracle_regret`,
  `pass_at_k_coverage`, `rank_correlation`,
  `selection_percentile`, and
  `prompts_needed_for_fault_tolerance`, plus the tie rule name
  tuple.
- `examples/best_of_n_audit.py` works 40 constructed prompts of 8
  candidates with verifier scores tracking latent quality plus
  noise. Clean sets read `sound` at selected accuracy 0.8500
  against coverage 1.0000, mean regret 0.1500, rank correlation
  0.5984, mean selected percentile 0.9110 and selection inflation
  0.0610, total cost 3.8400; keeping the second best candidate
  reads `unsound` at 40 selection mismatches, recorded regret with
  the sign flipped at 40 recorded mismatches with largest error
  2.5000, selected accuracy claimed above coverage, a negative
  mean regret claim, and a rank correlation claimed at 1.4 refused
  as impossible, a budget claimed at single candidate cost 0.4800
  against the recomputed 3.8400, half the candidates exact
  duplicates at duplicate fraction 0.5000 against a claimed 0.1
  bound, a verifier ranking against quality at correlation
  -0.8165 and mean regret 1.0000, and a declared n of 16 against
  sets of 8. Eight prompts, no tie rule declared, and true
  outcomes not graded each read `unknown`.
- Seeded-fault benchmark grows to 221 faults: best of n wrong
  selection, regret sign, accuracy above coverage, correlation
  outside the unit interval, single candidate budget, duplicate
  waste, thin prompts, and undeclared tie rule faults, plus a
  clean false positive guard. 221 of 221 caught. A seeded sweep
  in the tests runs 12 best of n fault families across 10 seeds
  each, 120 of 120 detected, with 10 clean candidate sets and 0
  false positives.
- Records are constructed; nothing ran a model or a verifier, and
  verifier scores and true outcomes are taken as given. The audit
  checks recorded sets, not the sampler: candidates generated but
  not recorded, a verifier that scored different text than the
  candidate kept, and outcomes graded by the same flawed checker
  behind the verifier scores pass as long as the arithmetic is
  consistent. Coverage is over the recorded n only, regret is
  bounded by the best candidate sampled, and the inflation number
  is a descriptive gap on these prompts, not a causal estimate
  separating a noisy verifier from a hard prompt mix. Duplicate
  keys are only as honest as the caller dedup pass behind them.

## 0.36.0 (2027-01-01)

Reward model audit. A reward model scalar is what best of n
selection argmaxes and what PPO and GRPO climb, and the recorded
pairs behind it carry arithmetic that fails quietly. The
Bradley-Terry loss is the negative log sigmoid of the winner
margin over a declared temperature, and recording the loss at a
different temperature, or the probability that the winner wins
under a claim about the first shown completion, still trains.
Pairs recorded only as chosen against rejected have outcome one
by construction, so no calibration statement about them can
fail; keeping shown order in the record is what makes pairwise
calibration checkable at all. A completion reused across pairs
must carry the same score every time, or the records join
scoring passes that were not one model, and a score difference
that tracks the length difference is a preference for longer
text that pairwise accuracy reports as quality.

- `RewardPair` carries a pair id, a prompt id, the ids and
  scores of the first and second shown completions, which side
  the label prefers, and optionally the two lengths and the
  recorded margin, win probability, loss, and correctness flag.
  `audit_reward_model` recomputes the margin as first minus
  second score, the win probability as the sigmoid of the
  margin over the declared `temperature`, and the recorded loss
  under the declared `loss_type` (`bradley_terry`, or `hinge` at
  `hinge_margin`). One completion id carrying more than one
  score, length, or prompt across pairs, the same two
  completions recorded with opposite winners, a pair naming the
  same completion on both sides, a recorded probability outside
  [0, 1], and a negative recorded loss are faults. Accuracy,
  mean loss, Brier score, calibration error over ten equal
  width probability bins, first shown win rate, tie and
  saturated fractions, mean score, and the Pearson correlation
  between score difference and length difference are reported
  and gated only when claimed. Missing temperature, recorded
  artifacts missing while required, labels naming only one
  shown side, a length bound claimed without lengths, and too
  few pairs read `unknown`; a proven fault reads `unsound` at
  any sample size.
- Helpers: `shown_margin`, `winner_margin`, `win_probability`,
  `reward_pair_loss`, `calibration_error`, and
  `reward_pairs_needed_for_fault_tolerance`, plus the loss type
  name tuple.
- `examples/reward_model_audit.py` works 40 constructed pairs
  with labels drawn against the stated win probability, so the
  clean records are calibrated by construction. Clean records
  read `sound` at accuracy 0.8000 and calibration error 0.0567;
  losses at temperature 0.5 under a 1.0 claim read `unsound`
  at 40 loss mismatches with largest error 1.2386, swapped
  score columns at 40 margin mismatches with largest error
  9.8000, winner probability under a first shown claim at 19
  probability mismatches, a rescored completion and a label
  conflict at one fault each, scores tracking length at
  correlation 1.0000 against a claimed 0.3 bound, and scores
  scaled sixfold at calibration error 0.1785 against a claimed
  0.1 bound. One sided labels, eight pairs, and no declared
  temperature each read `unknown`.
- Seeded-fault benchmark grows to 212 faults: reward wrong
  temperature, swapped columns, winner probability, rescored
  completion, label conflict, length tracking, thin pairs, and
  undeclared temperature faults, plus a clean false positive
  guard. 212 of 212 caught. A seeded sweep in the tests runs
  12 reward fault families across 10 seeds each, 120 of 120
  detected, with 10 clean pair sets and 0 false positives.
- Records are constructed; nothing ran a model or a trainer.
  The audit checks recorded pairs, not the model and not the
  labels: labels wrong the same way the scores are wrong,
  completions scored under a prompt other than the one
  recorded, and a length correlation that reflects genuinely
  better longer answers pass as long as the arithmetic is
  consistent and no bound is claimed. Calibration is pairwise
  only, so it says whether a stated win probability wins at
  its stated rate, not whether the raw score means anything
  across prompts, and one pair set says nothing about an
  optimiser climbing scores outside the recorded range.

## 0.35.0 (2027-01-01)

GRPO objective audit. The GRPO audit already recomputed the
group relative advantages; this release audits the objective
arithmetic around them. The clipped surrogate can clip each
token ratio or one sequence ratio per completion, and recording
one level under a claim of the other still trains. The KL term
is an estimator with a sign convention, and k1 recorded under a
k3 claim understates how far the policy moved from the
reference. Loss aggregation decides how much a long completion
counts, and a token mean over varying lengths is not length
unbiased however the run notes describe it. Reward clipping,
the entropy bonus sign, and completions sampled from a stale
policy version each change the signal without raising.

- `GRPOCompletion` gains optional objective records: the prompt
  id recorded for the completion, per token policy, behaviour,
  and reference log probabilities, per token losses, the
  recorded surrogate loss, the raw reward before shaping,
  entropy and its recorded loss term, and policy and behaviour
  versions. `audit_grpo` recomputes the clipped surrogate at
  the declared `ratio_level` (`token`, or `sequence` as the
  exponential of the mean log ratio), the declared
  `kl_estimator` (`k1`, `k2`, or `k3`, with `k2` and `k3`
  required non-negative), and the declared `loss_aggregation`
  (`token_mean`, `sequence_mean`, `group_mean`, or
  `constant_denominator` in the Dr. GRPO style) from per token
  losses, recorded or derived from the token level surrogate.
  A token mean over varying lengths with
  `claim_length_unbiased` is flagged. Declared reward bounds,
  reward clipping from the raw reward, the entropy coefficient
  sign and term, `max_policy_staleness`, and
  `importance_ratio_cap` are checked the same way. A group of
  one and a completion recorded under another prompt id are
  faults. Missing objective records, per token losses, raw
  rewards, versions, or ratios read `unknown` where the claim
  needs them; a proven fault reads `unsound` at any sample
  size.
- Helpers: `grpo_kl_estimate`, `grpo_surrogate_loss`, and
  `aggregate_grpo_loss`, plus the estimator, ratio level, and
  aggregation name tuples.
- `examples/grpo_audit.py` adds constructed objective records
  on the same 32 prompts. Clean records read `sound`; a
  surrogate loss 0.5 past the clipped value, a sequence mean
  aggregate of 0.0321 under a token mean claim recomputing to
  0.0376, a token mean claimed length unbiased, and a negative
  entropy coefficient each read `unsound`.
- Seeded-fault benchmark grows to 203 faults: GRPO surrogate,
  KL estimator, aggregation, length bias claim, entropy sign,
  staleness, ratio cap, prompt mismatch, and singleton group
  faults, plus a clean objective false positive guard. 203 of
  203 caught. A seeded sweep in the tests runs 12 objective
  fault families across 10 seeds each, 120 of 120 detected,
  with 10 clean record sets and 0 false positives.
- Records are constructed; nothing ran a model, a sampler, or
  a trainer. The audit checks recorded groups, not the
  trainer: rewards wrong the same way for every completion in
  a group, advantages applied to the wrong tokens, and log
  probabilities recorded against the wrong completion pass as
  long as the arithmetic is consistent. The sequence ratio
  convention is the mean log ratio form, not the summed form
  some trainers use, and aggregation is checked only where per
  token losses or token log probabilities were recorded.

## 0.34.0 (2027-01-01)

PPO audit. PPO updates a policy from a recorded batch of steps,
and the declared recipe has five moving parts: the clipped
surrogate over the importance ratio, the GAE recursion that
produces the advantage, batch advantage normalisation, value
clipping around the old value, and the approximate KL estimator
that gates early stopping. Dropping the clipping, swapping the
old and new log probability columns, bootstrapping GAE through
a terminal step, swapping gamma and lambda, or recording the
first order KL estimator under a third order claim still trains,
on a signal nobody declared.

- `PPOStep` carries a step id, a trajectory id, the step index
  inside its trajectory, the old and new log probabilities of
  the taken action, the advantage the update used, the reward,
  the old and new value estimates, whether the episode ended,
  plus optional bootstrap value, entropy, and recorded ratio,
  policy loss, GAE value, value loss, and approximate KL.
  `audit_ppo` recomputes the declared recipe (clipped surrogate
  at `clip_epsilon`, GAE at `gamma` and `gae_lambda` cut at
  terminal steps, batch normalisation with the sample standard
  deviation when `normalize_advantages` is declared, value loss
  against the GAE return with the pessimistic clip when
  `value_clip_epsilon` is declared, and the declared `k1` or
  `k3` approximate KL estimator) and reports ratio, policy loss,
  GAE, advantage, value loss, and approximate KL mismatches with
  the largest errors, bootstrap values disagreeing with the next
  step, trajectory index gaps, invalid values, steps outside
  the clip range, steps where clipping binds, clip fraction,
  and mean approximate KL, entropy, and losses, with the worst
  steps named. Mean approximate KL, clip fraction, and mean
  entropy are gated only when claimed. Thin evidence (too few
  steps, no clip epsilon declared, bootstrap values missing,
  recorded ratios and policy losses missing while required, a
  clip range no step leaves) reads `unknown`; a proven fault
  reads `unsound` at any sample size.
- `examples/ppo_audit.py` works seeded constructed steps, five
  trajectories of eight. The clean recipe and clean batch
  normalised advantages read `sound`; raw advantages under a
  normalised claim read `unsound` at 40 mismatches, largest
  error 1.0854; clipping dropped from the surrogate reads
  `unsound` at 10 mismatches, largest error 0.5039; swapped old
  and new columns read `unsound` at 40 ratio and policy loss
  mismatches; GAE bootstrapped through the terminal step reads
  `unsound` at 40 GAE mismatches, largest error 1.9800; gamma
  and lambda swapped read `unsound` at 35 mismatches, largest
  error 0.1333; value clipping dropped reads `unsound` at 14
  mismatches, largest error 1.1702; k1 approximate KL under a
  k3 claim reads `unsound` at 40 mismatches, largest error
  0.4047; a clip range no step leaves, eight steps, and no
  declared clip epsilon read `unknown`.
- Helpers: `ppo_ratio`, `clipped_surrogate_loss`, `approx_kl`,
  `value_loss`, `gae_advantages`,
  `steps_needed_for_fault_tolerance`, and `ppo_markdown`.
- Seeded-fault benchmark grows to 193 faults: an unclipped PPO
  surrogate under a clip claim, swapped old and new columns,
  GAE bootstrapped through the terminal step, gamma and lambda
  swapped, dropped value clipping, k1 KL under a k3 claim, thin
  and undeclared recipe claims, and a clean false positive
  guard. 193 of 193 caught.
- Steps are constructed; nothing ran a model, an environment,
  or a trainer. The audit checks recorded steps, not the
  trainer, not the reward, and not the environment, so old log
  probabilities that did not come from the behaviour policy,
  rewards shaped before recording, a time limit truncation that
  should have kept its bootstrap, and a trainer normalisation
  batch larger than the batch supplied here pass as long as the
  arithmetic is consistent.

## 0.33.0 (2027-01-01)

Knowledge distillation audit. Distillation trains a student model
on a teacher distribution instead of, or alongside, hard labels,
and the declared recipe has four moving parts: the temperature
that softens both distributions, the square of the temperature
that scales the soft loss, the direction of the divergence, and
the blend weight against the hard label term. A dropped
temperature square, reverse KL recorded under a forward claim, a
hard label term missing from the blend, or a top-k support that
carries little of the teacher mass still trains, on a signal
nobody declared.

- `DistillationPosition` carries a position id, a sequence id,
  and the teacher and student log probabilities over the same
  candidate tokens in the same order, plus optional candidate
  token ids, recorded loss, recorded KL, and hard label cross
  entropy. `audit_distillation` recomputes losses under the
  declared recipe (temper both distributions over the recorded
  support at the declared temperature, take the divergence in the
  declared `forward` or `reverse` direction, scale by the square
  of the temperature, weight by `alpha`, add the hard label term
  weighted by one minus `alpha`) and reports informative and
  single candidate positions, loss and KL mismatches with the
  largest errors, invalid values, duplicate candidate positions,
  mean KL and loss, top-one agreement, mean teacher and student
  support mass, and tempered entropies, with the worst positions
  named. Top-one agreement, teacher support mass, and mean KL
  are gated only when claimed. Thin evidence (too few
  informative positions, no temperature declared, hard label
  terms missing under a blended recipe, recorded losses and KL
  values missing while required) reads `unknown`; a proven fault
  reads `unsound` at any sample size.
- `examples/distillation_audit.py` works seeded constructed
  positions. Clean forward, reverse, and blended recipes read
  `sound`; losses recorded without the temperature square read
  `unsound` at 40 mismatches, largest error 0.4185; untempered
  losses under a temperature two claim read `unsound` at 40
  mismatches, largest error 0.1790; reverse KL under a forward
  claim reads `unsound` at 40 mismatches, largest error 0.0557;
  a dropped hard label term reads `unsound` at 40 mismatches,
  largest error 0.0777; one swapped teacher and student row and
  a top-k support carrying half the teacher mass against a
  claimed 0.9 bound each read `unsound`; eight positions and no
  declared temperature read `unknown`.
- Helpers: `tempered_logprob_distribution`, `distillation_kl`,
  `distillation_loss`, `positions_needed_for_fault_tolerance`,
  and `distillation_markdown`.
- Seeded-fault benchmark grows to 184 faults: losses without the
  temperature square, untempered losses under a tempered claim,
  reverse KL under a forward claim, a dropped hard label term,
  swapped teacher and student columns, thin and undeclared recipe
  claims, and a clean false positive guard. 184 of 184 caught.
- Positions are constructed; nothing ran a model or a trainer.
  The audit checks recorded positions, not the trainer and not
  the teacher, so teacher mass outside the recorded support,
  student mass outside the recorded candidates, and a teacher
  that is simply wrong pass here as long as the arithmetic is
  consistent and any claimed support mass bound is met.

## 0.32.0 (2026-12-31)

DPO preference pair audit. Direct Preference Optimization turns a
chosen and rejected pair into one margin, beta times the gap
between policy movement toward the chosen completion relative to a
frozen reference and movement toward the rejected one; SimPO drops
the reference and compares length normalised average log
probabilities against a target margin. A wrong beta, swapped chosen
and rejected columns, sum log probabilities under a length
normalised claim, or the same pair recorded with labels both ways
still trains, on a signal nobody declared.

- `PreferencePair` carries a pair id, a prompt id, and the chosen
  and rejected policy log probabilities, plus optional reference
  log probabilities, completion lengths, recorded margin, loss, and
  implicit rewards, and content hashes. `audit_dpo` recomputes
  margins under the declared recipe (`sigmoid` reference based, or
  `simpo` reference free with `gamma`, with `label_smoothing` for
  the conservative loss) and reports informative and identical
  pairs, duplicate pairs, label conflicts, margin, loss, and reward
  mismatches with the largest errors, invalid log probabilities,
  identical pair log probability conflicts, margin accuracy, mean
  margin and loss, the chosen implicit reward negative fraction,
  and the length gap margin correlation, with the worst pairs
  named. Accuracy, length correlation, identical fraction, and the
  chosen reward sign are gated only when claimed. Thin evidence
  (too few informative pairs, no beta declared, reference log
  probabilities or lengths missing, recorded margins missing while
  required) reads `unknown`; a proven fault reads `unsound` at any
  sample size.
- `examples/dpo_audit.py` works seeded constructed pairs for 40
  prompts. Clean sigmoid and simpo recipes read `sound`; margins
  recorded at beta 0.3 under a beta 0.1 claim read `unsound` at 40
  mismatches, largest error 4.2544; one swapped pair, one identical
  pair with differing log probabilities, and one pair recorded with
  labels both ways each read `unsound`; sum log probabilities under
  a simpo claim read `unsound` at 40 mismatches, largest error
  79.1758; eight pairs and no declared beta read `unknown`.
- Helpers: `pair_margin`, `preference_loss`, `implicit_rewards`,
  `preference_pairs_needed_for_fault_tolerance`, and `dpo_markdown`.
- Seeded-fault benchmark grows to 176 faults: margins at the wrong
  beta, swapped columns, an identical pair with differing log
  probabilities, labels recorded both ways, sum log probabilities
  under a simpo claim, thin and undeclared recipe claims, and a
  clean false positive guard. 176 of 176 caught.
- Pairs are constructed; nothing ran a model or a trainer. The
  audit checks recorded pairs, not the trainer and not the labels,
  so a wrong preference label, a chosen completion that is easier
  to tell apart for unintended reasons, and log probabilities
  computed over prompt tokens as well as completion tokens pass
  here.

## 0.31.0 (2026-12-31)

GRPO group-relative advantage audit. Group Relative Policy
Optimization turns the rewards inside one sampled group into
advantages by centring on the group mean, usually also dividing by
the group standard deviation, so the group is the baseline and the
arithmetic inside it is the training signal. A degenerate group
with stale advantages, a dropped completion shifting the mean, a
duplicated completion voting twice in its own baseline, or a clip
flag that disagrees with the recorded ratio still trains, on a
signal nobody declared.

- `GRPOCompletion` carries a completion id and reward, plus
  optional recorded advantage, length in tokens, importance ratio,
  clip flag, KL estimate and penalty, and content hash.
  `GRPOGroup` carries a prompt id, its completions, and an optional
  declared group size. `audit_grpo` recomputes advantages under the
  declared normalisation (`std` with `epsilon` in the denominator,
  or `mean_only`, with `ddof` stating population or sample spread)
  and reports informative and degenerate groups, the degenerate
  fraction, advantage mismatches with the largest error, nonzero
  advantages inside degenerate groups, group size mismatches,
  duplicate completions and duplicate reward conflicts, invalid
  ratios, clip flag mismatches at a declared clip range, KL penalty
  mismatches at a declared coefficient, reward outliers, and the
  within group length advantage correlation, with the worst groups
  named. Degenerate fraction and length correlation are gated only
  when claimed. Thin evidence (too few informative groups, no
  normalisation declared, advantages missing while required) reads
  `unknown`; a proven fault reads `unsound` at any sample size.
- `examples/grpo_audit.py` works seeded constructed groups of 32
  prompts with 8 completions each. Clean std and mean only recipes
  read `sound`; mean only advantages under a std claim read
  `unsound` at 256 mismatches, largest error 1.7700; one stale
  advantage inside a degenerate group, two dropped completions, and
  a ratio of 1.6 flagged unclipped each read `unsound`; half the
  groups degenerate against a claimed 0.25 bound reads `unsound`
  at 0.5000; four prompts and no declared normalisation read
  `unknown`.
- Helpers: `group_advantages`,
  `groups_needed_for_fault_tolerance`, and `grpo_markdown`.
- Seeded-fault benchmark grows to 168 faults: mean only advantages
  under a std claim, a stale degenerate advantage, a short group,
  an unclipped ratio past the range, thin and undeclared recipe
  claims, and a clean false positive guard. 168 of 168 caught.
- Groups are constructed; nothing ran a model or a trainer. The
  audit checks recorded groups, not the trainer, so rewards wrong
  the same way for every completion in a group, advantages applied
  to the wrong tokens, and token level loss aggregation across
  lengths pass here.

## 0.30.0 (2026-12-31)

Paged KV block table audit. Paged attention names each request
key-value cache through a block table, sharing a prompt prefix
means several tables name the same physical blocks, copy-on-write
and reference counts decide when a block is safe to reuse, and the
free list plus the tables must account for the whole pool. A block
freed under a live table, a shared block left writable, or a
reference count that drifts still serves traffic, over a stranger
cache or a shrinking pool.

- `BlockTable` carries a request id, token count, physical block
  ids in logical order, and optional per block content hashes and
  writable flags. `audit_paged_kv` takes the declared block size
  and pool size plus recorded free list and reference counts, and
  reports distinct and shared blocks, shared references, largest
  reference count, pool utilisation, internal fragmentation,
  duplicate blocks inside a table, table length mismatches,
  writable shared and writable sealed blocks, content hash
  conflicts, unshared duplicate hashes, reference count mismatches
  with the largest error, free list duplicates and overlap, and
  unaccounted pool blocks, with the worst requests named. Prefix
  sharing and fragmentation bounds are gated only when claimed.
  Thin evidence (too few requests, sharing claimed with too few
  shared blocks) and missing artifacts (geometry, reference
  counts, free list, full block hashes under a sharing claim) read
  `unknown`; a proven fault reads `unsound` at any sample size.
  Callers who cannot record reference counts or a free list can
  scope those out explicitly, and the clean reason says so.
- `examples/paged_kv_audit.py` works seeded constructed snapshots
  of 32 requests sharing a twelve block prefix at block size 16.
  Clean reads `sound` at 242 distinct blocks, pool utilisation
  0.7908, internal fragmentation 0.0290; no sharing with none
  claimed also reads `sound`. A writable shared prefix (384
  references), a reference count drifted from 32 to 1, a live
  block on the free list, ten leaked pool blocks, a duplicated
  block, an overlong table, a hash conflict, and a copied prefix
  block each read `unsound`; four requests, sharing claimed with
  none observed, and missing artifacts read `unknown`.
- Helpers: `blocks_needed`,
  `shared_blocks_needed_for_fault_tolerance`, and
  `paged_kv_markdown`.
- Seeded-fault benchmark grows to 161 faults: writable shared
  prefix blocks, a drifted shared reference count, a live block
  on the free list, leaked pool blocks, a copied prefix under a
  sharing claim, sharing claimed with none observed, missing
  reference counts and free list, and a clean false positive
  guard. 161 of 161 caught.
- Snapshots are constructed; nothing ran a model or a server. The
  audit checks recorded tables, not the allocator, so races
  between snapshots and kernels writing outside their table pass;
  the reference count model assumes the tables are every holder.

## 0.29.0 (2026-12-31)

Sequence packing isolation audit. Packing concatenates documents
into one training sequence, and it matches training on them
separately only when attention, position ids, and labels all respect
the boundaries inside the pack. A packer that never restarts
positions, emits cu_seqlens for the whole pack, or copies labels
from input ids still produces a falling loss and a full batch, while
documents bleed into each other.

- `PackedSequence` carries per token document ids (minus one for
  padding), position ids, and labels, plus optional token ids and
  cu_seqlens. `audit_packing` takes the declared attention mode
  (`cu_seqlens`, `position_ids`, or `both`) and optional end and
  beginning of sequence claims, and reports position errors with the
  largest offset error, boundary label leaks, label and token
  mismatches, interleaved document segments, merged and extra
  cu_seqlens boundaries, missing separators, padding faults, and the
  padding and supervised fractions, with the worst packs named. No
  declared attention mode, a missing recorded artifact, separator
  claims without token ids, no supervised tokens, and thin evidence
  (too few packs or too few document boundaries, so one document per
  pack proves nothing) read `unknown`. A proven leak reads `leaky`
  at any sample size. Padding fill is gated only when claimed.
- `examples/packing_audit.py` works seeded constructed packs of 16
  sequences and four documents each. Clean packs and clean packs
  with a prompt mask and padded suffix (padding fraction 0.0284)
  read `isolated` across 48 boundaries with zero faults; positions
  that never restart read `leaky` at 3,069 of 4,111 document tokens
  wrong, largest offset error 230; boundary labels, merged
  cu_seqlens, interleaving, missing end of sequence tokens, and
  shifted labels each read `leaky`; one document per pack, an
  undeclared attention mode, and three packs read `unknown`.
- Helpers: `document_segments`, `expected_position_ids`,
  `expected_cu_seqlens`, `boundaries_needed_for_leak_tolerance`, and
  `packing_markdown`.
- Seeded-fault benchmark grows to 153 faults: positions that never
  restart, supervised boundary tokens, cu_seqlens spanning a pack,
  missing end of sequence tokens, one document per pack and an
  undeclared attention mode presented as proof, three packs
  presented as proof, and a clean false positive guard. 153 of 153
  caught.
- Packs are constructed; nothing tokenised text or trained a model.
  The audit checks recorded artifacts, not the kernel, so correct
  cu_seqlens that attention ignores still leak; it cannot see
  truncation to fit the pack or upstream document id mistakes.

## 0.28.0 (2026-12-30)

Training and inference logprob mismatch audit. In RL post-training
the rollout engine logs per token log probabilities for sampled
tokens and the trainer recomputes them under its own policy copy;
the policy gradient ratio is built from the gap. A stale weight
sync, a sampler temperature or top-p the trainer does not assume,
or a differently batched inference stack makes that ratio quietly
wrong while the loss still falls.

- `RolloutSequence` carries paired rollout and trainer logprobs
  for the same tokens in the same order, the policy version and
  step that produced the rollout, and the temperature and top-p
  actually sampled with. `audit_logprob_mismatch` takes the
  trainer version, step, and assumed sampling config, and reports
  mean, mean absolute, p95 absolute, and maximum absolute delta
  (trainer minus rollout), sampled token KL estimates k1 and k3
  with the k3 maximum, the clipping fraction outside the ratio
  band split above and below it, and sequence level drift with
  the worst sequences named and the drifted sequence fraction.
  Version mismatch, step lag past the bound, and temperature or
  top-p disagreement fail the claim however small the gap looks.
  Thin evidence and missing version, step, or sampling config on
  either side read `unknown`.
- `examples/logprob_mismatch_audit.py` works seeded constructed
  batches of 32 sequences and 64 tokens. Clean numeric noise reads
  `aligned` at mean absolute delta 0.0063, p95 0.0155, mean k3
  0.000031, clipping 0.0000; a planted 0.15 nat systematic shift
  reads `mismatched` at observed mean absolute delta 0.1398 and
  k3 0.010825; a heavy tail reads `mismatched` at clipping
  fraction 0.0742; half up and half down reads `mismatched`
  despite a cancelling signed mean; stale version, temperature
  mismatch, and top-p mismatch each read `mismatched` on
  provenance alone; three sequences and unrecorded provenance
  read `unknown`.
- Helpers: `kl_estimates`, `clipping_fraction`, `sequence_drift`,
  `tokens_needed_for_delta_tolerance`, and
  `logprob_mismatch_markdown`.
- Seeded-fault benchmark grows to 145 faults: shifted trainer
  logprobs, clipped token tail, stale policy rollouts, temperature
  and top-p mismatch, thin evidence and unrecorded provenance
  presented as proof, and a clean false positive guard. 145 of
  145 caught.
- Logprobs are constructed; nothing ran or trained a model. KL
  numbers are sampled token estimates, not full vocabulary
  divergences, the audit cannot say which engine is right when
  they disagree, and sampling config is compared as recorded
  rather than inferred from logprobs.

## 0.27.0 (2026-12-30)

Loss reduction audit. Fine-tuning rarely argues about the per
token loss; it argues, usually by accident, about the reduction.
Token mean, sequence mean, equal microbatch averaging during
gradient accumulation, and a padded denominator each optimise a
different objective, and the quiet failure is claiming one
objective while the denominator implements another, worst when
sequence length correlates with the slice that matters.

- `LossSequence` carries supervised token count, summed token
  loss, optional padded count, and slice; `LossBatch` is one
  microbatch. `audit_loss_reduction` computes exact rational per
  token and per sequence weights for five policies (`token_mean`,
  `sequence_mean`, `microbatch_mean`, `padded_token_mean`,
  `sequence_sum_mean`) against a declared `token` or `sequence`
  objective: sequence weight skew as total variation distance, most
  over least per token weight ratio, gradient scale, and per slice
  weight share against ideal. A reported loss is recomputed under
  every policy and matched by name; matching a different policy
  than claimed reads `biased`, matching none reads `unknown`.
  Thin evidence reads `unknown`: too few sequences, identical
  supervised lengths where the policies coincide, or a padded
  policy without padded counts.
- `examples/loss_reduction_audit.py` works seeded constructed
  batches of 32 sequences. Token mean reads `unbiased` at skew
  0.0000; sequence mean reads `biased` for a token objective at
  skew 0.4458, short slice share 0.5000 against ideal 0.0542, and
  `unbiased` for a declared sequence objective; equal microbatch
  averaging over uneven microbatches reads `biased` at skew
  0.6267; padded token mean reads `biased` on gradient scale
  0.3965 alone; a reported loss matching sequence mean under a
  token mean claim reads `biased`; equal lengths and three
  sequences read `unknown`.
- Helpers: `policy_weights`, `expected_reduced_loss`,
  `weight_skew`, and `loss_reduction_markdown`.
- Seeded-fault benchmark grows to 137 faults: sequence mean sold
  as a token objective, equal microbatch averaging, padded
  denominator scale shrink, reported loss matching another
  reduction, thin evidence and equal lengths presented as proof,
  and a clean token mean false positive guard. 137 of 137 caught.
- Lengths and losses are constructed; nothing trained a model.
  The audit judges weighting against the declared objective, not
  whether that objective suits the task, and it sees one
  accumulation window rather than a length grouped sampler.

## 0.26.0 (2026-12-30)

Mixture of experts routing audit. A sparse model claims cheap
capacity because a router spreads tokens over many experts, but
the collapse failure is quiet: a handful of experts take the
work, the rest go dead, hot experts drop tokens at capacity, and
the loss still falls. An aggregate utilisation number hides a
collapsed layer and a domain slice routed to one expert, and can
read perfectly uniform while every slice is degenerate.

- `RoutingWindow` carries per layer, per slice telemetry: tokens,
  top-k selections landed per expert, selections dropped at
  capacity, optional gate probability mass and per expert
  capacity. `audit_moe_routing` first requires the accounting to
  close (landed plus dropped equals tokens times top-k), then
  tests expert shares per layer and per slice against uniform or
  declared expected shares, flagging only deviations outside a
  declared ratio band that survive Holm correction across the
  whole family. Dead experts beyond an allowance, effective
  expert count below a roster fraction, load balancing loss above
  its bound when gate mass is reported, and dropped rate above
  its bound each fail the claim. Thin token counts and capacity
  without dropped telemetry read `unknown`, never balanced.
- `examples/moe_audit.py` works constructed telemetry over eight
  experts. Balanced routing reads `balanced` at effective experts
  8.00 of 8; a collapsed router reads `imbalanced` at 3.47 of 8
  with the hot expert at 5.20 times its expected share; a uniform
  aggregate built from single expert domain slices reads
  `imbalanced`; 400 tokens read `unknown`; uniform dispatch
  dropping 4.76 percent of selections reads `imbalanced`.
- Helpers: `effective_experts`, `load_balance_loss`,
  `tokens_needed_for_share_tolerance`, and
  `moe_routing_markdown`.
- Seeded-fault benchmark grows to 130 faults: collapsed router,
  slice collapse under a uniform aggregate, dead expert, capacity
  dropping, thin evidence presented as proof, accounting that
  does not close, and a clean balanced routing false positive
  guard. 130 of 130 caught.
- Counts are constructed; nothing ran a model or a router. The
  audit judges whether work spread as claimed, not whether the
  right expert got the token, and a domain specialising router
  needs declared expected shares before a domain slice is judged
  against uniform.

## 0.25.0 (2026-12-30)

Speculative sampling distribution equivalence audit. The greedy
speculative audit could demand identical text; under sampling
the claim is that the emitted token distribution equals the
target distribution at the declared temperature and top-p, and
every standard breakage (accepting every draft token, a biased
acceptance ratio, redrawing rejections from the draft or the
target instead of the residual, verifying against a target at
the wrong temperature or truncated by an undeclared top-p, a
missing or duplicated bonus token) leaves outputs readable and
pass rates steady while serving a different distribution.

- `SamplingScenario` carries known target and draft laws for
  one position and `SamplingObservation` the emitted counts,
  single-position acceptance telemetry, and bonus counts from a
  sampler. `audit_sampling_equivalence` requires, per scenario,
  empirical total variation distance to the target inside a
  declared tolerance with chi-square support before a gap
  convicts, acceptance matching the theoretical
  `sum(min(p, q))`, no emitted token on zero target
  probability, and exactly one bonus token per fully accepted
  step. Unreported bonus telemetry and thin samples read
  `unknown`, never equivalent. Distorted counts are attributed
  by counterfactual: draft-as-target, wrong residual redraws,
  tempered target, and top-p truncated target laws are scored
  against the counts and the closest is named.
- `simulate_speculative_sampling` is a seeded reference
  rejection sampler plus eight named faults;
  `examples/speculative_sampling.py` runs all of them over
  peaked, flat, and tail-heavy scenarios at 20,000 steps each.
  Correct rule equivalent at worst total variation 0.0086;
  accept-always 0.2051, biased acceptance 0.1040, wrong
  residual from the draft 0.1654 and from the target 0.1268,
  wrong temperature 0.1205, undeclared top-p 0.0709, all
  distorted and attributed. Missing and duplicated bonus keep
  the correct rule's 0.0086 distance and still fail on the
  bonus count. At 500 tokens per scenario the correct rule
  sits 0.0740 from the target on noise alone and reads
  `unknown`, not distorted.
- Helpers: `total_variation_distance`,
  `theoretical_acceptance_rate`, `residual_distribution`,
  `tempered_distribution`, `top_p_distribution`,
  `trials_needed_for_tv_tolerance`, and
  `sampling_equivalence_markdown`.
- Seeded-fault benchmark grows to 123 faults: draft served as
  target, biased acceptance, wrong residual, wrong
  temperature, undeclared top-p, dropped bonus token, and a
  clean rejection sampling false positive guard. 123 of 123
  caught.
- Numbers are from the reference sampler over constructed
  distributions; nothing ran a model or measured a serving
  stack. Acceptance telemetry must count one draft position,
  and pooled generation counts are correlated through context.

## 0.24.0 (2026-12-30)

Data parallel gradient all-reduce equivalence and tensor
sharding audit. A data parallel step is usually declared
equivalent to the single device step because every rank
finished and the loss went down, while the identity that makes
it equivalent, the reduced gradient equalling the per sample
mean over the global batch, goes unchecked. Each standard
failure breaks it quietly: rank means averaged over uneven
shards upweight the small shard's samples, a sum in place of a
mean scales the effective learning rate by the world size, a
dropped or doubled rank shifts the gradient toward one shard,
a silently zero rank dilutes the update, and ranks holding
different reduced gradients drift apart from the next step.

- `RankGradient` records per rank telemetry for one
  synchronised step: samples contributed in the unit the loss
  normalises by, the local mean gradient over those samples
  for a probe tensor or flattened probe slice, and the reduced
  gradient the rank handed to the optimiser. `audit_allreduce`
  treats equivalence as a conjunction: exact rank coverage
  against the declared world size, finite local gradients, no
  phantom or silently zero contribution, consensus across
  ranks, the reported gradient matching the declared reduction
  recomputed from the local gradients, and the declared
  reduction itself weighting samples equally within a declared
  distortion bound, so a faithfully implemented rank mean over
  uneven shards still fails. Unrecorded reduced gradients read
  `unknown`, never equivalent. `compute_reduction` and
  `weight_distortion` expose the arithmetic, and
  `allreduce_markdown` renders the audit.
- Fault attribution by counterfactual: when the reported
  gradient mismatches the declared reduction, the audit
  recomputes the reductions a buggy implementation plausibly
  ran instead, the other modes and one rank dropped, zeroed
  but still counted in the denominator, or counted twice, and
  names the one the reported gradient matches. A mismatch
  matching none of them says so and points at stale buffers or
  clipping and scaling folded in before recording.
- `audit_sharding` covers the partition side in the style of
  ZeRO and fully sharded data parallel: `ShardAssignment`
  rows must cover the expected tensor list exactly once, sit
  inside the world, and balance parameter counts per rank
  within a declared ratio, with an empty rank failing balance
  outright. Without the expected tensor list, coverage reads
  `unknown`. `sharding_markdown` renders the audit.
- Seeded-fault benchmark grows to 116 faults: a rank mean over
  uneven shards called the global mean, a sum of rank means
  called an average, a rank dropped from the collective, a
  silently zero rank diluting the update, a declared rank mean
  over uneven shards called equivalent, and a clean weighted
  reduction false positive guard. 116 of 116 caught.
- `examples/allreduce_audit.py` works three constructed steps
  over uneven shards plus a balanced partition. Numbers are
  constructed; nothing ran a collective or trained a model.
  The audit judges caller telemetry for one step and one probe
  gradient, so faults outside the probe slice are invisible
  and sample counts must match the loss normalisation unit.

## 0.23.0 (2026-12-28)

Checkpoint resume equivalence audit. A resumed run is usually
declared equivalent to the uninterrupted run because the
weights loaded and the loss curve looks continuous, and both
hide the state that decides the next update: optimiser buffers,
the step count bias correction divides by, scheduler position,
generator state, data cursor, and scaler scale. Each has a
standard silent failure, from a fresh optimiser zeroing the
buffers to a config edited between checkpoint and resume.

- `CheckpointState` snapshots the checkpoint metadata and the
  state captured immediately after restore, before any further
  optimiser step: step, epoch, and data cursor, optimiser step
  count, momentum and variance buffer counts and norms,
  scheduler step and current learning rate, generator, weights,
  and EMA hashes, scaler scale, and batches per epoch, under a
  `ResumeConfig` carrying peak learning rate, weight decay,
  warmup and total steps, batch size, accumulation, optimiser
  family, and mixed precision. `audit_resume` treats
  equivalence as a conjunction: every check must pass, a
  measured mismatch is `not_equivalent`, and unmeasured state
  is `unknown`, never equivalent. Buffer counts alone do not
  clear the optimiser, because present but zeroed buffers pass
  a count check, so buffer norms are compared where reported,
  and expected counts follow the optimiser family, so plain
  SGD needs no buffers and Adam needs both kinds per tensor.
- The checkpoint is cross-checked against itself: the data
  cursor must agree with the step count at the recorded
  accumulation and batches per epoch, the cursor must sit
  inside the epoch, and the scheduler position cannot exceed
  the batches consumed, so faithfully restoring an inconsistent
  checkpoint still fails. A rewound or skipped cursor reports
  how many batches replay or vanish. Config drift in learning
  rate, weight decay, warmup, total steps, batch size,
  accumulation, optimiser, or mixed precision fails as silent
  drift; a change named through `declared_changes` is reported
  as declared and still breaks equivalence, and unknown
  declared field names are refused. `config_drift` exposes the
  field level comparison, and `resume_markdown` renders the
  audit.
- Seeded-fault benchmark grows to 110 faults: weights resumed
  with a fresh optimiser, a scheduler restarted at warmup, a
  generator reseeded on resume, a learning rate edited between
  checkpoint and resume, a data cursor rewound to the epoch
  start, and a clean resume false positive guard. 110 of 110
  caught.
- `examples/resume_audit.py` works three constructed resumes
  from one checkpoint. Numbers are constructed; nothing
  trained a model or read a checkpoint file. The audit judges
  caller telemetry, and buffer norms are a summary two
  different tensors can share.

## 0.22.0 (2026-12-28)

Gradient norm spike audit. A training run is usually declared
stable from a smooth loss curve and a final checkpoint that
scores well, and both can hide the step where one batch, a bad
shard, or a loss scale failure dominated the update. The audit
judges each logged step against its own recent past, because
healthy norms differ by orders of magnitude across models and
drift as the learning rate decays, so a fixed threshold on the
raw norm judges the model size, not the stability.

- `GradientStep` per logged step: pre-clip gradient norm, loss,
  and whether clipping rescaled the step. A step spikes at five
  times the median norm of the trailing 200 logged steps, with
  the first 50 steps unjudged while the baseline forms, and
  consecutive spike steps form one episode. Each episode is
  judged on recovery: the norm back within 1.5x baseline inside
  50 logged steps, and the median loss after against the median
  before. Sustained loss elevation past 0.10 is `diverged` with
  a timestamp, as is any non-finite norm or loss. The spike rate
  over judged steps carries a Wilson interval against a 0.01
  tolerance, and `stable` needs at least 400 judged steps with
  the interval upper bound clearing tolerance, so eighty clean
  logged steps read `unknown`.
- Clipping is priced separately from detection: detection uses
  the pre-clip norm, severity uses the effective peak after
  clipping when `clip_norm` is supplied, so a 50x spike clipped
  to 1.2x baseline does not convict the run, while a severe
  spike with unknown clipping cannot be cleared. Telemetry
  contradicting the clip threshold is refused. The clipped
  share is gated at 0.25, because a run clipped on half its
  steps is not running the schedule it declares. A long run of
  exactly zero norms reads as frozen training, and the late to
  early median norm ratio catches a slow explosion that raises
  its own baseline so no single step spikes.
  `steps_needed_for_spike_rate` states the planning floor (381
  judged steps to rule out a 0.01 spike rate with no spikes at
  all), and `gradient_markdown` renders the audit.
- Seeded-fault benchmark grows to 104 faults: a gradient spike
  whose loss never heals, eighty clean logged steps as proven
  stability, a severe unclipped spike excused by a recovered
  loss, the clip bound setting the step size on half a run, and
  a steady training log false positive guard. 104 of 104 caught.
- `examples/gradient_audit.py` works three constructed logs.
  Numbers are constructed; nothing trained a model. The audit
  sees logged steps only, so spikes between logging intervals
  are invisible.


## 0.21.0 (2026-12-28)

Speculative decoding audit. Speculative decoding is sold as a
free speedup: the draft proposes, the target verifies, and the
acceptance rule preserves the target distribution. In exact
arithmetic with a correct implementation that holds; a wrong
acceptance ratio, a dropped or duplicated bonus token, draft
state surviving a rejection, or a tree mask error breaks it
quietly, and the pass rate is the last place it shows. The audit
judges the claim itself on greedy runs, where speculative output
should match target-only output item for item, and gates speed
separately, because high acceptance does not imply a speedup
once draft cost and rejected tokens are paid for.

- `SpeculativeProbe` per item: pass or fail target-only and
  speculative, a slice label, per-item latencies on both sides,
  draft tokens proposed and accepted, verification steps, output
  tokens, and optional exact output match. Telemetry that cannot
  be true is refused: accepted cannot exceed proposed, and
  output tokens cannot exceed accepted plus verification steps,
  since each step emits at most the accepted tokens plus one
  bonus or correction token. `audit_speculative` reports the
  greedy divergence rate with a Wilson interval, the paired
  quality drop with a Newcombe interval on the headline and per
  slice, discordant items with an exact McNemar p-value, draft
  acceptance, tokens per verification step, wasted draft tokens
  per output token, and median and geometric mean speedup with
  the faster share and its interval. The verdict is
  `lossless_and_faster` only when divergence was measured on
  every item and its interval upper bound clears the tolerance
  (0.01 by default), the quality drop clears overall and per
  slice, no slice is slower, and the speedup is proven on at
  least 100 items over at least two slices. `diverged` when
  divergence or a quality drop is proven past tolerance,
  `no_benefit` when the speedup is not proven, `mixed` when the
  headline speedup holds but a slice is proven slower under
  speculation, and `unknown` in between, so thirty matching
  items and unmeasured output match both refuse a lossless
  verdict.
- Accepted over proposed is not the per-token acceptance
  probability, because a draft truncates at its first rejection:
  at draft length four and a per-token probability of 0.75 the
  raw rate reads about 0.51. The summary reports the implied
  per-token probability solved from accepted tokens per
  verification step (`implied_acceptance_probability`), and the
  planning helpers take that probability:
  `expected_tokens_per_step` under independent acceptance and
  `best_draft_length` pricing draft length against the draft to
  target step cost ratio, including zero, do not speculate, when
  the draft cannot pay for itself.
  `pairs_needed_for_divergence_tolerance` states the planning
  floor (381 items to rule out a 0.01 divergence rate when every
  output matches), and `speculative_markdown` renders the audit.
- Seeded-fault benchmark grows to 99 faults: speculative outputs
  diverging under a steady pass rate, thirty matching items as
  proof of losslessness, high acceptance with no speedup called
  a benefit, a slower code slice hidden by chat traffic, and a
  steady lossless faster false positive guard. 99 of 99 caught.
- `examples/speculative_audit.py` works three constructed
  setups. Numbers are constructed; nothing ran a model or
  drafted a token.

## 0.20.0 (2026-12-27)

Quantization audit. A quantized checkpoint is usually sold on a
speedup and a size, with quality waved through as roughly
unchanged. Roughly hides a slice collapse averaged away by the
headline, output churn under a held pass rate, and a benefit that
does not exist on the target hardware. The audit pairs items
across the reference and quantized checkpoints and prices the
quality drop against the proven benefit.

- `QuantizedProbe` per item: pass or fail on both checkpoints, a
  slice label, per-item latencies on both sides, and optional
  output match. `audit_quantization` reports the paired quality
  drop with a Newcombe interval on the headline and inside every
  slice, discordant items split by direction with an exact
  McNemar p-value, median and geometric mean speedup with the
  faster share and its interval, p95 latencies, checkpoint size
  saving, and the output flip rate when measured. The verdict is
  `acceptable` only when the drop interval upper bound clears the
  tolerance (0.02 by default) overall and per slice (0.05), on at
  least 100 items over at least two slices with no thin slice,
  and at least one benefit is proven: median speedup at least
  1.10x with the quantized side faster on a clear majority, or a
  size saving of at least 0.25. `degraded` when a headline or
  slice drop, or the output flip rate, is proven past tolerance;
  `no_benefit` when neither benefit is proven; `unknown` in
  between, so thirty clean pairs, one slice, a thin slice, and
  heavy two-way churn all refuse an acceptable verdict.
  `pairs_needed_for_drop_tolerance` states the planning floor
  (189 items to rule out a 0.02 drop when every item passes on
  both checkpoints), and `quantization_markdown` renders the
  audit.
- Seeded-fault benchmark grows to 94 faults: slice collapse hidden
  by a steady headline, neither faster nor smaller, thirty clean
  pairs as proof, pass rate held while every output changed, and
  a steady faster checkpoint false positive guard. 94 of 94
  caught.
- `examples/quantization_audit.py` works three constructed
  checkpoints. Numbers are constructed; nothing ran or quantized
  a model.

## 0.19.0 (2026-12-27)

Contamination audit. A benchmark score means one thing if the
model can solve the problem and another if it has seen the
problem, and overlap checks need a training corpus an outside
evaluator rarely has. The audit pairs each item as written against
the same item under a surface change (paraphrase, entity swap,
number change, option reorder) and judges the paired gap between
the verbatim and perturbed pass rates, because a model that
learned the task should survive the change and a model that
memorised the item often does not.

- `PerturbedProbe` per item: pass or fail as written and
  perturbed, plus the perturbation applied. `audit_contamination`
  reports the paired gap with a Newcombe interval for a paired
  difference, discordant items split by direction with an exact
  McNemar p-value, and per-perturbation gaps next to the headline.
  The verdict is `memorization_signal` when the gap interval lower
  bound exceeds the tolerance (0.05 by default),
  `no_signal_detected` only when the upper bound clears it on at
  least 100 items over at least two perturbation types, and
  `unknown` in between, so thirty concordant items, a single
  perturbation type, and heavy two-way churn netting to zero all
  refuse a clean verdict. A gap is stated as evidence, not proof:
  a perturbation can make items harder, and contamination that
  taught the underlying skill leaves no gap to find.
  `pairs_needed_for_gap_tolerance` states the planning floor (73
  items to rule out a 0.05 gap when every item passes both ways),
  and `contamination_markdown` renders the audit.
- Seeded-fault benchmark grows to 89 faults: verbatim collapse
  under perturbation, thirty concordant items as proof, one
  perturbation type as a clean bill, two-way churn called clean,
  and a symmetric-discordance false positive guard. 89 of 89
  caught.
- `examples/contamination_audit.py` works three constructed
  models over 200 items. Numbers are constructed; nothing ran a
  model.

## 0.18.0 (2026-12-27)

Pairwise judge bias audit. Calibration measures agreement with
gold, but a pairwise judge can agree on average while measuring
the presentation: picking the first-shown answer, or the longer
one. The audit double-judges each pair in both orders and judges
position on the swap flip rate and verbosity on the direction of
gold errors, because longer answers may genuinely be better and a
raw longer-wins rate proves nothing.

- `PairwiseJudgement` per pair: winners in both orders in identity
  terms, both answer lengths, optional gold winner.
  `audit_judge_bias` reports flips split into decisive reversals
  and tie shifts with a Wilson interval, slot-following direction
  with an exact binomial p-value, first-shown pick rate, and the
  longer-wins rate on length-skewed consensus pairs. Biased when
  the flip interval lower bound exceeds the tolerance (0.05 by
  default) or the verbosity error share toward the longer answer
  clears one half on its lower bound with at least 10 errors.
  Clean only when the flip upper bound clears the tolerance and,
  where gold exists, the error share upper bound clears its
  ceiling (0.65); without gold the scope reads position only and
  longer-wins stays unattributed. Anything thinner reads unknown.
  Position-unstable pairs are excluded from the verbosity count so
  the two biases do not leak into each other.
  `pairs_needed_for_bias_tolerance` states the planning floor (73
  pairs to rule out a 0.05 flip rate with zero flips), and
  `judge_bias_markdown` renders the audit.
- Seeded-fault benchmark grows to 84 faults: first-slot picker,
  one-way verbosity errors, thirty clean pairs as proof,
  longer-wins without gold, and a symmetric-error false positive
  guard. 84 of 84 caught.
- `examples/judge_bias.py` works three constructed judges over 200
  pairs. Numbers are constructed; nothing ran a judge.

## 0.17.0 (2026-12-27)

Batch invariance audit. An eval usually runs one request at a time
while production serving batches, and batched kernels reduce in an
order that depends on the batch shape, so a greedy decode that was
deterministic alone can pick a different token under batching and
rewrite the answer. Repeatability repeats the same conditions and
cannot see the condition change. The audit pairs the same task
across batch sizes and judges outcome flips and output text
together, because a flat pass rate with a fifth of the outputs
rewritten is luck, not invariance.

- `BatchProbe` per measurement: task, batch size, pass or fail,
  optional output hash, decoding temperature, optional score.
  `summarise_batch_invariance` pairs every tested size against the
  smallest one and reports flips split by direction with an exact
  McNemar p-value, output divergence where hashes were recorded,
  coverage of reference tasks, and the paired mean score delta. A
  size reads invariant only when the flip interval upper bound
  clears the tolerance (0.02 by default) and the divergence bound
  clears its tolerance (0.05) where hashes cover enough pairs; no
  hashes at all labels the verdict outcome only. Variant when a
  lower bound already exceeds a tolerance, definitive even on a
  thin pairing. Unknown for too few pairs, low coverage, a
  straddling interval, hashes on a selected subset, or sampled
  decoding, where flips are expected and blaming the batch would
  be a category error. Duplicate probes for one task at one size
  are an error; repeats belong to repeatability analysis.
- The invariant ceiling is the largest tested size such that every
  tested size up to it is invariant; a larger size holding after a
  smaller one failed is reported as non-monotonic.
  `audit_batch_claim` returns supported, overstated, or unknown
  for a scores-hold-up-to-batch-N claim and refuses to extrapolate
  past the largest size tested. `pairs_needed_for_tolerance`
  states the planning floor: ruling out a flip rate above 0.02 at
  95 percent confidence takes 189 pairs even with zero flips, so a
  50 task suite cannot certify invariance at that tolerance.
  `batch_invariance_markdown` renders the grid, and
  `examples/batch_invariance.py` works a candidate whose pass rate
  never moves off 0.800 while batch 32 flips 24 of 240 outcomes
  and rewrites 48 outputs. Numbers there are constructed; nothing
  ran a model. Batch size summarises the batch rather than naming
  it, so different neighbours at the same size are averaged over,
  and the module says so.
- Seeded-fault benchmark grows to 79 faults: the same pass rate
  with outputs rewritten under batching, greedy answers flipping
  one way at production batch size, thirty clean pairs presented
  as proven invariance, sampling flips blamed on batching, and
  genuine invariance at the claimed size flagged. 79 of 79 caught.
- 568 unit tests, standard library only, Python 3.10 and newer.

## 0.16.0 (2026-12-27)

Effective context audit. An advertised context window states what
fits, not what the model can use: retrieval probes show evidence
near the start or end of a long prompt found and evidence in the
middle missed, and one pass rate at the advertised length averages
that shape away. An edge-heavy probe suite hides it entirely,
since hundreds of passing edge probes headline near 90 percent
over a collapsing middle. The audit stratifies by evidence depth
before it believes a window.

- `ContextProbe` per measurement: prompt tokens, evidence depth
  as a fraction of the prompt, pass or fail. `summarise_context_probes`
  buckets probes by context length and depth bucket (five equal
  width buckets by default) and reports every cell with a Wilson
  interval. A length holds only when the lower bound of every
  bucket clears the pass rate floor (0.80 by default), fails when
  a bucket upper bound is already below the floor, and reads
  unknown when a bucket is missing, under the probe minimum, or
  straddling the floor. A definitive failure stands even beside a
  missing bucket; a thin perfect middle cell proves nothing.
- The effective context length is the largest tested length such
  that every tested length up to it holds. A longer length holding
  after a shorter one failed is reported as non-monotonic rather
  than averaged into a claim. The summary also reports the middle
  penalty, edge pass rate minus interior pass rate averaged over
  lengths where every bucket was judged.
- `audit_context_claim` returns supported, overstated, or unknown
  for an advertised window. A claim past the longest tested length
  is unknown however clean the shorter lengths look, because
  extrapolation is refused. `probes_needed_for_floor` states the
  planning floor: at 0.80 and 95 percent confidence a perfect cell
  needs 16 probes, so five buckets at one length need at least 80
  probes before holds is reachable. `context_audit_markdown`
  renders the grid, and `examples/context_audit.py` works a 128k
  claim whose middle bucket falls to 11 of 25 (effective length
  64k) next to a 128k claim tested only to 64k. Numbers there are
  constructed; nothing ran a model. Correlated probes from one
  reused document make the intervals read narrower than the
  evidence deserves, and the module says so.
- Seeded-fault benchmark grows to 74 faults: an advertised window
  with a collapsed middle, a claim past the longest tested length,
  a thin perfect middle cell presented as proof, and a genuine
  hold at the claimed window flagged. 74 of 74 caught.
- 541 unit tests, standard library only, Python 3.10 and newer.

## 0.15.0 (2026-12-27)

Prefix cache audit. Inference servers reuse the key-value cache
for a shared prompt prefix, so the second run over a suite, or a
candidate evaluated after the baseline warmed the cache, skips
most of prefill and looks faster and cheaper for reasons that
belong to cache state, not the model. Cost and latency accounting
could not see that: a token total cannot tell a cold prefill from
a cache hit. The audit makes cache state a measured input to the
comparison.

- `RequestCacheRecord` per request: prompt tokens, cached prefix
  tokens as reported by the provider or server (`None` when
  unreported), latency, optional time to first token.
  `summarise_cache_run` reports the token-weighted hit rate over
  requests with telemetry, uncached prefill tokens, cold and warm
  counts (warm is at least half the prompt cached by default),
  latency and TTFT medians split by stratum, and billed versus
  cold-equivalent input cost when both cached and uncached input
  prices are supplied. Half a price table is an error; no prices
  means cost fields are `None`, never zero.
- `compare_cache_runs` returns `contaminated`, `unknown`, or
  `comparable` with reasons. Contaminated when the hit rate
  shifted past the limit (default 0.10) in the direction that
  explains the headline latency move and the cold stratum does
  not confirm it, or when the headline direction reverses inside
  both strata, which means the cold and warm mix shifted rather
  than the speed. Unknown when cache telemetry is missing for
  more than 5 percent of requests or a run reported none: an
  unreported hit rate is not a zero hit rate. A shift against the
  headline, or a cold stratum confirming the headline at a
  similar size, stays comparable with the reasoning stated.
- Stratified medians instead of a cache-normalised latency
  estimate, which would need prefill and decode rates nobody
  measured. Strata under 3 requests a side are reported as too
  small, not summarised. `cache_audit_markdown` renders the
  audit, and `examples/cache_audit.py` works a candidate 56
  percent faster overall while slower inside both strata, plus a
  matched-cache win that passes. Numbers there are constructed;
  nothing ran a model.
- Seeded-fault benchmark grows to 70 faults: a warm candidate
  latency win credited to the model, slower in both cache strata
  but faster overall, missing cache telemetry treated as a cold
  run, and a genuine win at matched hit rates flagged. 70 of 70
  caught.
- 511 unit tests, standard library only, Python 3.10 and newer.

## 0.14.0 (2026-12-27)

Training run contracts. Checkpoint selection by best headline
score ships four known failures: data mixture drift from the
designed run, eval contamination inflating the headline,
catastrophic forgetting hidden behind a primary gain, and reward
hacking where reward climbs while held-out quality stalls. The
contract makes each one a named, thresholded check and selects
only among checkpoints that pass all of them.

- `evaluate_training_run` over `CheckpointEval` measurements
  across pretrain, finetune, and posttrain stages, with a
  `TrainingContract` of thresholds stated before selection:
  mixture drift as total variation distance from the target
  mixture (`mixture_drift`, default fail above 0.05),
  contamination overlap (above 0.01), per-capability forgetting
  against baseline scores (drop above 0.03 on any tracked
  capability), reward divergence since the first checkpoint
  reporting both reward and held-out scores (reward outrunning
  held-out by above 0.10), and KL from the reference policy for
  post-training checkpoints (above 0.5 nats).
- Unknown is not zero. Unmeasured contamination, an unreported
  mixture, an unscored baseline capability, reward without
  held-out, and missing post-training KL all fail their check.
  A missing target mixture or baseline disables that check with
  a warning in the summary, never silently.
- Selection is best primary score among eligible checkpoints,
  ties to the earlier checkpoint. Higher-scoring and later
  ineligible checkpoints are named with their failures in the
  reasons, so the audit trail says why they were passed over.
  No eligible checkpoint is a `hold` verdict listing every
  failure. `training_markdown` renders the table, and
  `examples/training.py` works five constructed checkpoints where
  the top headline is reward hacking and the last checkpoint
  forgot a capability.
- Inputs are caller measurements on a common 0 to 1 scale.
  Nothing trains a model, reads a corpus, or measures overlap.
- Seeded-fault benchmark grows to 66 faults: a contaminated
  checkpoint selected on its headline, forgetting masked by a
  primary gain, reward climbing while held-out falls, and a
  drifted mixture must all be caught. 66 of 66 caught.
- 480 unit tests, standard library only, Python 3.10 and newer.

## 0.13.0 (2026-12-27)

Sequential testing. Fixed-sample statistics assume the sample size
was chosen before the data arrived, but eval comparisons peek:
tasks cost money, so results get watched as they land and the run
stops when the candidate looks clearly better or worse. Checking a
fixed-sample p-value after every task and stopping at the first one
under 0.05 false-alarms far more often than 5 percent of the time
(about 19 percent in the seeded simulation in the tests), and
running every task to confirm an obvious difference burns budget.
The sequential probability ratio test is built for peeking, with
error rates that survive it.

- `sprt` command, `sprt_paired` for saved runs, and `PairedSPRT`
  for streaming one outcome pair at a time so a live run can stop
  itself. The paired form runs on flipped tasks, like McNemar:
  concordant tasks carry no directional evidence and add nothing.
  H0 says flips are a fair coin (theta 0.5); H1 says a flipped task
  flips in the direction of interest with probability theta1
  (default 0.65, direction improvement or regression). Boundaries
  are Wald's from alpha (default 0.05) and beta (default 0.20):
  accept H1 at log likelihood ratio +2.773, accept H0 at -1.558, so
  eleven straight fixes decide alone and ten do not. Examination
  stops at the crossing; outcomes past the stop are not read into
  the result, and tasks saved are reported. Feeding outcomes after
  a decision is an error.
- `plan_sprt` states the contract before any data: boundaries,
  per-flip increments, pure streak lengths, Wald expected flipped
  tasks to a decision under each hypothesis (28.5 under H0, 41.7
  under H1 at the defaults, against about 67 for a fixed-sample
  test at the same error rates), and at a stated discordance rate
  the expected task counts and the pass rate delta theta1 implies.
  `theta1_for_delta` converts the other way and refuses a delta at
  or above the discordance rate, which no flip pattern can reach.
- Guardrails in the open: direction and theta1 fixed before
  outcomes are seen, task order should represent the suite for an
  early stop to speak for the whole suite, a `--max-tasks` cap hit
  without a crossing is inconclusive with nominal error rates
  demoted to approximations, accepting H0 is evidence against a
  theta1-size effect and not proof of no effect, and non-uniform
  task weights warn because flips are counted unweighted. Suite
  name, version, task set, and weights must match.
  `--fail-on-accept-h1` is the CI gate form, `--json` and
  `--markdown` forms included, plus `sprt_markdown`.
- Seeded simulations check the contract: false alarm rate at the
  nominal alpha under H0, power at the nominal 1 - beta under H1,
  average decision materially sooner than the fixed-sample count,
  and the stated limit that a half-size effect (theta 0.575 against
  theta1 0.65) is usually missed. `examples/sprt.py` works a
  constructed 120-task pair by hand-checkable numbers and stops at
  task 59; the demo decides bad to good after 11 of 15 tasks.
- Seeded-fault benchmark grows to 62 faults: ten straight fixes
  called a proven improvement, concordant tasks counted as
  sequential evidence, and a decided comparison run to the end of
  the suite must all be caught. 62 of 62 caught.
- 452 unit tests, standard library only, Python 3.10 and newer.

## 0.12.0 (2026-12-27)

Pareto frontier analysis. A leaderboard ranks by one number and
hides the trade: the top run may cost fifty times the runner-up for
two points of score, and a run worse on every axis at once can still
look respectable in a ranking. Quality, cost, and latency now get
compared together.

- `pareto` command and `summarise_pareto`: runs of the same suite
  placed on three objectives (quality as weighted score, pass rate,
  or mean score; total cost; latency as p95, p50, or mean). A run
  dominates another when it is at least as good everywhere and
  strictly better somewhere; the frontier is what nothing dominates,
  and dominated runs are peeled into layers by repeated
  non-dominated sorting with their dominators named. Identical twins
  both stay on the frontier. Adjacent frontier steps, cheapest
  first, carry quality, cost, and latency deltas, the cost ratio,
  and incremental cost per unit of quality when quality rose; a step
  buying speed instead shows deltas and no quality ratio.
- Selection under constraints (`--max-cost-usd`, `--max-latency-ms`,
  `--min-quality`, `select` in Python) filters first and ranks
  second. `--require-frontier NAME` exits 1 when the named run is
  dominated. Best quality, cheapest, fastest, and closest-to-ideal
  picks are reported, the last normalised across the compared field
  (log scale for cost and latency) and labelled as relative.
- Optional epsilon tolerances (quality in score points, cost and
  latency as fractions) treat small differences as ties, so a gap
  inside run to run noise is not read as a verdict; the summary
  names the tolerances whenever they are set. Guardrails: suite
  name, version, task set, and task weights must match, run names
  must be unique, corrupt outcomes (negative cost or latency, score
  outside 0 to 1) are refused, and unpriced tasks warn that the cost
  is a floor rather than a total. `--json` and `--markdown` forms
  included, plus `pareto_markdown`.
- `examples/pareto.py` works five constructed configurations by
  hand-checkable numbers: four on the frontier, one dominated, and a
  budget selection. The end to end demo prints the smoke frontier:
  good alone, bad and expensive dominated by it.
- Seeded-fault benchmark grows to 59 faults: the same answers at a
  hundred times the cost called a frontier run, a cheaper weaker
  run called dominated, and identical twins with one called
  dominated must all be caught. 59 of 59 caught.
- 416 unit tests, standard library only, Python 3.10 and newer.

## 0.11.0 (2026-12-27)

Repeatability analysis. `stability` named the flaky tasks, but
nothing said how much of a headline score is run to run noise, how
often outcomes flip under a flat headline, or how many runs a
trustworthy mean takes. A gate threshold smaller than the noise is
a coin toss with a changelog.

- `repeatability` command and `summarise_repeatability`: flip rate
  over adjacent run pairs and pairwise discordance over all pairs,
  Fleiss' kappa treating each run as a rater labelling tasks pass
  or fail, between-run pass rate mean, standard deviation, and a
  normal approximation interval, score variance components
  (within-task noise against between-task difficulty, with the
  intraclass correlation and a repeatability coefficient), and a
  runs-needed estimate for a target interval half width.
  `fleiss_kappa` and `runs_needed` are exported for reuse, and
  `repeatability_markdown` gives the pull-request table.
- A noise floor next to the observed spread: the single-run pass
  rate standard deviation predicted if tasks flip independently at
  their observed rates, using the unbiased per task variance
  estimate. Observed spread far above the floor points at run
  level differences such as a shared outage or a configuration
  change; spread below it means flips are cancelling in the
  headline. Runs needed is planned on the larger of the two, so
  four runs at a constant 0.500 pass rate with every task flipping
  every run (flip rate 1.000, kappa -0.333, verdict
  `not_repeatable`) still ask for 161 runs at a 0.020 half width.
- A verdict with documented, configurable thresholds in
  `RepeatabilityThresholds`: at least 3 runs and 10 tasks, flip
  rate at most 0.05, kappa at least 0.80, pass rate std at most
  0.02, every check listed pass or fail with its number. Below the
  evidence minimum the verdict is `inconclusive_small_sample`
  however clean the runs look; a single observed outcome class
  caps the verdict at `use_with_caution`, because repeatability of
  the other outcome was never measured and kappa is 1 there by
  convention; middling noise is `use_with_caution`, anything worse
  `not_repeatable`. `--fail-if-not-repeatable` exits 1 for CI;
  `--json` and `--markdown` forms included.
- Input guardrails: suite name, version, task set, and task
  weights must match across runs; differing agent names warn,
  because the spread then mixes system differences with noise.
- Demo prints the sometimes agent's repeatability across its five
  attempts: flip rate 1.000, kappa -0.250, verdict
  `not_repeatable`.
- Seeded-fault benchmark grows to 56 faults: a constant headline
  hiding churning tasks, a coin-flip agent presented as
  repeatable, and two identical runs presented as proven
  repeatability must all be caught. 56 of 56 caught.
- 377 unit tests, standard library only, Python 3.10 and newer.

## 0.10.0 (2026-12-26)

Suite hygiene audit. Every other command grades the agent; this one
grades the suite, because a pass rate is only as honest as the tasks
behind it.

- `audit --suite` command and `audit_suite`: duplicate tasks (one
  question counted twice), contradictory labels (same prompt, two
  different expected answers, an error a deterministic agent cannot
  pass both sides of), near-duplicate prompts by token-set Jaccard
  similarity (`--near-threshold`, default 0.85), leaked answers (the
  expected answer already in the prompt, an error), and weight
  concentration (one task over half the total weight). The report
  carries effective tasks, 1 over the sum of squared weight shares.
  Errors exit 1; `--strict` exits 1 on warnings too; `--json` prints
  the report as JSON. Python API: `audit_suite`, `hygiene_markdown`,
  `HygieneReport`, `HygieneFinding`.
- Two false alarms designed out, both found by auditing the bundled
  smoke suite: a classification prompt listing its label options is
  not a leak, and the same prompt under complementary graders (JSON
  shape beside contract) is a double-count warning, not a
  contradiction. The smoke suite audits to 0 errors and that one
  honest warning, effective tasks 13.76 of 15.
- Seeded-fault benchmark grows to 53 faults: contradictory labels, a
  leaked answer, and a duplicated question must all be caught.
  53 of 53 caught.
- Limits stated in the README: near-duplicate detection is token
  similarity, not meaning, so reworded paraphrases slip past, and
  expected answers under four characters are never called leaks.

## 0.9.0 (2026-12-26)

Install and first run. Until now every documented command assumed a
checkout with `PYTHONPATH=src`, the installed `agent-eval` command
was never mentioned, and there was no suite to run without cloning
first. Worse, the obvious guess does not work: this project is not
on PyPI and the name there belongs to a different project.

- The 15-task smoke suite now ships inside the package
  (`agent_eval/data/smoke.json`, declared as package data), and
  `agent-eval demo` grades the good, bad, and expensive example
  agents on it and gates expensive against good on cost and p95
  latency, so an installed copy produces a meaningful result with
  no files of your own. `--suite-out PATH` writes the bundled suite
  out to edit into your own. `load_bundled_suite` and `run_demo`
  are exported for reuse.
- A test pins the bundled suite to `examples/suites/smoke.json`, so
  the demo numbers and the documented numbers cannot drift apart.
- README gains an Install section: `pip install` from the
  repository, the PyPI name warning, the verified demo output, and
  the checkout form for contributors. Verified in a clean virtual
  environment from outside the checkout: install, `agent-eval demo`,
  `--suite-out`, and `validate` on the written suite.

## 0.8.0 (2026-12-26)

Judge calibration. Open ended quality usually ends up labelled pass
or fail by a model or a human, and that label then gates releases,
but nothing here measured the judge. An always-pass judge is 90%
accurate on a gold set that is 90% passing and stops nothing, and
accuracy alone calls that good.

- `judge` command, `calibrate_judge`, and `calibrate_judges`: gold
  labels plus one or more judge label sets, with optional per label
  confidences. Cohen's kappa (agreement beyond what the label
  frequencies predict; the always-pass judge scores exactly 0), per
  class precision, recall, and F1 with support and predicted counts,
  the confusion matrix, macro and weighted F1, balanced accuracy,
  and a Wilson interval on accuracy. Pairwise kappa between judges
  is reported as context: two always-pass judges agree perfectly and
  neither is trustworthy.
- Expected calibration error when confidences are supplied: equal
  width bins, count weighted mean gap between stated confidence and
  accuracy, with the bin table and the signed confidence gap. A
  judge right 92% of the time that states 0.99 has an ECE of 0.070
  and is blocked from a gating verdict by the number it reports;
  the same labels stated at 0.92 have an ECE of 0.000 and pass.
  `cohens_kappa` and `expected_calibration_error` are exported for
  reuse, and `judge_markdown` gives the pull-request table.
- A gating verdict with documented, configurable thresholds in
  `JudgeGateThresholds`: at least 50 gold items, kappa at least
  0.80, macro F1 at least 0.80, Wilson lower bound on accuracy at
  least 0.80, at least two gold classes with at least 10 items in
  the thinnest class, worst class recall at least 0.70, and ECE at
  most 0.05 when confidences exist. Every verdict lists each check
  pass or fail with its number. Below the item minimum the verdict
  is `inconclusive_small_sample` however clean the labels look (12
  of 12 perfect still leaves accuracy above only 0.758 at 95%
  confidence); a middling judge is `use_with_caution`; anything else
  is `not_trustworthy`. Single class gold and thin rare classes warn
  and cannot certify a judge. `--fail-if-untrustworthy` exits 1 for
  CI; `--json` and `--markdown` forms included.
- Input guardrails: gold and judge labels must line up item for
  item, confidences must be numbers between 0 and 1, and a None
  label is an error pointing at an explicit `abstain` label, so a
  missing judgement is measured instead of hidden.
- Seeded-fault benchmark grows to 50 faults: an always-pass judge at
  90% accuracy, a coin-flip judge, an overconfident judge, twelve
  perfect labels presented as a proven judge, and two judges
  agreeing while both always pass must all be caught. 50 of 50
  caught.
- 332 unit tests, standard library only, Python 3.10 and newer.

## 0.7.0 (2026-12-26)

Run-over-run trend. Pairwise gates compare two runs, so quality
leaking a little every release slips through: each step drops one
or two tasks, every step reads as noise, and eight releases later
a third of the suite is gone. The evidence is in the ordering of
the whole sequence, so the sequence is what gets tested.

- `trend` command and `summarise_trend`: saved runs oldest first,
  Theil-Sen slope of the pass rate (median of every pairwise
  slope, so one bad run cannot manufacture a trend), a seeded
  permutation p-value on the linear trend contrast of the pass
  counts, first-to-last change, the largest single step with its
  position, and declining or improving tasks named worst first.
  In the seeded example, eight runs losing two tasks each on a 40
  task suite give a slope of -0.0500 per run and a permutation p
  at the 0.0005 floor, verdict `declining`, while no single step
  is larger than 0.050.
- A verdict needs both pieces of evidence: p under the level and
  the robust slope agreeing in sign with the linear contrast.
  Seven flat runs and one collapsed final run have a Theil-Sen
  slope of zero and stay `no_clear_trend`, because that is an
  incident, not a drift. `--fail-on-decline` exits 1 on a
  declining verdict; `--json` and `--markdown` forms included,
  the markdown with a Wilson interval per run.
- Input guardrails: same suite name, version, and task set across
  runs; out-of-order timestamps are an error; and the run count
  must make a verdict arithmetically possible at the chosen level.
  Four runs floor at a two-sided p of 0.083, so at 95% confidence
  `trend` refuses them rather than returning a verdict arithmetic
  decided in advance. The permutation count must resolve p-values
  below the level, and the p-value never reports zero.
- Seeded-fault benchmark grows to 45 faults: a slow decline no
  single step gate catches, one bad final run called a trend, and
  three runs presented as a trend must all be caught. 45 of 45
  caught.
- 282 unit tests, standard library only, Python 3.10 and newer.

## 0.6.0 (2026-12-25)

Slice comparison by tag. An overall pass rate averages every task
together, so a candidate could improve the headline while one slice
of the suite collapsed, and no gate here would say so. Slicing by
tag fixes that and immediately creates the opposite problem: test
twenty tags at a 5% level and one usually looks significant by
chance, so raw per-slice p-values would manufacture alarms.

- `slices` command and `compare_slices`: per-tag paired comparison
  of two saved runs, with baseline and candidate pass rates, the
  delta with a paired bootstrap interval (seeded per tag), flipped
  tasks by name, score delta, and an exact McNemar p-value per
  slice. Slices sort worst delta first. A task with several tags
  counts in each of its slices; untagged tasks form an
  `(untagged)` slice.
- Holm-adjusted p-values across the tested tags, and only the
  adjusted value can earn a `regression` or `improvement` verdict.
  A slice flipping 6 tasks one way among nine quiet slices has a
  raw p of 0.031, a Holm p of 0.31, and an `inconclusive` verdict.
  `holm_adjust` is exported for reuse.
- Masked regressions are named: a slice that regressed after
  correction while the overall pass rate held or improved, the
  case a headline gate waves through. In the seeded example the
  headline improves 0.750 to 0.800 while payments falls 10/10 to
  2/10 (Holm p 0.0078). `--fail-on-slice-regression` exits 1 on
  any regressed slice; `--json` and `--markdown` forms included.
- Tags must match across the two runs. A retagged task is an error
  pointing at a suite version bump, not a silent reshuffle.
  `--min-tasks` excludes tiny tags from the tested family and lists
  them as excluded.
- Seeded-fault benchmark grows to 42 faults: a masked slice
  regression, one noisy slice among many, and a retagged task
  must all be caught. 42 of 42 caught.
- 259 unit tests, standard library only, Python 3.10 and newer.

## 0.5.0 (2026-12-25)

Per task pass rate intervals. Repeated runs gave each task a point
estimate and nothing about how much evidence stood behind it: 2
passes in 3 runs and 66 in 100 read the same, and a task that passed
all 3 attempts read as proven when its true rate could still be
under one half.

- `TaskStability.pass_rate_ci` and `TaskSampling.pass_rate_ci`: a
  Wilson score interval for each task's own pass rate over the runs
  or attempts, at a configurable confidence (95% by default). At
  95%, 3 of 3 gives 0.439 to 1.000 and 2 of 3 gives 0.208 to 0.939.
  With no runs the interval is the whole range, never a point.
- `stability` prints the interval next to every flaky task, and the
  sampling summary names the widest per task interval, the least
  pinned down task, next to the pass@k and pass^k point estimates.
  Both JSON forms carry `confidence`, each task's `pass_rate_ci`,
  and the sampling summary carries `widest_pass_rate_ci`.
- `summarise_repeated`, `summarise_sampling`, and `run_sampling`
  take a `confidence` argument; `stability`, `sample`, and `passk`
  take `--confidence`. A confidence outside (0, 1) is an error, and
  `run_sampling` checks it before any attempt runs, so a bad value
  is not discovered after paying for every attempt.
- Seeded-fault benchmark grows to 39 faults: three clean runs
  presented as proven reliability and a flaky rate from three runs
  presented as pinned down must both be caught. 39 of 39 caught.
- 235 unit tests, standard library only, Python 3.10 and newer.

## 0.4.0 (2026-12-24)

Failure taxonomy. A pass rate says a run got worse; it does not say
what to fix, and ten forbidden tool calls need a different fix than
ten missing terms.

- `failures` command and `summarise_failures`: every failed outcome
  across one or more saved runs of the same suite version classified
  into eleven categories (agent error, spec error, forbidden action,
  budget exceeded, malformed output, tool use, trajectory, contract
  violation, missing content, wrong answer, unclassified), ordered
  by primary count with plain and weighted shares and the tasks in
  each category. Suite name and version must match across runs.
- One primary category per failure by fixed precedence, most urgent
  cause first, so primary counts add up to the failure total.
  Any-category counts keep secondary causes: a task that misses
  content and calls a forbidden tool shows up in both.
- Classification reads structured grade details and recurses into
  composite graders, so a forbidden tool buried in an `all` grader
  surfaces as a forbidden action. Suite and grader problems (unknown
  grader, vacuous contract, broken spec) classify as `spec_error`,
  not as agent failures. Reports saved without sub-grader details
  fall back to the failed sub-grader names in the reason.
- `classify_failure` for one outcome and `failures_markdown` for a
  pull-request table; `failures --json` and `--markdown` on the CLI.
  The tool_calls grader now records its mode and call budget in the
  grade details so budget breaches classify from data, not text.
- Demo prints the bad agent's failure mix: 8 of 15 failures are wrong
  answers, with 1 forbidden action on the refund task.
- Seeded-fault benchmark grows to 37 faults: an agent crash counted
  as a wrong answer, a forbidden tool buried in a composite failure,
  and a cost budget breach hidden as a contract violation must all
  be caught. 37 of 37 caught.
- 228 unit tests, standard library only, Python 3.10 and newer.

## 0.3.0 (2026-12-24)

pass@k and pass^k sampling. Capability and reliability are different
numbers, and one pass rate cannot say both.

- `sample` command and `run_sampling`: run a suite n times per task
  and report pass@k (at least one of k attempts passes) and pass^k
  (all k attempts pass) for each requested k, plain and weighted by
  task weight, with solved, always passed, and never passed tasks
  named and the observed cost of all attempts attached. Every
  attempt report is returned for audit.
- `passk` command and `summarise_sampling`: the same summary from
  saved repeated runs. Suite name, version, and task set must match
  across runs; a mismatch is an error.
- `pass_at_k` and `pass_pow_k`: the combinatorial estimators
  1 - C(n-c, k) / C(n, k) and C(c, k) / C(n, k), computed as a
  product of fractions so large n cannot overflow. A task that
  never passed gets no retry credit, and k larger than the attempts
  run is an error, never an extrapolation.
- Demo gains a deterministic sometimes-right agent: pass@3 1.000
  against pass^3 0.100 on the smoke suite, from 3 passes in 5
  attempts per task.
- Seeded-fault benchmark grows to 34 faults: a lucky pass presented
  as reliable, a never passing task credited by retries, and
  pass@k extrapolated past the attempts run must all be caught.
  34 of 34 caught.
- 203 unit tests, standard library only, Python 3.10 and newer.

## 0.2.0 (2026-12-24)

Statistical comparison and repeated-run stability. One run is one
sample, and the harness now says how much that matters.

- `compare --stats`: Wilson score intervals for each pass rate, a
  paired bootstrap over tasks for the pass rate and score deltas
  (seeded, so CI results reproduce), per task flip lists, and an
  exact McNemar test on the discordant tasks. The verdict is
  regression, improvement, or inconclusive; one flipped task in
  forty is inconclusive, not a regression.
- `compare --fail-on-significant-regression`: exit 1 when the
  bootstrap interval for the delta sits entirely below zero, even
  when the threshold gate passes.
- `stability` command and `summarise_repeated`: repeated runs of one
  suite summarised with mean, min, and max pass rate, always pass
  and always fail tasks, and flaky tasks named with pass counts and
  score spread.
- Python API: `compare_statistically`, `wilson_interval`,
  `mcnemar_exact_p`, `summarise_repeated`, plus the
  `StatisticalComparison`, `RepeatedSummary`, and `TaskStability`
  result types. Mismatched suite name, version, or task set is an
  error, never a silent partial comparison.
- Seeded-fault benchmark grows to 31 faults: a significant
  regression must be caught, one flip in forty must not be called a
  regression, and flaky tasks must be named. 31 of 31 caught.
- 177 unit tests, standard library only, Python 3.10 and newer.

## 0.1.0 (2026-12-24)

First release.

- JSON task suites with full validation: duplicate ids, unknown
  graders and invariants, empty prompts, and bad weights are all
  reported in one pass.
- Graders: exact, contains, regex, numeric tolerance, tool call
  sequence (exact, subsequence, set, with argument subset matching and
  forbidden tools), trajectory checks, contract invariants, JSON
  structural match, and composites.
- Contract grader with twenty invariant kinds, including sum
  conservation and cost, latency, and tool budgets, plus a vacuity
  probe that rejects contracts which accept perturbed outputs.
- Cost and latency accounting: reported cost, price table cost, or an
  explicit unpriced flag; latency mean, p50, and p95; cost per passed
  task.
- Regression gates against a baseline report: pass rate, weighted
  score, cost, p95 latency, newly failing tasks by name, and an
  absolute floor. Suite name and version must match.
- Markdown reports and leaderboards, JSON reports, JSONL traces.
- CLI: `run`, `report`, `compare`, `leaderboard`, `benchmark`,
  `validate`.
- Rule based example agents (good, bad, expensive, empty) and a
  15 task smoke suite covering every grader.
- Seeded-fault benchmark: 28 of 28 faults caught.
- 154 unit tests, standard library only, Python 3.10 and newer.
