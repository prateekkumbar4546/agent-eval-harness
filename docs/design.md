# Design notes

## Why deterministic graders first

An eval that needs a model to judge a model has two moving parts and
no ground truth. Deterministic graders cover more of agent behaviour
than they get credit for: exact answers, required terms, numeric
tolerance, tool sequences with arguments, trajectory shape, and output
contracts. What they cannot cover, tone and open ended helpfulness,
should be named as uncovered rather than scored by a judge whose own
error rate is unknown. When a judge is used anyway, its error rate
stops being unknown: calibration against gold labels measures it
before the judge is trusted with a gate, which is the subject of the
last section below.

## Why the agent cannot see the grader

`AgentInput` carries the prompt, structured input, tags, and metadata.
It has no expected field and no grader field. This is a small
structural choice with a large effect: a wrapper bug or a prompt
injection in task metadata cannot leak the answer key into the run,
because the answer key is not in the object the agent receives.

## Why contracts, and why a vacuity probe

Expected answers test one output. Contracts test a property of every
acceptable output: parts sum to the total, a field stays in range, a
list stays sorted, a forbidden string never appears. Properties catch
the failures that matter in production, where the exact expected
output is unknown by definition.

The risk with contracts is writing one that accepts everything. The
vacuity probe perturbs a passing output and requires the contract to
reject the corrupted versions. It is a cheap check with a clear
meaning: if your contract cannot tell a good output from a broken one,
its green tick is worth nothing.

## Why cost is never invented

A report that guesses prices produces confident numbers nobody can
audit. Cost here is reported by the agent, computed from a price table
the suite owner wrote down, or flagged unpriced. The flag matters:
silent zeros make an expensive agent look free.

## Why gates compare against a baseline

Absolute thresholds age badly. A pass rate floor set last quarter is
either trivial or impossible this quarter. A baseline comparison asks
the question CI actually needs answered: did this change make things
worse than the run we already accepted, in quality, cost, or latency,
and on which tasks by name.

Suite name and version must match across the comparison. Comparing
scores across different task sets produces a number that looks like a
regression signal and is not one.

## Why a seeded-fault benchmark

Graders are code, and code has bugs. The benchmark injects 50 known
faults, one per failure mode the harness claims to catch, and fails if
any slips through. It runs in CI next to the unit tests. When a new
grader or invariant is added, it should arrive with a seeded fault
that proves the new check can actually fail.

## Why intervals, and why "inconclusive" is a verdict

Threshold gates answer "did the number move more than I allowed".
They cannot answer "did anything real change", because on a small
suite one flipped task is a large percentage move. The statistical
comparison pairs the two runs task by task: Wilson intervals for each
pass rate, a paired bootstrap for the delta, and an exact McNemar
test on the flipped tasks only. The verdict stays coarse. Regression
or improvement requires the whole interval on one side of zero;
anything else is inconclusive, which is information, not a failure
of the tool. It tells the suite owner to add tasks or repeat runs
instead of arguing about a threshold. The bootstrap seed is fixed by
default so a red build reproduces locally, byte for byte.

Repeated runs get their own summary for the same reason. A task that
passes two times in three is not a pass or a fail, it is a source of
noise in every future comparison, and naming it is the first step to
fixing the task, the grader, or the agent. Each task in that summary
carries a Wilson interval for its own pass rate, and so does each
task in a pass@k summary, because a per task point estimate from a
handful of attempts is exactly where overclaiming starts: three
clean attempts look like proof until the interval says the true rate
could be under one half.

## Why pass@k and pass^k together

pass@k alone rewards retries and hides unreliability: an agent right
once in five attempts scores pass@5 of 1.0 on the observed attempts.
pass^k alone hides capability that a retry loop could legitimately
use. Reporting both, from the same attempts, with the observed cost
of those attempts attached, keeps the trade visible instead of
letting one number be quoted out of context. The estimators are the
combinatorial ones over all n attempts, and k beyond n is refused:
extrapolating pass@10 from five attempts would be exactly the kind
of confident invention the rest of the harness is built to catch.

## Why a failure taxonomy with a precedence order

Counts of failures do not prioritise work. The category mix does, but
only if a task with three problems is not counted three times in the
headline or once under whichever grader happened to run first. The
precedence order is the compromise: every applicable category is
recorded, one is primary by urgency (crash, then suite error, then
forbidden action, then budget, then shape, then behaviour, then
content), and primary counts add up to the failure total while
any-category counts preserve the secondary causes. Suite errors are
separated from agent failures for the same reason costs are never
invented: a number that blames the wrong owner gets ignored, and then
the real signal goes with it. Anything the classifier cannot place
is `unclassified` and named, because a forced bucket is a quiet lie
about a failure nobody has understood yet.

## What is deliberately missing

- Model based judging. See above.
- Model based judging is covered above. Variance is handled with
  intervals and repeated-run summaries rather than a single score,
  but no interval rescues a suite that does not resemble production.
- Provider integrations. The agent callable is the integration point.
  Wrapping a provider SDK is a few lines in user code, and keeping it
  there keeps this package dependency free and provider neutral.
- Parallel execution. Suite order is deterministic and traces are
  reproducible. Parallelism is worth adding when suites get slow, with
  ordering preserved in the report.

## Why slice verdicts use Holm correction

Comparing tag by tag is how a collapsed slice gets caught when the
headline improves. It is also how false alarms get manufactured:
enough tags tested at a 5% level and one crosses it by chance on
most runs. A gate that cries wolf gets muted, and then it catches
nothing. So the raw per-slice p-value is reported for reading, but
the verdict needs the Holm-adjusted p-value, which corrects the
family of slice tests together and holds the chance of any false
alarm across the family at the chosen level. Holm was picked over
Bonferroni because it is uniformly more powerful at the same family
error rate, and over false-discovery-rate methods because a CI gate
wants the stricter promise: no false regression verdicts across the
tags, not a tolerated share of them. It also needs no independence
assumption, and slices here are not independent, since a task with
two tags sits in two slices.

## Why a trend test over the run sequence

Every other comparison here is pairwise, and pairwise comparisons
have a blind spot shaped exactly like slow decay. A gate between
consecutive runs sees one or two tasks flip, calls it noise, and is
right about that step in isolation. Eight such steps are a third
of the suite. The ordering of the whole sequence carries evidence
no single step does, so the trend test uses the ordering: a
permutation test on the linear contrast of pass counts, where the
null is that run order means nothing and shuffling it should look
the same.

The effect size is a Theil-Sen slope rather than the linear slope
the test ranks, because the two failure shapes need separating.
Drift spread across the window moves the median pairwise slope.
One collapsed run at the end does not, and calling that a trend
would send people looking for a slow cause behind a sudden event.
Requiring both, p under the level and the robust slope agreeing in
sign, keeps the verdict for movement that is both unlikely to be
shuffling and actually spread out. The largest single step is
reported for the remaining ambiguity, a step change inside the
window, which a trend test honestly cannot tell from drift.

The run count floor is part of the same honesty. With four runs
the smallest achievable two-sided permutation p-value is 0.083, so
at a 5% level the verdict is decided before the data is read.
Refusing the input, with the arithmetic in the error, beats a
confident `no_clear_trend` that could not have come out any other
way.

## Why judge calibration gates on kappa, recall, and ECE together

A judge label that gates a release is a grader, and graders here are
measured before they are trusted. Accuracy alone cannot do that job,
because accuracy rewards agreeing with the majority class: an
always-pass judge is 90% accurate on a 90% passing gold set and stops
nothing. Cohen's kappa subtracts the agreement the label frequencies
already predict, so that judge scores 0. But kappa alone is not
enough either. It has a prevalence behaviour where a good judge on a
very skewed gold set scores a modest kappa, and it says nothing about
which class is being missed. Per class recall fills that gap, and the
failing class is the one a gate exists for, so the verdict floors the
worst class recall and requires every gold class to have enough
support to measure. A judge perfect on five failing items has not
been measured on stopping failures.

Confidence is a separate claim from the label, so it gets a separate
measurement. ECE compares stated confidence with observed accuracy in
equal width bins. A judge right 92% of the time that says 99% has
good labels and a dishonest number, and anything routing or
thresholding on that number inherits the gap, so ECE can block a
gating verdict that the labels alone would earn. The bin table ships
with the number because ECE is silent about confidence ranges the
judge never uses, and a single wide bin can average miscalibration
away.

The verdict thresholds are defaults in the open, in
`JudgeGateThresholds`, with every check listed pass or fail next to
its number. The accuracy floor applies to the Wilson lower bound
rather than the point estimate, and below a minimum gold set size the
verdict is inconclusive however clean the labels look, for the same
reason three clean runs are not proven reliability elsewhere in this
harness. Pairwise agreement between judges is reported as context and
never as evidence: two judges can agree perfectly and both be wrong
in the same direction. Gold is the arbiter, which is also the limit:
calibration measures agreement with gold, and wrong or
unrepresentative gold makes the verdict precise about the wrong
question.

## Why repeatability is measured separately from stability

Stability names flaky tasks, which is a debugging list. It does not
say whether a single run can gate a release, and that is a
measurement question with its own traps. The first trap is a flat
headline over churning tasks: half the suite flips one way, half
the other, the pass rate never moves, and every headline check
calls the system stable while no individual outcome repeats. Flip
rate and Fleiss' kappa across runs exist to catch exactly that,
kappa because raw agreement flatters a suite whose pass rate is
extreme, the same reason judge calibration does not stop at
accuracy.

The second trap is treating observed spread as the whole story.
Independent task flips already predict a floor for the single-run
pass rate spread, so observed spread is only interpretable next to
that floor: far above it, something run level is moving; below it,
flips are cancelling. Planning runs needed on the larger of the
two keeps a lucky flat headline from budgeting one run. The
variance components split serves the score version of the same
question, separating task difficulty, which is signal, from
within-task wobble, which is the noise a score gate has to clear.

The verdict follows the pattern used elsewhere here: thresholds in
the open, every check listed with its number, an inconclusive
verdict below a minimum evidence base, and a cap when only one
outcome class was ever observed. Two identical runs and four
all-pass runs both look perfect and prove little, and the verdict
says so instead of certifying them.

## Why a frontier instead of a better leaderboard

A leaderboard has to collapse quality, cost, and latency into one
order, and any fixed collapse smuggles in an exchange rate: how much
a point of score is worth, how much a millisecond costs. Those rates
belong to the deployment, not the harness. Dominance needs no
exchange rate. A run that is worse or equal on all three axes and
worse on one is the wrong pick under every exchange rate, and saying
so is a fact, not a preference. What remains on the frontier is
exactly the set where a preference is required, and the step pricing
between adjacent frontier runs states the exchange rate each step
implies, so the preference can be made with the number in view.

Three choices keep the frontier honest. Identical twins both stay,
because dropping one would invent a distinction the inputs do not
contain. Epsilon tolerances exist because single-run quality has
noise, and a dominance claim built on a gap inside that noise is the
same coin toss the repeatability analysis warns about; the tolerance
is stated in the output whenever it is used, so a reader can see
which verdicts depend on it. And the closest-to-ideal pick is
labelled relative to the field, with log scaling on cost and
latency, because an absolute version would need the exchange rates
the frontier exists to avoid. Selection under explicit constraints
is the other honest form: the budget is stated, then quality ranks
what fits inside it.

## Why sequential testing is a separate verdict, not a smaller gate

The fixed-sample comparison answers its question at one sample size,
chosen in advance. Eval work does not arrive that way. Tasks cost
money and time, so whoever runs the comparison watches results land
and wants to stop when the answer is clear. That behaviour is
rational; the statistics have to meet it where it is. Reusing the
fixed-sample p-value at every peek quietly multiplies the false
alarm rate, and forbidding peeking just means the peeking happens
without a number attached. The sequential probability ratio test
prices the peeking in: boundaries set from alpha and beta before
the first outcome, a log likelihood ratio updated per task, and a
stop the moment a boundary crosses.

The paired flip form was chosen over a two-proportion sequential
test for the same reason McNemar sits beside the bootstrap. The two
runs saw the same tasks, and that pairing is real information.
Concordant tasks cannot speak to direction, so they add nothing to
the ratio, which also makes the cost of the test legible: what
matters is how often tasks flip and which way, and the planning
numbers convert theta1 into pass rate points only through a stated
discordance rate. A theta1 quoted without that rate is a number
looking for its units.

Three choices keep the verdict honest. Direction is part of the
contract, fixed before outcomes, because a two-sided peek at a
one-sided boundary is just alpha spent twice. Truncation is named
inconclusive rather than resolved by whichever side of zero the
ratio sits on, because a cap is a budget fact, not evidence.
Accepting H0 is worded as evidence against a theta1-size effect,
never as proof of no effect, because the hypotheses are simple
against simple and everything between them is territory the test
was not asked to map. The simulations in the test suite check both
sides of that contract: error rates at their nominal values, and a
half-size effect usually missed, so the limit is measured rather
than asserted.

## Why the cache audit stratifies instead of normalising

A prefix cache hit removes prefill work, so latency and billed
input cost move with cache state as well as with the system under
test. The tempting fix is a cache-normalised latency: model
latency as uncached prefill tokens times a prefill rate plus
output tokens times a decode rate, then report what each run
would have cost cold. That estimate needs rates the caller did
not measure, and batching, queueing, and eviction make the linear
model wrong in exactly the loaded conditions where evals run. A
normalised number would look precise while resting on invented
constants, which this harness refuses elsewhere for cost.

Stratification needs no constants. Cold requests got no cache
help on either side, warm requests got it on both, so comparing
medians inside each stratum separates mix shift from speed. The
price is sample size: a stratum with two requests has a median
that means little, so the audit reports it as too small instead
of using it. And when cache telemetry is missing, the verdict is
unknown rather than comparable, for the same reason unmeasured
contamination fails the training contract: the unmeasured case
is where the failure hides.

## Why the context audit judges the worst bucket, not the average

An advertised context window is a capacity statement. The usable
window is a retrieval statement, and retrieval quality depends on
where in the prompt the evidence sits, so the two numbers differ
in a direction a single pass rate cannot show. Averaging over
depth lets a probe suite choose its own verdict by allocation:
place most needles near the edges, where models are strong, and
the headline clears any floor while the middle fails. Judging the
worst depth bucket by its interval lower bound removes the
allocation lever, because extra edge probes cannot raise a middle
cell.

The prefix rule for the effective length is the same refusal in
the length direction. Holding at 128k after failing at 64k does
not make 128k the usable window for traffic that sends 64k
prompts, and it usually means the grid, not the model, changed
between lengths. Reporting the grid as non-monotonic keeps that
visible instead of letting the longest green cell set the claim.
And a claim past the longest tested length reads unknown for the
reason unmeasured contamination fails elsewhere in this harness:
the untested region is exactly where the failure the audit exists
to catch would live.

## Why batch invariance judges output text, not only outcomes

A pass rate is a projection of the output through a grader, and
projections lose the signal this audit exists to catch. Batched
inference perturbs arithmetic, perturbed arithmetic flips near-tie
tokens, and flipped tokens rewrite answers; whether a rewrite
crosses the grader boundary is close to chance. Judging only
outcomes therefore certifies the lucky case, where a fifth of the
answers changed and the headline did not, as invariant. Hashing the
output makes divergence visible before it reaches a grader, which
is why a flat pass rate with rewritten outputs reads variant and
why an outcome-only verdict is labelled as such instead of passing
as the full claim.

The greedy guard is the same discipline as the unknown verdicts
elsewhere. At temperature above zero, flips between two runs carry
no information about batching, because the same batch twice already
flips. Reporting variant there would blame the serving stack for
sampling, and reporting invariant would be worse. Unknown, with the
reason stated, is the only honest reading, and the fix is a greedy
probe run rather than a looser tolerance.

## Why the speculative audit judges output text, not only outcomes

Speculative decoding claims exactness, not approximate quality.
Under greedy decoding a correct implementation returns the
target-only text, so divergence is a direct measurement of the
claim, while the pass rate is a projection through a grader that
most rewrites survive. Judging outcomes alone would certify the
setup whose acceptance rule is broken in a way that happens not
to cross grader boundaries on this suite, which is precisely the
failure that later shows up on traffic the suite does not cover.
Requiring output match on every item before a lossless verdict
is the same refusal as elsewhere in this harness: the unmeasured
case is where the failure hides, and a partially measured
divergence rate can be made to read anything by choosing which
items to measure.

The per-slice speedup gate exists because acceptance is a
property of the traffic, not only of the draft model. A headline
speedup over a chat-heavy suite is a statement about that mix,
and it reverses when code or math traffic grows. Reporting the
slower slice as `mixed` rather than folding it into the median
keeps the routing decision visible: send that slice around the
draft, or shorten its draft, instead of discovering the reversal
after a traffic shift. And the implied acceptance probability is
reported next to the raw rate because the two are confused
constantly in serving dashboards: accepted over proposed
understates the per-token probability by construction, and draft
length arithmetic fed the raw rate systematically undervalues
the draft.

## Why the routing audit tests slices, not only the aggregate

Expert utilisation averaged over traffic is a mixture, and a
mixture can be uniform while every component is degenerate: eight
domain slices each routed to a different single expert average to
a perfect split. That is not a contrived corner. Domain
specialisation is what routers are trained toward, so slice level
concentration is the expected direction of travel, and the only
question a balance claim has to answer is whether the
concentration stays inside the declared band. Testing shares per
layer and per slice, with one Holm correction across the family,
keeps that question answerable without letting the number of
slices manufacture false alarms. The ratio band does the other
half of the work: at production token counts every share deviates
significantly from uniform, so significance alone would convict
routers whose imbalance costs nothing. Effect size decides
whether a deviation matters, the corrected test decides whether
it is real, and the token floor decides whether the telemetry can
carry either answer.
