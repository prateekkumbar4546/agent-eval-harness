# Changelog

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
