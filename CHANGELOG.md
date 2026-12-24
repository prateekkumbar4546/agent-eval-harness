# Changelog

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
