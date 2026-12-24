# Changelog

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
