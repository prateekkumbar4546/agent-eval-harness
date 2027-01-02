# agent-eval-harness: evals for agents that fail loudly

[![CI](https://github.com/prateekkumbar4546/agent-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/prateekkumbar4546/agent-eval-harness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

A small eval harness for agents. It runs a JSON task suite against any
callable agent, grades the answer, the tool calls, the trajectory, and
the output contract, accounts for cost and latency, and gates
regressions against a baseline run in CI.

Most agent evals I have seen fail in one of two quiet ways. The grader
is so loose that a wrong answer passes, or the score moves and nobody
can tell whether quality dropped, cost tripled, or one task started
crashing. This harness is built against both: graders are exact and
explain themselves, and a regression gate names the tasks that newly
fail and the numbers that moved.

Standard library only. No network, no keys, no build step.

## Install

This project is not on PyPI, and the `agent-eval-harness` name there
is a different project, so install from the repository:

```console
$ pip install git+https://github.com/prateekkumbar4546/agent-eval-harness.git
$ agent-eval demo
good on smoke v1: 15/15 passed (pass rate 100.0%, weighted score 1.000, cost $0.0003, p95 latency 240.0ms)
bad on smoke v1: 0/15 passed (pass rate 0.0%, weighted score 0.266, cost $0.0009, p95 latency 960.0ms)
expensive on smoke v1: 15/15 passed (pass rate 100.0%, weighted score 1.000, cost $0.0292, p95 latency 720.0ms)

Same answers as good, one hundred times the cost. A pass rate alone calls those runs equal:
good vs expensive, cost and latency gated:
gate FAILED:
- cost rose 9900.0% ($0.0003 to $0.0292), allowed 10.0%
- p95 latency rose 200.0% (240.0ms to 720.0ms), allowed 50.0%
```

The demo needs no files of your own. The 15-task smoke suite ships
inside the package, and the three example agents are rule based, not
models, with reported token counts, costs, and latencies baked into
the example code. Write the suite out and edit it into your own:

```console
$ agent-eval demo --suite-out smoke.json
$ agent-eval validate --suite smoke.json
suite smoke v1: 15 tasks, valid
$ agent-eval run --suite smoke.json --agent bad --fail-under 0.9
```

Requires Python 3.10 or newer. To work from a checkout instead, clone
the repository and use the `PYTHONPATH=src python3 -m agent_eval`
form shown below. The installed `agent-eval` command and
`python3 -m agent_eval` are the same CLI.

## Your own agent

Any callable works. It receives the task prompt, never the expected
answer, and returns a string, or an `AgentResult` when you have tool
calls, a trajectory, token counts, cost, or latency to report.
[`examples/custom_agent.py`](examples/custom_agent.py) is a complete
runnable example; swap its body for a call to your own system:

```python
from agent_eval import AgentResult, ToolCall, load_suite, run_suite

def my_agent(task):
    if "refund" in task.prompt.lower():
        return AgentResult(
            output="Refund issued for order 42.",
            tool_calls=[
                ToolCall("lookup_order", {"order_id": 42}),
                ToolCall("check_policy", {"order_id": 42}),
                ToolCall("issue_refund", {"order_id": 42}),
            ],
            trajectory=[{"name": "plan"}, {"name": "lookup_order"},
                        {"name": "check_policy"}, {"name": "issue_refund"},
                        {"name": "answer"}],
            input_tokens=120, output_tokens=40, latency_ms=180.0,
        )
    return "I do not know."

report = run_suite(my_agent, load_suite("smoke.json"),
                   agent_name="custom-example")
print(report.headline())
```

Real output from `PYTHONPATH=src python3 examples/custom_agent.py`
against the bundled smoke suite. The stub only handles the refund
task, so the other 14 failures are the point: each one names why it
failed instead of hiding behind a single score.

```text
custom-example on smoke v1: 1/15 passed (pass rate 6.7%, weighted score 0.147, cost $0.0000, p95 latency 180.0ms)
  FAIL arith-add: no number found in output
  FAIL capital-france: expected 'Paris', got 'I do not know.'
  ...
```

## Quick start

```console
$ PYTHONPATH=src python3 -m agent_eval validate --suite examples/suites/smoke.json
suite smoke v1: 15 tasks, valid

$ PYTHONPATH=src python3 -m agent_eval run --suite examples/suites/smoke.json --agent good
good on smoke v1: 15/15 passed (pass rate 100.0%, weighted score 1.000, cost $0.0003, p95 latency 240.0ms)
  [pass] arith-add: within tolerance (0 <= 0)
  [pass] refund-order: all sub-graders passed
  ...

$ PYTHONPATH=src python3 -m agent_eval run --suite examples/suites/smoke.json --agent bad
bad on smoke v1: 0/15 passed (pass rate 0.0%, weighted score 0.266, cost $0.0009, p95 latency 960.0ms)
  [FAIL] arith-add: error 1 exceeds tolerance 0
  [FAIL] refund-order: failed sub-graders: ['tool_calls', 'trajectory', 'contains']
  ...
```

The bundled `good` and `bad` agents are rule based examples, not
models. Their token counts, costs, and latencies are reported values
baked into the example code so the accounting and gates can be tried
offline. They are not measurements of any provider.

Full demo, with a cost gate and a leaderboard:

```console
$ PYTHONPATH=src python3 examples/demo.py
good on smoke v1: 15/15 passed (pass rate 100.0%, weighted score 1.000, cost $0.0003, p95 latency 240.0ms)
bad on smoke v1: 0/15 passed (pass rate 0.0%, weighted score 0.266, cost $0.0009, p95 latency 960.0ms)
expensive on smoke v1: 15/15 passed (pass rate 100.0%, weighted score 1.000, cost $0.0292, p95 latency 720.0ms)

good vs expensive, cost and latency gated:
gate FAILED:
- cost rose 9900.0% ($0.0003 to $0.0292), allowed 10.0%
- p95 latency rose 200.0% (240.0ms to 720.0ms), allowed 50.0%

quality, cost, latency frontier:
  frontier: ['good']
  bad dominated by ['good']
  expensive dominated by ['good']

sometimes on smoke v1: 5 attempts per task, 15 tasks
  mean pass rate 0.600 (solved at least once: 15, always passed: 0, never passed: 0)
  k=1: pass@1 0.600 (weighted 0.600), pass^1 0.600 (weighted 0.600)
  k=3: pass@3 1.000 (weighted 1.000), pass^3 0.100 (weighted 0.100)
  k=5: pass@5 1.000 (weighted 1.000), pass^5 0.000 (weighted 0.000)
  widest per task pass rate interval: arith-add 0.231 to 0.882 (95% Wilson, 5 attempts)
  observed cost $0.0009 for all attempts ($0.0002 per run)

sometimes agent repeatability across its attempts:
  flip rate 1.000, Fleiss kappa -0.250, pass rate std 0.548, verdict not_repeatable

why the bad agent failed, by cause:
15 failures in 15 outcomes (1 run of smoke v1, agents: bad)
  wrong_answer: 8 (53.3% of failures, weighted 47.1%, any-category 8) tasks: arith-add, arith-divide, arith-subtract, capital-france, capital-japan, date-format, reverse-word, sentiment
  contract_violation: 2 (13.3% of failures, weighted 17.6%, any-category 3) tasks: invoice-total, sort-numbers, weather-contract
  malformed_output: 2 (13.3% of failures, weighted 11.8%, any-category 2) tasks: weather-contract, weather-json
  forbidden_action: 1 (6.7% of failures, weighted 11.8%, any-category 1) tasks: refund-order
  tool_use: 1 (6.7% of failures, weighted 5.9%, any-category 2) tasks: refund-order, search-and-summarise
  missing_content: 1 (6.7% of failures, weighted 5.9%, any-category 2) tasks: explain-photosynthesis, refund-order
  trajectory: 0 (0.0% of failures, weighted 0.0%, any-category 2) tasks: refund-order, search-and-summarise
primary counts add up to the failure total; any-category counts include secondary causes

good vs bad by tag slice (Holm-adjusted verdicts):
  arithmetic: 3/3 to 0/3 (delta -1.000, Holm p = 1.0000) inconclusive
  json: 4/4 to 0/4 (delta -1.000, Holm p = 1.0000) inconclusive
  ...
  masked regressions: []

judge calibration against gold labels:
  careful: accuracy 0.920, kappa 0.840, verdict trustworthy_for_gating
  lenient: accuracy 0.500, kappa 0.000, verdict not_trustworthy

bad to good, sequential test:
  decision accept_h1 after 11 of 15 tasks (4 not examined), verdict improvement_detected

seeded faults caught: 260/260
```

Same answers, one hundred times the cost. A pass rate alone would call
those two runs equal. The gate does not. And an agent that is right
three attempts in five solves everything given three tries
(pass@3 1.000) while passing three production runs in a row only a
tenth of the time (pass^3 0.100). Capability and reliability are
different numbers; the demo prints both. So does the failure mix: the
bad agent fails everything, but mostly by answering wrongly, with one
forbidden action buried in the list. Those need different fixes, and
the taxonomy below keeps them separate. The slice lines look odd at
first: every tag fell to zero, yet no slice verdict says regression.
Nine tags of one to four tasks each cannot prove much on their own
once the nine tests are corrected together, and the slice section
below explains why the verdict refuses to pretend otherwise. The
whole-suite comparison above has no such problem: fifteen flips one
way is decisive.

## Evaluating your own agent

An agent is any callable. It receives an `AgentInput` with the prompt,
optional structured input, tags, and metadata. It never sees the
expected answer or the grader spec, so an agent cannot grade itself by
reading the answer key. Return a string for a plain answer, or an
`AgentResult` when you have tool calls, a trajectory, token counts,
cost, or latency to report.

```python
from agent_eval import AgentResult, ToolCall, load_suite, run_suite

def my_agent(task):
    # Call your own system here and report what it gives back.
    return AgentResult(
        output="Refund issued for order 42.",
        tool_calls=[
            ToolCall("lookup_order", {"order_id": 42}),
            ToolCall("check_policy", {"order_id": 42}),
            ToolCall("issue_refund", {"order_id": 42}),
        ],
        trajectory=[{"name": "plan"}, {"name": "lookup_order"},
                    {"name": "check_policy"}, {"name": "issue_refund"},
                    {"name": "answer"}],
        input_tokens=120, output_tokens=40, latency_ms=180.0,
    )

suite = load_suite("examples/suites/smoke.json")
report = run_suite(my_agent, suite, agent_name="mine",
                   trace_path="traces.jsonl")
print(report.headline())
report.save("report.json")
```

Agent exceptions fail that task and land in the trace. They do not
abort the run, because one crashing task should not hide the other
ninety-nine results.

## Task suites

Suites are JSON files. JSON parses with the standard library, diffs
cleanly in review, and keeps every grader spec explicit. Validation
reports every problem at once: duplicate ids, empty prompts, unknown
graders, unknown invariants, bad weights.

```json
{
  "name": "support",
  "version": "3",
  "defaults": {
    "prices": {"input_per_million": 0.15, "output_per_million": 0.60}
  },
  "tasks": [
    {
      "id": "refund-order",
      "prompt": "Look up order 42, check the refund policy, then refund it.",
      "tags": ["tools", "trajectory"],
      "weight": 2.0,
      "grader": {
        "type": "all",
        "graders": [
          {"type": "tool_calls", "mode": "exact",
           "forbidden": ["delete_order"],
           "sequence": [
             {"name": "lookup_order", "args": {"order_id": 42}},
             {"name": "check_policy", "args": {"order_id": 42}},
             {"name": "issue_refund", "args": {"order_id": 42}}]},
          {"type": "trajectory",
           "required_steps": ["check_policy"],
           "order": ["lookup_order", "check_policy", "issue_refund", "answer"],
           "max_steps": 6}
        ]
      }
    }
  ]
}
```

Bump the suite version when tasks change. The regression gate refuses
to compare runs from different suite versions, because a score change
across different task sets is not a regression signal, it is a
different measurement.

## Graders

| Grader | Checks | Partial credit |
|---|---|---|
| `exact` | Answer equals expected, with optional case, whitespace, and punctuation normalisation | No |
| `contains` | Required terms present, all or any | Yes, fraction found |
| `regex` | Pattern search or full match | No |
| `numeric` | First number in the answer within absolute or relative tolerance | Yes, decays with error |
| `tool_calls` | Tool sequence exact, subsequence, or set, with argument subset matching, forbidden tools, and a call budget | Yes, fraction matched |
| `trajectory` | Required, forbidden, and ordered steps, step budgets, repeats, first and last step | Yes, fraction of checks |
| `contract` | Output invariants, see below | Yes, fraction holding |
| `json` | Structural JSON equality or subset match | Subset mode only |
| `all` | Composite of sub-graders, all must pass or any may pass | Weighted mean |

Every grade carries a reason a human can act on: which term was
missing, how far the number was off, which tool was called instead.

## Contract invariants

Some outputs are wrong in ways an expected answer cannot express. An
invoice whose parts do not sum to its total is wrong whatever the
total is. A temperature of 310 degrees is wrong whatever city it
claims. The contract grader states those invariants directly:

```json
{"type": "contract", "name": "invoice conservation", "invariants": [
  {"kind": "keys_required", "keys": ["parts", "total"]},
  {"kind": "sum_equals", "field": "parts", "total_field": "total"},
  {"kind": "field_range", "field": "total", "min": 0}
]}
```

Twenty invariant kinds ship: JSON validity, types, required and
exact keys, field ranges, field types, allowed values, field patterns,
length bounds, required and forbidden substrings, sortedness,
uniqueness, sum conservation, and cost, latency, and tool budgets.
The same checks are available in Python through `Contract`, including
programmatic invariants as plain callables.

A contract that accepts everything proves nothing, so contracts can be
probed for vacuity. With `"probe_vacuity": true`, a passing output is
perturbed (keys dropped, values nulled, numbers pushed far out of
range) and the contract must reject the corrupted versions. A contract
that accepts them all fails the task and says why, instead of passing
quietly. Weak graders are the most common way evals lie.

## Cost and latency accounting

Costs come from three places, in order: a cost the agent reported, a
price table in the suite defaults applied to token counts, or nothing.
Nothing is counted as zero and flagged as unpriced in the report. The
harness never invents a price. Latency is agent reported when
available and measured wall time otherwise.

Reports carry total cost, cost per passed task, token totals, and
latency mean, p50, and p95. Cost per passed task is the number I
actually watch: a cheaper run that passes half as much is not cheaper.

## Regression gates

Save a baseline report, then gate every candidate against it:

```console
$ PYTHONPATH=src python3 -m agent_eval run --suite examples/suites/smoke.json \
    --agent good --out baseline.json
$ PYTHONPATH=src python3 -m agent_eval run --suite examples/suites/smoke.json \
    --agent bad --out candidate.json
$ PYTHONPATH=src python3 -m agent_eval compare \
    --baseline baseline.json --candidate candidate.json \
    --max-cost-increase-frac 0.10 --max-latency-increase-frac 0.20
gate FAILED:
- newly failing tasks: ['arith-add', 'arith-divide', ...]
- pass rate dropped 1.000 (1.000 to 0.000), allowed 0.000
...
```

`compare` exits 1 when the gate fails, so it drops straight into CI.
Thresholds cover pass rate drop, weighted score drop, cost increase,
p95 latency increase, newly failing tasks, and an absolute pass rate
floor. Fixed tasks are reported too, so improvements are visible, not
just regressions.

## Statistical comparison and flaky tasks

A pass rate from one run is one sample. On a 15 task suite, a single
flipped task moves the headline by almost seven points, and a gate
that treats that like losing half the suite will cry wolf until
nobody reads it. `compare --stats` puts intervals around the delta:

```console
$ PYTHONPATH=src python3 -m agent_eval compare \
    --baseline baseline.json --candidate candidate.json --stats
statistics (15 paired tasks, 95% intervals, 2000 bootstrap resamples, seed 0):
  baseline pass rate 1.000 (Wilson 0.796 to 1.000)
  candidate pass rate 0.000 (Wilson 0.000 to 0.204)
  pass rate delta -1.000 (paired bootstrap -1.000 to -1.000)
  score delta -0.759 (paired bootstrap -0.887 to -0.614)
  flips: 15 regressions, 0 improvements, 0 unchanged pass, 0 unchanged fail
  McNemar exact p = 0.0001
  verdict: regression
```

Three pieces, each answering a different question. Wilson score
intervals say how well each run's own pass rate is pinned down, and
they behave at the edges: 15 of 15 is a rate somewhere from 0.796 to
1.000, not a proven perfect agent. A paired bootstrap over tasks
(resampling tasks with replacement, keeping each task's two outcomes
together) intervals the delta itself. An exact McNemar test looks
only at the tasks that flipped, because tasks that passed or failed
in both runs carry no evidence about the direction of the change.

The verdict is coarse on purpose: `regression` or `improvement` only
when the whole bootstrap interval sits on one side of zero, and
`inconclusive` otherwise. One flipped task in forty is inconclusive,
and that is the honest answer: the suite at that size cannot tell
the runs apart, and the fix is more tasks or repeated runs, not a
louder threshold. `--fail-on-significant-regression` makes CI exit 1
on a regression verdict even when the threshold gate passes, for
teams that would rather gate on evidence than on a hand picked drop
allowance. The bootstrap is seeded, so the same reports give the
same interval locally and in CI.

Repeated runs answer the other half of the variance question: which
tasks are flaky. Run the suite a few times, save each report, and
summarise:

```console
$ PYTHONPATH=src python3 -m agent_eval stability \
    --inputs run1.json run2.json run3.json
3 repeated runs: mean pass rate 0.667 (min 0.667, max 0.667)
always pass: 1, always fail: 0, flaky: 2
flaky tasks: t1, t2
  t1: passed 2/3 (95% Wilson 0.208 to 0.939, mean score 0.667, std 0.577)
  t2: passed 1/3 (95% Wilson 0.061 to 0.792, mean score 0.333, std 0.577)
```

A flaky task in a baseline makes every later comparison noisier, so
it gets named instead of averaged away. Each task also carries a
Wilson interval for its own pass rate over the runs, because the
point estimate alone hides the evidence behind it: 2 passes in 3
runs and 66 in 100 both read as about two thirds, but the first
interval spans 0.208 to 0.939 and the second 0.563 to 0.745. Even a
clean sweep is not proof at small counts: 3 of 3 still leaves the
true rate anywhere from 0.439 to 1.000 at 95% confidence. The
confidence level is set with `--confidence` on `stability`, `sample`,
and `passk`, and a value outside (0, 1) is an error. In Python the
same pieces are `compare_statistically`, `wilson_interval`,
`mcnemar_exact_p`, and `summarise_repeated`.

## Repeatability: how much of the score is noise

`stability` names the flaky tasks. `repeatability` answers the
measurement question behind them: run the same system on the same
suite again, and how far does the headline move, how often do task
outcomes flip, and how many runs pin the mean pass rate to a stated
width? A gate threshold smaller than the run to run noise is not a
gate, it is a coin toss with a changelog.

The case that motivates it is a headline that never moves while the
tasks underneath churn. Four runs of twenty tasks, each passing
exactly half, with the passing half swapping every run:

```console
$ PYTHONPATH=src python3 -m agent_eval repeatability \
    --inputs run1.json run2.json run3.json run4.json
repeatability (4 runs, 20 tasks, 95% intervals):
  pass rates: 0.500 0.500 0.500 0.500
  mean pass rate 0.500 (between-run std 0.000, mean interval 0.500 to 0.500, normal approximation)
  flip rate 1.000 of adjacent task outcomes, pairwise discordance 0.667, Fleiss kappa -0.333
  flaky tasks: 20 of 20 (t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19)
  score variance within tasks 0.3333, between tasks 0.0000, ICC 0.000
  repeatability coefficient 1.600 (smallest score change between two runs of one task that clears noise)
  noise floor std 0.129 predicted from independent task flips, observed 0.000
  runs needed for a 95% mean interval of half width 0.020: 161
  verdict: not_repeatable
    pass: runs 4 against minimum 3
    pass: tasks 20 against minimum 10
    fail: flip rate 1.000 against maximum 0.050
    fail: Fleiss kappa -0.333 against minimum 0.800
    pass: pass rate std 0.000 against maximum 0.020
```

Five pieces, each answering a different question. Flip rate is the
share of adjacent run pairs where a task outcome changes, with
pairwise discordance over all run pairs beside it; the example
above flips every task every run under a flat headline. Fleiss'
kappa treats each run as a rater labelling every task pass or fail
and corrects agreement for what the overall pass rate predicts, so
an agent passing each task half the time at random scores near or
below zero however stable its average looks. The between-run
standard deviation of the pass rate sits next to a noise floor, the
spread predicted if tasks flip independently at their observed
rates (using the unbiased per task variance estimate, because the
plug-in rate understates it at small run counts). Observed spread
far above the floor means runs differ by more than independent
flips explain, for example a shared outage or a configuration
change between runs; observed spread below it, as in the churn
example, means flips are cancelling out in the headline. Variance
components split score variance into within-task noise and
between-task difficulty, and their ratio is the intraclass
correlation; the repeatability coefficient derived from the
within-task part is the smallest score change between two runs of
one task that clears the noise. Runs needed turns the observed
spread into a budget: the runs implied for a target interval half
width on the mean pass rate, planned on the larger of the observed
spread and the noise floor, which is why the flat headline above
still asks for 161 runs.

The verdict is coarse on purpose. `repeatable` needs every
documented threshold to clear: at least 3 runs and 10 tasks, flip
rate at most 0.05, kappa at least 0.80, and pass rate std at most
0.02, with every check listed pass or fail next to its number.
Below the run or task minimum the verdict is
`inconclusive_small_sample` however clean the runs look, because
two identical runs are also what a coin landing the same way twice
looks like. A single observed outcome class, every task passing in
every run, caps the verdict at `use_with_caution`: repeatability of
the other outcome was never measured, and kappa is 1 there by
convention, not by evidence. Middling noise is `use_with_caution`,
usable when runs are averaged and not as a single gating run;
anything worse is `not_repeatable`. Thresholds live in
`RepeatabilityThresholds`, `--min-runs`, `--max-flip-rate`, and
`--min-kappa` move them from the command line, and
`--fail-if-not-repeatable` makes CI exit 1 unless the verdict is
`repeatable`. `--json` and `--markdown` give machine readable and
pull-request forms. In Python: `summarise_repeatability`,
`fleiss_kappa`, `runs_needed`, `repeatability_markdown`.

Runs must share suite name, version, task set, and task weights.
Differing agent names earn a warning rather than an error, because
the spread then mixes system differences with noise and only the
person who saved the runs knows whether that was intended. One
limit to keep in mind: the runs are treated as independent repeats
of the same system, the noise floor assumes tasks flip
independently so correlated failures make it optimistic, and the
runs-needed estimate assumes future runs spread like the observed
ones, which a small run count estimates badly. It is a planning
number, not a promise.

## Slice comparison: the headline can hide a broken tag

An overall pass rate averages every task together, so a candidate can
hold the headline flat, or even improve it, while one slice of the
suite collapses. Ten payment tasks going from all passing to two
passing is an incident; averaged into a suite where everything else
got better, it reads as progress. `slices` compares two saved runs
tag by tag:

```console
$ PYTHONPATH=src python3 -m agent_eval slices \
    --baseline baseline.json --candidate candidate.json
slices (2 tags tested, 95% intervals, 2000 bootstrap resamples, seed 0, Holm-adjusted p-values):
  overall pass rate 0.750 to 0.800 (delta +0.050)
  payments: 10/10 to 2/10 (delta -0.800, paired bootstrap -1.000 to -0.500, McNemar p = 0.0078, Holm p = 0.0078) verdict: regression
    regressed tasks: ['pay2', 'pay3', ...]
  misc: 20/30 to 30/30 (delta +0.333, paired bootstrap +0.167 to +0.500, McNemar p = 0.0020, Holm p = 0.0039) verdict: improvement
  masked regressions: ['payments'] regressed while the overall pass rate did not drop
```

The headline improved five points and the payments slice still fell
off a cliff. That combination gets its own name, a masked
regression, because it is exactly what a headline gate waves
through. `--fail-on-slice-regression` makes CI exit 1 on any
regressed slice, masked or not.

Slicing creates its own trap. Test twenty tags at a 5% level and
one will usually look significant by chance alone, so raw per-slice
p-values would manufacture a regression alarm on most runs. Each
slice therefore carries two p-values: the exact McNemar p-value on
its flipped tasks, and a Holm-adjusted version that corrects the
whole family of slice tests together. Only the adjusted value can
earn a `regression` or `improvement` verdict. A slice that flips
6 tasks one way among nine quiet slices has a raw p of 0.031 and a
Holm p of 0.31, and its verdict stays `inconclusive`, as it should.
Holm needs no independence assumption, which matters here because a
task with two tags sits in two slices. The paired bootstrap interval
for each slice delta is reported alongside, seeded per tag so adding
another slice cannot move an existing slice's interval.

A task with no tags lands in an `(untagged)` slice, matching the
per-tag breakdown in run reports. Tags must be identical across the
two runs: a retagged task is a different measurement, so it is an
error that tells you to bump the suite version, not a silent
reshuffle. `--min-tasks` excludes tiny tags from the tested family
(they are listed as excluded, not dropped quietly), `--json` and
`--markdown` give machine readable and pull-request forms. In
Python: `compare_slices`, `holm_adjust`, `slices_markdown`.

One limit to keep in mind: the correction pays for the tags you
test, not for tags you invent after seeing where the failures are.
Slice on tags the suite already carries. A tag drawn around the
failures afterwards will look significant no matter what correction
is applied, because the selection happened outside the test.

## Trend: slow drift no single step gate can see

Pairwise gates compare two runs, and that misses the common leak:
quality drops a little every release, each step is one or two tasks
and reads as noise, no gate fires, and eight releases later a third
of the suite is gone. The evidence is not in any one step. It is in
the ordering of the whole sequence, so `trend` tests the sequence.
Pass saved runs oldest first:

```console
$ PYTHONPATH=src python3 -m agent_eval trend \
    --inputs run1.json run2.json run3.json run4.json \
             run5.json run6.json run7.json run8.json
trend (8 runs, oldest first, 40 tasks, 95% level, 2000 permutations, seed 0):
  pass rates: 0.950 0.900 0.850 0.800 0.750 0.700 0.650 0.600
  Theil-Sen slope -0.0500 pass rate points per run (-0.350 across the observed window), linear slope -0.0500, permutation p = 0.0005
  first to last -0.350; largest single step -0.050 from run 1 to run 2
  verdict: declining
  declining tasks (14): ['t30', 't31', ...]
```

Two estimators, because they answer different questions. The
Theil-Sen slope is the median of every pairwise pass rate slope
between runs, so one catastrophic run cannot manufacture a trend:
seven flat runs and one bad final run have a Theil-Sen slope of
exactly zero. The p-value is a seeded permutation test on the
linear trend contrast of the pass counts. Under no trend the run
order carries no information, so shuffling it should produce
contrasts as large as the observed one about as often as the
p-value says. The observed ordering counts as one permutation, so
the p-value never reports zero; its floor is 1 / (permutations + 1).

A `declining` or `improving` verdict needs both pieces: the
p-value under the level, and the robust slope pointing the same
way as the linear contrast. Anything else is `no_clear_trend`,
which is not a claim that quality is stable. It means this many
runs, at this noise level, cannot separate drift from shuffling.
`--fail-on-decline` makes CI exit 1 on a declining verdict.

The largest single step is reported with its position, because a
trend test cannot tell gradual drift from one step change halfway
through the window. Both deserve attention and they have different
fixes; the step size is the first clue which one happened. Tasks
whose outcomes trend down across the window are named worst first,
ranked by a per task trend score. No per task p-value is computed:
testing every task would need the same family correction the
slice comparison applies to tags.

Guardrails on the input, because a trend over the wrong sequence
is worse than none. Runs must share suite name, version, and task
set (agent names may differ; successive versions are the usual
input). When every report carries a timestamp, an out-of-order
sequence is an error, not a silently reversed trend. And the run
count must make a verdict arithmetically possible: with four runs
the smallest two-sided permutation p-value is 0.083, so at a 95%
level even a perfect monotone decline could never be called one,
and `trend` refuses the input instead of returning a verdict that
arithmetic decided before the data was looked at. The permutation
count must likewise resolve p-values below the level. `--json` and
`--markdown` give machine readable and pull-request forms, the
markdown with a Wilson interval per run. In Python:
`summarise_trend`, `trend_markdown`.

## Judge calibration: measure the grader before it gates

Deterministic graders cannot score tone or helpfulness, so open ended
quality usually ends up with a model or a human labelling outputs pass
or fail, and that label then gates releases. The judge is part of the
measurement, and an unmeasured judge is how an eval lies quietly. A
judge that passes everything scores 90% accuracy on a gold set that is
90% passing, and a gate built on it catches nothing at all. Accuracy
cannot see that. Cohen's kappa can: agreement beyond what the label
frequencies alone predict is exactly 0 for that judge, because
agreeing with the majority label is not judgement.

`judge` calibrates one or more judges against gold labels:

```console
$ PYTHONPATH=src python3 -m agent_eval judge --input labels.json
judge calibration (100 gold items, 2 judge(s), 95% Wilson intervals):
  careful: accuracy 0.920 (95% Wilson 0.850 to 0.959), kappa 0.840, macro F1 0.920, balanced accuracy 0.920
    confusion (rows gold, columns judge): fail: fail=46, pass=4; pass: fail=4, pass=46
    fail: precision 0.920, recall 0.920, F1 0.920 (support 50, predicted 50)
    pass: precision 0.920, recall 0.920, F1 0.920 (support 50, predicted 50)
    ECE 0.000 over 10 bins (1 non-empty) (mean confidence 0.920, accuracy 0.920, gap +0.000)
    verdict: trustworthy_for_gating
    ...
  lenient: accuracy 0.500 (95% Wilson 0.404 to 0.596), kappa 0.000, macro F1 0.333, balanced accuracy 0.500
    confusion (rows gold, columns judge): fail: fail=0, pass=50; pass: fail=0, pass=50
    fail: precision 0.000, recall 0.000, F1 0.000 (support 50, predicted 0)
    ...
    verdict: not_trustworthy
  pairwise kappa careful vs lenient: 0.000
  best by kappa: careful (ranked on this gold set; see its verdict before gating on it)
```

The input is a JSON file with `gold` labels and a `judges` object
mapping names to label lists, or to `{"labels": [...],
"confidences": [...]}` when the judge states a confidence per label.
Four pieces, each answering a different question. Kappa asks whether
the judge agrees with gold beyond the base rate. Per class precision,
recall, and F1 with the confusion matrix ask where it is blind: a
judge can be excellent on the common class and miss the rare one, and
the rare class is usually the one the gate exists for, so recall on
the failing class is reported by name. Expected calibration error
(ECE) asks whether stated confidence means what it claims: items are
grouped into equal width confidence bins and ECE is the count
weighted mean gap between confidence and accuracy per bin. A judge
that is right 92% of the time and says 99% has an ECE of 0.070 and
does not earn a gating verdict on the strength of its labels, because
any threshold or routing built on its confidence inherits the gap.
The same labels stated at 0.92 have an ECE of 0.000 and pass. Empty
bins contribute nothing, so the bin table ships with the number:
ECE says nothing about confidence ranges the judge never uses, and
one wide bin can hide miscalibration that ten bins expose.

The verdict is coarse on purpose, like the others here.
`trustworthy_for_gating` needs every documented threshold to clear:
at least 50 gold items, kappa at least 0.80, macro F1 at least 0.80,
the Wilson lower bound on accuracy at least 0.80 (the interval, not
the point estimate, so a small gold set must be cleaner than a large
one), at least two gold classes with at least 10 items in the
thinnest class, worst class recall at least 0.70, and ECE at most
0.05 when confidences were supplied. Every verdict lists each check
as pass or fail with its number, and the thresholds live in
`JudgeGateThresholds` where a team can move them instead of arguing
with a hidden constant. Below 50 gold items the verdict is
`inconclusive_small_sample` however clean the labels look: 12 of 12
perfect still leaves true accuracy anywhere above 0.758 at 95%
confidence, and the per class numbers behind it are thinner still.
A middling judge (kappa at least 0.60, accuracy at least 0.80, no
gross miscalibration) is `use_with_caution`, useful with a human in
the loop and not as the only gate. Anything else is
`not_trustworthy`. `--fail-if-untrustworthy` makes CI exit 1 when any
judge in the file is not trustworthy for gating, `--json` and
`--markdown` give machine readable and pull-request forms, and
`--min-items`, `--min-kappa`, and `--max-ece` move the thresholds
from the command line.

Two traps get named rather than averaged away. A gold set with a
single class, or five items of the failing class, cannot certify a
judge: perfect labels there earn `use_with_caution` with a warning to
oversample the thin class instead of lowering the bar. And pairwise
kappa between judges is reported as context, never as evidence: two
always-pass judges agree with each other perfectly (pairwise kappa
1.0) and neither is trustworthy, because agreement between judges is
not agreement with reality. Gold is the arbiter. In Python:
`calibrate_judge`, `calibrate_judges`, `cohens_kappa`,
`expected_calibration_error`, `judge_markdown`.

One limit to keep in mind: calibration measures agreement with gold,
nothing more. Gold labels that are wrong, or a gold set that does not
resemble the traffic the judge will gate, produce a precise verdict
about the wrong question. Ranking several judges on the same gold set
and picking the winner is also a selection effect, so the ranking
orders candidates and the winner's own verdict is what certifies it,
or does not.

## pass@k and pass^k: capability is not reliability

Repeated runs also answer the two questions a single pass rate
cannot. If the agent gets k attempts and any success counts, how
often does it solve the task? That is pass@k. If it runs k times in
production and every run must pass, how often does it hold up? That
is pass^k. An agent that passes a task once in five attempts has
pass@5 of 1.0 on the observed attempts and pass^2 of 0.0. Both are
true, and quoting only the first is how a lucky sample gets sold as
a reliable system.

```console
$ PYTHONPATH=src python3 -m agent_eval sample \
    --suite examples/suites/smoke.json --agent good \
    --attempts 5 --k 1 3 5
good on smoke v1: 5 attempts per task, 15 tasks
  mean pass rate 1.000 (solved at least once: 15, always passed: 15, never passed: 0)
  k=1: pass@1 1.000 (weighted 1.000), pass^1 1.000 (weighted 1.000)
  k=3: pass@3 1.000 (weighted 1.000), pass^3 1.000 (weighted 1.000)
  k=5: pass@5 1.000 (weighted 1.000), pass^5 1.000 (weighted 1.000)
  widest per task pass rate interval: arith-add 0.566 to 1.000 (95% Wilson, 5 attempts)
  observed cost $0.0015 for all attempts ($0.0003 per run)
```

With n attempts at a task and c passes, the estimators are the
standard combinatorial ones, pass@k = 1 - C(n-c, k) / C(n, k) and
pass^k = C(c, k) / C(n, k), averaged over tasks (plain and weighted
by task weight). They use every attempt instead of splitting n
attempts into disjoint groups of k and discarding the remainder,
and they are computed as a product of fractions so large n cannot
overflow. A task that never passed earns no pass@k credit for being
retried in the estimator, and k larger than n is an error, never an
extrapolation: five attempts say nothing direct about pass@10.

The summary always carries the observed cost of all attempts behind
the estimate, plus cost per task solved at least once, because a
pass@5 bought with five attempts is a different product decision
than a pass@1. It also names the widest per task pass rate interval,
the least pinned down task: pass@k and pass^k are point estimates
from n attempts, and a task that passed all 5 attempts has pass^5 of
1.0 on the observed attempts while its pass rate interval still
starts at 0.566. Every task's interval is in the JSON as
`pass_rate_ci`. In Python: `run_sampling` runs the attempts and
returns every attempt report with the summary, `summarise_sampling`
works from saved reports (the `passk` command does the same from
files), and `pass_at_k` / `pass_pow_k` are the per task estimators.
Attempts are treated as independent draws at a fixed per task pass
probability; if your attempts share state, retries change the
prompt, or the agent learns between attempts, say so next to the
number, because the estimator assumes they do not.

## Failure taxonomy: why tasks failed

A pass rate says a run got worse. It does not say what to fix. Ten
failures that are all forbidden tool calls are a safety problem; ten
that are all missing terms are a prompt problem; ten that are all
crashes are an infrastructure problem. Averaged into one number they
look identical, so every failed outcome is classified by cause:

```console
$ PYTHONPATH=src python3 -m agent_eval run --suite examples/suites/smoke.json \
    --agent bad --out bad.json
$ PYTHONPATH=src python3 -m agent_eval failures --inputs bad.json
15 failures in 15 outcomes (1 run of smoke v1, agents: bad)
  wrong_answer: 8 (53.3% of failures, weighted 47.1%, any-category 8) tasks: arith-add, ...
  malformed_output: 2 (13.3% of failures, weighted 11.8%, any-category 2) tasks: weather-contract, weather-json
  ...
  forbidden_action: 1 (6.7% of failures, weighted 11.8%, any-category 1) tasks: refund-order
primary counts add up to the failure total; any-category counts include secondary causes
```

Eleven categories, in precedence order: `agent_error` (the agent
raised), `spec_error` (the suite or grader spec is broken, which is
not the agent's fault and should not be counted against it),
`forbidden_action`, `budget_exceeded` (cost, latency, tool, or step
budgets), `malformed_output`, `tool_use`, `trajectory`,
`contract_violation`, `missing_content`, `wrong_answer`, and
`unclassified` for anything that matches none of them, named rather
than forced into a bucket.

A failure can carry several categories. The refund task above misses
required content, uses the wrong tool sequence, skips trajectory
steps, and calls a forbidden tool. One category is primary, chosen by
the precedence above so the most urgent cause wins: primary counts
add up to the failure total, while any-category counts show every
cause that occurred. Shares are reported both plain and weighted by
task weight, because one heavy task failing is not one light task
failing. Classification reads the structured grade details the
graders record (failed sub-graders, broken invariants, forbidden
tools used), recursing into composite graders, so a forbidden tool
buried inside an `all` grader still surfaces as a forbidden action
instead of a generic composite failure.

`failures` takes several saved runs of the same suite version, from
different agents or repeated attempts, and refuses to mix suite
versions. `--json` and `--markdown` give machine readable and
pull-request-ready forms. In Python: `classify_failure` for one
outcome, `summarise_failures` for the mix, `failures_markdown` for
the table.

## Reports, traces, leaderboards

- `run --out report.json` saves the full report: summary, per tag and
  per grader breakdowns, and every task outcome with its reason.
- `run --traces traces.jsonl` writes one JSON object per task: prompt,
  output, tool calls, trajectory, grade, cost, latency, error. Grep
  friendly, and easy to feed into later analysis.
- `report --input report.json` prints a markdown report.
- `leaderboard --inputs a.json b.json c.json` ranks runs by weighted
  score, then pass rate, then cost, as a markdown table that renders
  in pull requests.
- `pareto --inputs a.json b.json c.json` places runs on the quality,
  cost, and latency frontier: dominated runs named with what beats
  them, frontier steps priced, selection under budget constraints.
- `sprt --baseline a.json --candidate b.json` replays a sequential
  probability ratio test over the pair in task order: where the
  flips would have decided, and how many tasks an early stop saves.
- `stability --inputs a.json b.json c.json` summarises repeated runs
  and names flaky tasks. `compare --stats` adds intervals and a
  verdict to a gate comparison.
- `sample --attempts 5 --k 1 3 5` runs a suite repeatedly and reports
  pass@k and pass^k with the observed cost of all attempts.
- `slices --baseline a.json --candidate b.json` compares runs tag by
  tag with Holm-adjusted verdicts and names masked regressions.
- `trend --inputs a.json b.json c.json d.json e.json` tests the
  ordering of a run sequence, oldest first, for slow drift no
  pairwise gate can see.
- `judge --input labels.json` calibrates judges against gold labels:
  kappa, per class precision and recall, ECE, and a gating verdict.
- `repeatability --inputs a.json b.json c.json` measures run to run
  noise: flip rate, Fleiss kappa across runs, variance components,
  and the runs needed for a target interval width.
  `passk --inputs a.json b.json c.json` computes the same summary
  from saved repeated runs.

## Pareto frontier: quality, cost, and latency together

A leaderboard ranks by one number and hides the trade. The run at the
top may cost fifty times the runner-up for two points of score, and a
cheaper, slightly weaker run may be the right production choice. The
opposite error is just as common: paying more for a run that is worse
on every axis at once. `pareto` compares saved runs of the same suite
on three objectives together: quality (weighted score by default,
`--quality pass_rate` or `mean_score`), total cost, and latency (p95
by default, `--latency p50` or `mean`). A run dominates another when
it is at least as good on all three and strictly better on at least
one. The frontier is what nothing dominates; everything on it is a
real trade, and everything off it is peeled into layers by repeated
non-dominated sorting, so depth says how far from defensible a run
sits. Identical twins dominate neither each other nor themselves:
both stay, because the numbers given cannot separate them.

```console
$ PYTHONPATH=src python3 examples/pareto.py
Pareto frontier on support v3 (10 tasks, 5 runs, quality = weighted_score, latency = p95)
  frontier, cheapest first:
    budget: quality 0.700, cost $0.1000, latency 300.0ms
    balanced: quality 0.850, cost $0.4000, latency 350.0ms
    swift: quality 0.800, cost $0.6000, latency 120.0ms
    premium: quality 0.920, cost $1.6000, latency 500.0ms
  dominated (never the right pick on these three numbers):
    bloated: quality 0.880, cost $2.0000, latency 900.0ms, layer 2, dominated by premium
  frontier steps, cheapest first:
    budget to balanced: quality +0.150, cost $+0.3000, 4.00x the cost, latency +50.0ms, $0.0200 per +0.01 quality
    balanced to swift: quality -0.050, cost $+0.2000, 1.50x the cost, latency -230.0ms
    swift to premium: quality +0.120, cost $+1.0000, 2.67x the cost, latency +380.0ms, $0.0833 per +0.01 quality
  best quality: premium; cheapest: budget; fastest: swift; closest to ideal within this field: balanced

under $0.50 and 400ms: ['balanced', 'budget']
```

The five reports in that example are constructed with round reported
numbers so the arithmetic checks by hand; they are not measurements
of any system. In real use the inputs are saved reports:
`pareto --inputs a.json b.json c.json`, with `--json` and `--markdown`
forms. Frontier steps are priced as they are: a step that buys speed
instead of quality (balanced to swift above) shows its deltas and no
quality ratio, rather than hiding behind one. Selection under
constraints (`--max-cost-usd`, `--max-latency-ms`, `--min-quality`)
filters first and ranks second, so a budget question gets a budget
answer. `--require-frontier NAME` exits 1 when the named run is
dominated, which is the CI form of "never ship a run something else
beats everywhere".

Small differences can be declared ties instead of verdicts:
`--quality-epsilon` in score points, `--cost-epsilon-frac` and
`--latency-epsilon-frac` as fractions. With tolerances set, a run can
dominate while being a little worse on one axis, provided it is
clearly better on another, and a difference inside a tolerance never
decides dominance on its own. The summary names the tolerances
whenever they are nonzero, because they are a judgement about what
differences matter. Suite name, version, task set, and task weights
must match across runs, run names must be unique, and unpriced tasks
earn a warning: that cost is a floor, not a total, so the frontier
place may flatter the run. In Python: `summarise_pareto`,
`pareto_markdown`, and `select` on the summary for constraint
questions. The closest-to-ideal pick normalises each objective across
the compared runs (log scale for cost and latency when every value is
positive, because ratios are how those axes are felt), so it is
relative to the field supplied and moves when the field does.

## Sequential testing: stop when the flips have decided

The statistical comparison above assumes the sample size was fixed
before the data arrived. Real comparisons peek. Tasks cost money, so
the natural move is to watch results land and stop as soon as the
candidate looks clearly better or clearly worse. Checking a
fixed-sample p-value after every task and stopping at the first one
under 0.05 breaks the 0.05: in the seeded simulation in the test
suite, that habit false-alarms about 19 percent of the time under no
effect, not 5. The quieter failure is running all 500 tasks to
confirm what was obvious at task 120.

The sequential probability ratio test (SPRT) is built for peeking.
It tracks a log likelihood ratio as evidence arrives and stops when
the ratio crosses a boundary set in advance from the error rates
you accept: alpha, the chance of declaring an effect that is not
there, and beta, the chance of missing one of the stated size.
Checking after every task is the design, and the error rates
survive it.

The paired form runs on flips, like McNemar. A task both runs pass
or both fail says nothing about direction. A task that flips does.
Let theta be the probability a flipped task flips in the direction
of interest. The test pits theta = 0.5 (flips are a fair coin)
against theta = theta1, default 0.65. Each flip for the direction
adds log(1.3), about 0.262, to the ratio; each flip against adds
log(0.7), about -0.357; concordant tasks add nothing. Accept H1 at
+2.773 and H0 at -1.558 for the default alpha 0.05 and beta 0.20,
so eleven straight fixes decide alone, ten do not, and five
straight breaks accept H0.

```console
$ PYTHONPATH=src python3 examples/sprt.py
SPRT plan (improvement, theta1 0.650, alpha 0.050, beta 0.200):
  accept H1 at log likelihood ratio >= +2.773, accept H0 at <= -1.558
  each flip for H1 adds +0.262, each flip against adds -0.357, concordant tasks add nothing
  a pure streak decides alone at 11 flips for H1 or 5 against
  expected flipped tasks to a decision: 28.5 under H0, 41.7 under H1 (Wald approximation; a fixed-sample test at the same error rates needs about 67)
  at discordance rate 0.400 that is about 71 tasks under H0 and 104 under H1, and theta1 implies a pass rate delta of +0.120 in the improvement direction
theta1 for a 0.12 delta at that discordance: 0.650

sequential test (improvement, theta1 0.650, alpha 0.050, beta 0.200): examined 59 of 120 tasks in order
  flips: 18 candidate-only passes, 5 baseline-only passes, 36 concordant (concordant tasks carry no directional evidence)
  log likelihood ratio +2.939, boundaries -1.558 to +2.773
  decision: accept H1, improvement detected (flips favour the improvement direction at theta1 0.650 over a fair coin, alpha 0.050)
  stopped early: 61 tasks not examined; run live in this order, they need not run at all
```

The example reports are constructed in a repeating block (four both
pass, two both fail, three fixed, one broken) so the arithmetic
checks by hand; they are not measurements. On saved runs the same
test is `sprt --baseline base.json --candidate cand.json`, with
`--direction regression` for a regression hunt and
`--fail-on-accept-h1` as the CI gate form. Outcomes past the
stopping point are not read into the result. In Python, `PairedSPRT`
takes one outcome pair at a time so a live run can stop itself,
`sprt_paired` replays saved reports, `plan_sprt` gives boundaries
and expected sample sizes before any data, and `theta1_for_delta`
converts a pass rate delta at an expected discordance rate into a
theta1. The conversion matters: theta1 is stated in flip terms, and
what it means in pass rate points is the discordance rate times
(2 * theta1 - 1), so 0.65 is six points when a fifth of tasks flip
and twelve when two fifths do.

Seeded simulations in the test suite check the contract end to end:
at theta = 0.5 the false alarm rate stays at the nominal alpha, at
theta = 0.65 power meets the nominal 1 - beta, and the average
decision takes materially fewer flipped tasks than the 67 a
fixed-sample test needs at the same error rates. They also check
the stated limit: a half-size effect, theta 0.575 against a theta1
of 0.65, is usually missed. That is the contract working as signed.
Detecting a smaller effect means choosing a smaller theta1 before
the run and paying the larger sample it implies, not loosening the
boundary after a disappointing stop.

Three guardrails carry the honesty. Direction, theta1, alpha, and
beta are fixed before outcomes are seen; choosing the direction
after seeing which way flips lean voids alpha. Task order should
represent the suite, shuffled or interleaved by tag, because an
early stop measures the prefix and a suite ordered by difficulty
front-loads one kind of task. And a cap (`--max-tasks`) that hits
without a boundary crossing is `inconclusive`, with nominal error
rates demoted to approximations, rather than a verdict the cap
manufactured. Accepting H0 is likewise evidence against an effect
of theta1 size, never proof of no effect. The test counts flips
unweighted, so non-uniform task weights earn a warning and the
weighted question stays with `compare --stats`.

## Suite hygiene: audit the eval before it audits the agent

A pass rate is only as honest as the suite behind it. `audit` looks
for the quiet ways a suite corrupts its own score before any agent
runs: duplicate tasks that count one question twice, the same prompt
graded against two different expected answers (a deterministic agent
cannot pass both), near-duplicate prompts that measure one skill
several times, expected answers already sitting in the prompt, and
one task carrying so much weight that the weighted score is mostly
that task. Contradictions and leaks are errors and exit 1;
duplicates, near duplicates, and weight concentration are warnings,
because each is sometimes deliberate and always worth naming. The
report also gives effective tasks, 1 over the sum of squared weight
shares, so a 15-task suite whose weights concentrate reads as the
smaller suite it behaves like.

```console
$ PYTHONPATH=src python3 -m agent_eval audit --suite examples/suites/smoke.json
# Suite hygiene: smoke v1

15 tasks, effective tasks 13.76 after weight concentration, 0 errors, 1 warnings.

- [warning] same_prompt_different_grader (weather-json, weather-contract): same prompt graded two different ways; deliberate multi-grader coverage still counts one prompt twice
```

That warning is real and stays: the smoke suite grades one weather
prompt with a JSON grader and a contract grader on purpose, and the
audit names the double count instead of hiding it. Two false alarms
are designed out and stated: a classification prompt that lists its
label options ("positive or negative") names the answer without
giving it away, and expected answers under four characters appear in
prompts by accident too often to call a leak. Near-duplicate
detection is token-set similarity, not meaning, so paraphrases with
different vocabulary slip past; the threshold is a flag
(`--near-threshold`), and `--strict` exits 1 on warnings too.

## Training run contracts: which checkpoint may ship

A training run produces a row of checkpoints and one headline
number each. Picking the best headline is how four known failures
ship. The data mixture drifted from the designed run. Eval data
leaked into training data and the headline rose for the wrong
reason. Fine-tuning improved the target task and quietly damaged
capabilities the base model had. Post-training reward climbed
while held-out quality stalled, because the policy found what the
reward model rewards. `evaluate_training_run` states those checks
as a contract over caller measurements, per checkpoint across
pre-training, fine-tuning, and post-training stages, and selects
the best eligible checkpoint by primary score. Eligible means
every check passed; a higher headline does not rescue a failed
check, and the report names why each higher-scoring or later
checkpoint was passed over.

```python
from agent_eval import CheckpointEval, evaluate_training_run

summary = evaluate_training_run(
    checkpoints,
    target_mixture={"web": 0.6, "code": 0.25, "math": 0.15},
    baseline_scores={"primary": 0.50, "reasoning": 0.70,
                     "coding": 0.65},
)
print(summary.verdict, summary.selected)
for reason in summary.reasons:
    print("-", reason)
```

The checks, with defaults meant as starting points to set from
the run's own risk tolerance before seeing which checkpoint wins:

- **Mixture drift.** Total variation distance between designed
  and actual source shares (`mixture_drift`), failing above 0.05.
  A source that appears or vanishes counts in full.
- **Contamination.** Measured eval overlap in training data,
  failing above 0.01. Unmeasured overlap fails as unknown, not
  zero, unless the contract explicitly relaxes that.
- **Forgetting.** Every baseline capability except the primary
  must stay within 0.03 of its baseline score. An unscored
  capability fails as unknown. Without baseline scores the check
  cannot run and the summary warns instead of staying silent.
- **Reward divergence.** Since the first checkpoint reporting
  both, reward may not outrun held-out quality by more than 0.10.
  Reporting one without the other fails.
- **KL from reference.** Post-training checkpoints must report KL
  divergence from the reference policy, failing above 0.5 nats by
  default.

Selection ties go to the earlier checkpoint: the same primary
score for less training and less drift. When nothing is eligible
the verdict is `hold` with every failure listed, never a quiet
pick of the least bad. `training_markdown` renders the table for
a pull request, and `examples/training.py` works five constructed
checkpoints where the highest primary score is reward hacking and
the last checkpoint forgot reasoning, so an earlier checkpoint
ships. Inputs are caller measurements on a common 0 to 1 scale.
Nothing here trains a model, reads a corpus, or measures overlap;
a contamination number nobody measured stays unknown, which is
the point of failing on it.

## Prefix cache audit: when a latency win is only a warmer cache

Inference servers reuse the key-value cache for a shared prompt
prefix. The second run over the same suite, or the candidate
evaluated after the baseline warmed the cache, skips most of
prefill: time to first token falls, latency falls, and where
cached input tokens are billed at a discount, cost falls too.
None of that says the candidate is faster or cheaper. It says the
cache was warm. The reverse buries real improvements just as
quietly. `compare_cache_runs` makes cache state a measured input
to the comparison instead of a hidden variable.

Each request is a `RequestCacheRecord`: prompt tokens, cached
prefix tokens as reported by the provider or server (`None` when
nobody reported them), and latency, with optional time to first
token. `summarise_cache_run` reports the token-weighted hit
rate, uncached prefill tokens, cold and warm request counts,
latency split by cold and warm strata, and, when both cached and
uncached input prices are supplied, billed input cost next to
the cold-equivalent cost the same prompts would have paid with
an empty cache. Prices are never invented: without both, the
cost fields are `None`, not zero.

```python
from agent_eval import RequestCacheRecord, compare_cache_runs

audit = compare_cache_runs(
    "baseline", baseline_records,
    "candidate", candidate_records,
    uncached_input_per_million=3.0,
    cached_input_per_million=0.3,
)
print(audit.verdict)
for reason in audit.reasons:
    print("-", reason)
```

Three verdicts:

- **`contaminated`.** The token-weighted hit rate shifted past
  the limit (default 0.10) in the direction that explains the
  headline latency move, and the cold stratum, where neither run
  got cache help, does not confirm it. Also contaminated when
  the headline direction reverses inside both the cold and warm
  strata: the mix shifted, not the speed. Rerun with matched
  cache state, or compare cold requests only.
- **`unknown`.** Too many requests lack cache telemetry
  (default above 5 percent), or a run reported none at all. An
  unreported hit rate is not a zero hit rate, and the audit
  refuses to call the comparison clean on missing data.
- **`comparable`.** Hit rates matched, or the shift ran against
  the headline, or the cold stratum confirms the headline at a
  similar size despite the shift. The reasons say which checks
  ran, so a clean verdict is an audit trail, not a shrug.

Stratification is deliberate. A cache-normalised latency estimate
would need a prefill rate, a decode rate, and batching assumptions
the caller did not measure. Cold against cold and warm against
warm needs none of that. A stratum with too few requests
(default under 3 a side) is reported as too small rather than
summarised into a median that settles nothing. A request counts
as warm when at least half its prompt came from cache; all
thresholds live in `CacheAuditThresholds` and are meant to be set
before looking at which run won. `cache_audit_markdown` renders
the table for a pull request, and `examples/cache_audit.py`
works a candidate that looks 56 percent faster overall while
running slower inside both strata, plus a matched-cache win the
audit lets through. Inputs are caller measurements; nothing here
runs a model or infers cache state from latency.

## Effective context audit: the advertised window is not the usable one

A model card states a context window. That number says what fits,
not what the model can use. Retrieval probes that place the needed
evidence at different depths inside the prompt show the same shape
again and again: evidence near the start or the end is found,
evidence in the middle is missed, and the miss rate grows with
prompt length. One pass rate at the advertised length averages
that shape away, and an edge-heavy probe suite hides it entirely:
300 passing edge probes and a collapsing middle still headline
near 90 percent. `audit_context_claim` stratifies by depth before
it believes a window.

Each probe is a `ContextProbe`: prompt length in tokens, evidence
depth as a fraction of the prompt (0 at the start, 1 at the end),
and whether the answer was right. Probes are caller measurements
from whatever retrieval suite the caller ran; nothing here runs a
model or places a needle. `summarise_context_probes` buckets them
by length and depth bucket (five by default) and reports every
cell with a Wilson interval.

```python
from agent_eval import ContextProbe, audit_context_claim

audit = audit_context_claim("candidate", probes, claimed_tokens=128000)
print(audit.verdict, audit.effective_context_tokens)
for reason in audit.reasons:
    print("-", reason)
```

A length **holds** only when the lower bound of every depth bucket
clears the pass rate floor (0.80 by default). It **fails** when
some bucket upper bound is already below the floor, which is
definitive even if another bucket was never probed. Anything else
is **unknown**: a bucket under the probe minimum, a bucket nobody
probed, or an interval straddling the floor. A thin middle cell
that happened to pass is not evidence the middle works. The
effective context length is the largest tested length such that
every tested length up to it holds; a longer length holding after
a shorter one failed is reported as non-monotonic, not averaged
into a claim, because traffic at the shorter length still has to
work.

The claim verdict follows: **supported** when a tested length at
or past the claim holds and nothing up to it failed or went
unjudged, **overstated** when a tested length at or below the
claim fails, and **unknown** when the claim runs past the longest
tested length, since shorter lengths holding does not establish a
longer window, or when the deciding cells are too thin to judge.
The summary also reports the middle penalty, edge pass rate minus
interior pass rate averaged over lengths where every bucket was
judged, so the position effect is a number next to the verdict
rather than a vibe. `context_audit_markdown` renders the grid
for a pull request, and `examples/context_audit.py` works a
candidate advertised at 128k whose middle bucket falls to 11 of
25 at that length (effective length 64k, verdict overstated) next
to a candidate tested only to 64k claiming 128k (verdict unknown).
Numbers there are constructed; nothing ran a model.

Sample size is part of the audit. At a 0.80 floor and 95 percent
confidence, even a perfect cell needs 16 probes before its Wilson
lower bound clears the floor, so a five bucket grid at one length
needs at least 80 probes before holds is reachable at all.
`probes_needed_for_floor` states that number before the inference
budget is spent, not after.

## Batch invariance audit: a score at batch 1 is a claim about batch 1

An eval usually runs one request at a time. Production serving
batches: continuous batching packs unrelated requests together,
kernels reduce in an order that depends on the batch shape, and
padding or chunked prefill changes the arithmetic, so a greedy
decode that was deterministic alone can pick a different token when
a near tie rounds the other way. One different token early in a long
answer is a different answer. Repeatability cannot see this, because
it repeats the same conditions; here the condition itself changes
and everything else is held fixed. `audit_batch_claim` pairs the
same task across batch sizes under greedy decoding before a score
is trusted at a batch size it was never measured at.

Each probe is a `BatchProbe`: task, batch size, pass or fail, an
optional hash of the output text, and the decoding temperature.
Probes are caller measurements from whatever serving stack the caller
ran; nothing here runs a model or batches a request.
`summarise_batch_invariance` pairs every tested size against the
smallest one and reports two things per size: outcome flips, split
into pass to fail and fail to pass with an exact McNemar p-value so
symmetric numerical noise reads differently from the batch quietly
making the model worse, and output divergence, how often the text
itself changed where hashes were recorded. The second number is the
one a pass rate hides: a flat headline with a fifth of the outputs
rewritten is not invariance, it is luck that the rewrites landed on
the same side of the grader.

```python
from agent_eval import BatchProbe, audit_batch_claim

audit = audit_batch_claim("candidate", probes, claimed_max_batch=32)
print(audit.verdict, audit.invariant_up_to)
for reason in audit.reasons:
    print("-", reason)
```

A size reads **invariant** only when the upper Wilson bound on the
flip rate clears the tolerance (0.02 by default) and, where hashes
cover enough pairs, the divergence bound clears its tolerance (0.05
by default). With no hashes at all the verdict is labelled outcome
only, because the text was never checked. A size reads **variant**
when a lower bound already exceeds a tolerance, which is definitive
even on a thin pairing. Anything else is **unknown**: too few pairs,
coverage under 90 percent of reference tasks, an interval straddling
the tolerance, hashes recorded for a selected subset, or sampled
decoding, where flips are expected and blaming the batch would be a
category error. The invariant ceiling is the largest tested size
such that every tested size up to it is invariant; a larger size
holding after a smaller one failed is reported as non-monotonic.
The claim verdict follows the context audit pattern: **supported**
when a tested size at or past the claim is invariant and nothing up
to it was variant or unjudged, **overstated** when a size at or
below the claim is variant, and **unknown** when the claim runs
past the largest size tested, since extrapolation is refused.
`batch_invariance_markdown` renders the grid for a pull request,
and `examples/batch_invariance.py` works a candidate whose pass
rate never moves off 0.800 while batch 32 flips 24 of 240 outcomes
in both directions and rewrites 48 outputs (invariant up to batch
8, claim of 32 overstated). Numbers there are constructed; nothing
ran a model.

Sample size is part of the audit. Ruling out a flip rate above 0.02
at 95 percent confidence takes 189 pairs even with zero flips, so a
50 task suite cannot certify invariance at that tolerance however
clean it looks, and zero flips in 30 pairs still allows a flip rate
near 0.11. `pairs_needed_for_tolerance` states the number before
the inference budget is spent.

## Judge bias audit: the winner should not follow the slot

Judge calibration measures agreement with gold. A pairwise judge can
agree with gold on average and still measure the presentation
instead of the answers: pick whichever answer is shown first, or
whichever is longer. Both failure modes are well documented in
pairwise evaluation, and a headline accuracy number sees neither,
because the ranking a single-order harness produces inherits
whatever order it happened to present.

`audit_judge_bias` takes pairs judged twice, once with A first and
once with B first, winners recorded in identity terms, plus each
answer length and the gold winner where available. Position is the
swap flip rate with a Wilson interval: biased when the lower bound
exceeds the tolerance (0.05 by default), clean only when the upper
bound clears it, unknown in between, so thirty clean pairs prove
nothing. Flips split by direction, first-slot followers against
second-slot followers with an exact binomial p-value, and tie
transitions count separately from decisive reversals. Verbosity is
judged on errors, not on the longer-wins rate, because longer
answers may genuinely be better: on length-skewed pairs (ratio 1.25
by default) where the judge gave a consensus verdict, gold errors
toward the longer answer are weighed against errors toward the
shorter. A share whose lower bound clears one half reads biased;
without gold the longer-wins rate is reported as unattributed and
the verdict scope says position only.

```python
from agent_eval import PairwiseJudgement, audit_judge_bias

summary = audit_judge_bias("candidate-judge", judgements)
print(summary.verdict, summary.scope, summary.flip_rate)
for reason in summary.reasons:
    print("-", reason)
```

`examples/judge_bias.py` works three constructed judges over 200
pairs: one flips 40 of 200 under swap, all following the first slot
(biased, flip rate 0.200, interval [0.150, 0.261]); one never flips
but 40 of its 45 gold errors on length-skewed pairs favour the
longer answer (biased, error share 0.889, interval [0.765, 0.952]);
one is steady with symmetric errors (no bias detected). Numbers
there are constructed; nothing ran a judge. Ruling out a flip rate
above 0.05 at 95 percent confidence takes 73 pairs even with zero
flips, and `pairs_needed_for_bias_tolerance` states that floor
before the double-judging budget is spent. `judge_bias_markdown`
renders the audit for a pull request.

## Contamination audit: the score should survive a paraphrase

A benchmark score means one thing if the model can solve the
problem and another if it has seen the problem. Overlap checks need
the training corpus, which an outside evaluator rarely has.
Behaviour leaves a cheaper trace: keep the underlying problem,
change the surface. Paraphrase the wording, swap the named
entities, change the numbers, reorder the options. A model that
learned the task should survive the change; a model that memorised
the item often does not, because the answer was attached to the
surface it saw.

`audit_contamination` takes items run once as written and once
perturbed, pass or fail on both, plus which perturbation was
applied. The headline is the paired gap, original pass rate minus
perturbed pass rate, with a Newcombe interval for a paired
difference. Pairing matters: the same item sits on both sides, so
an unpaired interval overstates the uncertainty and can hide a real
gap. Discordant items split by direction with an exact McNemar
p-value, and per-perturbation gaps ship next to the headline so a
loss concentrated in one perturbation reads as what it is, which
may be that the perturbation made items harder.

The verdicts are weaker than the word contamination on purpose.
`memorization_signal` when the gap interval lower bound exceeds
the tolerance (0.05 by default), `no_signal_detected` only when
the upper bound clears it on at least 100 items spread over at
least two perturbation types, `unknown` in between. Thirty
concordant items prove nothing, one perturbation type can never
clear a model, and heavy two-way churn netting to zero reads
unknown rather than clean. A gap is evidence, not proof, and no
signal never proves a clean training set: contamination that
taught the underlying skill leaves no gap to find.

```python
from agent_eval import PerturbedProbe, audit_contamination

summary = audit_contamination("candidate-model", probes)
print(summary.verdict, summary.gap, summary.gap_interval)
for reason in summary.reasons:
    print("-", reason)
```

`examples/contamination_audit.py` works three constructed models
over 200 items: one drops from 0.900 verbatim to 0.625 perturbed
(memorization signal, gap 0.275, interval [0.205, 0.344]), one
churns 50 items each way and nets to zero (unknown, interval
[-0.097, 0.097]), one is steady (no signal detected). Numbers
there are constructed; nothing ran a model. Ruling out a gap above
0.05 at 95 percent confidence takes 73 items even when every item
passes both ways, and `pairs_needed_for_gap_tolerance` states that
floor before the perturbation budget is spent.
`contamination_markdown` renders the audit for a pull request.

## Quantization audit: quality paid for speed, priced

A quantized checkpoint is usually sold on a speedup and a size,
with quality waved through as roughly unchanged. Roughly hides
three failure shapes: the headline pass rate holds while one slice
collapses, because quantization error is not spread evenly over
tasks; the pass rate holds while outputs churn under exact-format
parsers; and the benefit is imaginary, a smaller file that runs no
faster on the target hardware.

`audit_quantization` takes items paired across the reference and
quantized checkpoints: pass or fail on both, a slice label,
per-item latencies on the same hardware and serving settings, and
optionally output match and the two checkpoint sizes. Quality is a
paired drop with a Newcombe interval, judged on the headline and
inside every slice separately, so an arithmetic collapse cannot be
averaged away by steady chat items and a slice too thin to judge
blocks an acceptable verdict. Benefit is a gate, not a footnote:
acceptable requires a proven median speedup with the quantized
side faster on a clear majority of items, or a proven size saving.
Neither, and the verdict is `no_benefit` however clean quality
looks, because the checkpoint carries quantization risk for no
return. `degraded` when a drop, headline or slice, or the output
flip rate is proven past tolerance; `unknown` in between, so thirty
clean pairs prove nothing.

```python
from agent_eval import QuantizedProbe, audit_quantization

summary = audit_quantization(
    "fp16-reference", "int8-candidate", probes,
    reference_bytes=16_000_000_000, quantized_bytes=8_000_000_000)
print(summary.verdict, summary.drop, summary.median_speedup)
for reason in summary.reasons:
    print("-", reason)
```

`examples/quantization_audit.py` works three constructed
checkpoints: one twice as fast and half the size with quality
intact over 600 items (acceptable, drop interval [-0.017, 0.017]),
one faster still whose arithmetic slice drops 0.300 while the
headline drop reads 0.062 (degraded), and one with quality intact
that is neither faster nor meaningfully smaller (no benefit).
Numbers there are constructed; nothing ran or quantized a model.
Ruling out a quality drop above 0.02 at 95 percent confidence
takes 189 items even when every item passes on both checkpoints,
and `pairs_needed_for_drop_tolerance` states that floor before the
eval budget is spent. `quantization_markdown` renders the audit
for a pull request.

## Speculative decoding audit: lossless and faster, both proven

Speculative decoding makes a stronger claim than most serving
optimisations: a draft model proposes tokens, the target verifies
them, and the acceptance rule preserves the target distribution,
so the speedup is meant to be free. In exact arithmetic with a
correct implementation it is. Serving stacks are neither. A wrong
acceptance ratio, a bonus token dropped or duplicated, draft
key-value state that survives a rejection it should have rolled
back, or a tree attention mask that lets a draft token attend to
a sibling all break the claim quietly, and the pass rate is the
last place it shows, because most rewritten outputs still pass
the grader.

`audit_speculative` judges the claim itself on greedy runs, where
the speculative output should match target-only output item for
item. Divergence rate is the primary signal, with a Wilson
interval against a 0.01 tolerance, and output match must be
measured on every item before a lossless verdict is possible:
unmeasured divergence is where a broken acceptance rule hides, so
it reads `unknown`, never clean. The paired quality drop is
judged on the headline and inside every slice, and speed is a
gate, not a corollary of acceptance: a draft accepted often can
still lose once draft cost and rejected tokens are paid for, and
acceptance is rarely even across traffic, so a slice proven
slower under speculation returns `mixed` however good the
headline speedup looks. That slice should be routed around the
draft, and averaging it away hides the routing decision.

```python
from agent_eval import SpeculativeProbe, audit_speculative

summary = audit_speculative("target-only", "draft-4", probes)
print(summary.verdict, summary.divergence_rate,
      summary.acceptance_rate, summary.median_speedup)
for reason in summary.reasons:
    print("-", reason)
```

One number here is routinely misread. Accepted over proposed is
not the per-token acceptance probability, because a draft
truncates at its first rejection: at draft length four and a
per-token probability of 0.75, the raw rate reads about 0.51.
The summary reports the implied per-token probability solved
from accepted tokens per verification step, and the planning
helpers take that probability. `expected_tokens_per_step` is the
textbook expectation under independent acceptance, and
`best_draft_length` prices draft length against the cost of a
draft step relative to a target step; sometimes the honest
answer is zero, do not speculate. Ruling out a divergence rate
above 0.01 at 95 percent confidence takes 381 items even when
every output matches, and
`pairs_needed_for_divergence_tolerance` states that floor before
the eval budget is spent.

`examples/speculative_audit.py` works three constructed setups:
one matching target-only on every item at 1.82x median speedup
(lossless and faster, divergence interval [0.000, 0.006]), one
faster still with an identical pass rate whose outputs diverge
on 8 percent of items (diverged), and one whose headline speedup
is built on chat traffic while its code slice accepts 0.200 of
draft tokens and runs slower than target-only (mixed). Numbers
there are constructed; nothing ran a model or drafted a token.
`speculative_markdown` renders the audit for a pull request. The
audit covers the greedy claim only: under sampling, speculative
decoding preserves a distribution rather than a text, and that
needs the distributional test in the next section.

## Speculative sampling audit: the distribution is the claim

Greedy decoding gives the audit above an exact text to compare.
Sampling removes that crutch and replaces it with a stronger
promise: the emitted token distribution equals the target
distribution at the declared temperature and top-p, exactly, by
rejection sampling. A draft token drawn from the draft law `q`
is accepted with probability `min(1, p(x) / q(x))`, and on
rejection the token is redrawn from the residual
`norm(max(0, p - q))`. Break any part of that and nothing
crashes: outputs still read well, pass rates barely move, and
the server quietly serves a different distribution than the one
configured. Text comparison cannot see it, because two correct
sampled runs differ too.

`audit_sampling_equivalence` judges the claim on constructed
scenarios where the target and draft distributions are known
exactly, as a conjunction: empirical total variation distance
from the emitted counts to the target inside a declared
tolerance (default 0.02) with chi-square support before a gap
convicts, observed acceptance against the theoretical rate
`sum(min(p, q))` that the two distributions predict, no emitted
token where the target assigns zero probability, and exactly one
bonus token per fully accepted step. Unreported bonus telemetry
reads `unknown`, never equivalent, because a dropped bonus
token leaves the distribution exact while returning the
speedup. When the counts are distorted, counterfactual emitted
laws (the draft served as target, a wrong residual redraw, a
tempered target, a top-p truncated target) are scored against
the counts and the closest is named as the suspected fault.

```python
from agent_eval import (
    SamplingScenario, audit_sampling_equivalence,
    simulate_speculative_sampling)

scenarios = [...]  # target and draft laws per position
observations = [
    simulate_speculative_sampling(scenario, 20000, seed=1 + i)
    for i, scenario in enumerate(scenarios)]
summary = audit_sampling_equivalence("draft-4", observations)
print(summary.verdict, summary.worst_tv_distance)
```

`simulate_speculative_sampling` is the seeded-fault engine, a
reference rejection sampler plus eight named faults, and
`examples/speculative_sampling.py` runs all of them over peaked,
flat, and tail-heavy eight-token scenarios at 20,000 seeded
steps each. The correct rule reads equivalent at worst total
variation 0.0086. Accepting every draft token reads distorted
at 0.2051, accepting half of would-be rejections at 0.1040,
redrawing rejections from the draft at 0.1654 and from the
target at 0.1268, verifying at the wrong temperature at
0.1205, and an undeclared top-p truncation at 0.0709, each
attributed to the right counterfactual. The missing and
duplicated bonus faults keep the worst distance at the correct
rule's 0.0086 and still read distorted on the bonus count,
which is the point of checking it. Numbers are from the
reference sampler over constructed distributions; nothing ran a
model or measured a serving stack. One honest limit shows up
at small samples: the correct rule at 500 tokens per scenario
sits 0.0740 from the target on noise alone, so the audit reads
`unknown` there rather than convicting, and
`trials_needed_for_tv_tolerance` puts the planning floor at
roughly 7,800 to 10,800 tokens for these targets at a 0.02
tolerance. Acceptance telemetry must count a single draft
position, and counts pooled across positions of real
generations are correlated through context, so the chi-square
value gates constructed probes and only diagnoses elsewhere.
`sampling_equivalence_markdown` renders the audit.

## Gradient norm audit: stable training, proven from the log

A training run is usually declared stable from a loss curve that
looks smooth at the logging interval and a final checkpoint that
scores well. Both can hide the event that matters. A gradient
norm spike is a step where one batch, a bad shard, or a loss
scale failure dominates the update; the loss may recover, in
which case the run paid steps relearning what the spike damaged,
or settle higher, in which case every later checkpoint is built
on the damage. A fixed threshold on the raw norm cannot judge
this, because healthy norms differ by orders of magnitude across
models and drift as the learning rate decays.

`audit_gradient_norms` judges each logged step against its own
recent past: a step spikes when its pre-clip norm reaches five
times the median norm of the trailing 200 logged steps, with the
first 50 steps unjudged while the baseline forms, so warmup
transients are not flagged. Consecutive spike steps form one
episode, and each episode is judged on what followed: whether
the norm returned near baseline inside 50 logged steps, and
whether the median loss after stayed elevated against the median
before. A spike whose loss never heals is `diverged`, with a
timestamp. The spike rate over judged steps carries a Wilson
interval against a 0.01 tolerance, because one unlucky batch and
a run that spikes as a habit are different findings, and eighty
clean logged steps read `unknown`, not stable: ruling out a
spike rate above 0.01 takes 381 judged steps even with no spikes
at all, which `steps_needed_for_spike_rate` states up front.

```python
from agent_eval import GradientStep, audit_gradient_norms

steps = [GradientStep(step, grad_norm, loss, clipped)
         for step, grad_norm, loss, clipped in training_log]
summary = audit_gradient_norms("pretrain-run", steps,
                               clip_norm=1.0)
print(summary.verdict, summary.spike_rate, len(summary.episodes))
for reason in summary.reasons:
    print("-", reason)
```

Clipping is priced separately from detection. Detection uses
the pre-clip norm, because that is the optimisation event;
severity uses the effective peak after clipping when the clip
threshold is supplied, so a 50x spike clipped to 1.2x baseline
never reached the weights and does not convict the run, while
the same spike unclipped, or with its clipping state unlogged,
does or cannot be cleared. Telemetry that contradicts the clip
threshold is refused. The clipped share of the whole run is
gated too: a run clipped on half its steps is not running the
learning rate schedule it declares. Two quiet failures round it
out: a long run of exactly zero norms is frozen training, not
stability, and a slow explosion raises its own trailing baseline
so no step spikes, which is why the late to early median norm
ratio is gated as well.

`examples/gradient_audit.py` works three constructed logs: one
steady (stable, spike rate interval [0.0000, 0.0040] over 950
judged steps), one taking an 8x spike at step 500 whose loss
settles 30 percent higher (diverged), and one that never spikes
but is clipped on half its steps (unstable). Numbers there are
constructed; nothing trained a model. `gradient_markdown`
renders the audit for a pull request. The audit sees logged
steps only, so a spike between logging intervals is invisible,
and a data phase boundary inside a recovery window can look
like damage; audit phase segments separately.

## Checkpoint resume audit: resumed means continued

A resumed training run is usually declared equivalent to the run
that never stopped because the weights loaded and the loss curve
looks continuous. Weights are the easy part. The state that
decides the next update is mostly invisible: Adam momentum and
variance buffers, the optimiser step count bias correction
divides by, the scheduler position, the generator state behind
dropout and shuffling, the data cursor inside the epoch, and the
gradient scaler scale. Each has a standard silent failure.
Weights loaded with a fresh optimiser zero the buffers and reset
bias correction, so the first resumed steps are far larger than
the schedule intends. A scheduler rebuilt from the config
restarts warmup. A reseeded generator repeats dropout masks and
shuffle order. A data loader restarted at the epoch boundary
replays or skips batches, quietly changing how many times each
example trained. A scaler reset to its initial scale invites the
overflow it had already learned to avoid. And a config edited
between checkpoint and resume, a learning rate, weight decay, or
warmup length changed in a file nobody diffed, makes the resumed
run a different run still reporting the old step count.

`audit_resume` compares the checkpoint metadata as saved with
the state captured immediately after restore, before any further
optimiser step. Equivalence is a conjunction, not a score: step
position, weights and EMA hashes, optimiser buffers and step
count, scheduler position and current learning rate, generator
state, data position, scaler scale, and config must all match.
Buffer counts alone do not clear the optimiser, because buffers
present but zeroed pass a count check and still reset the
update, so buffer norms are compared where reported. State that
was not measured reads `unknown`, never equivalent, because an
unlogged buffer is exactly where a silent reset hides. The
checkpoint itself is cross-checked too: a data cursor that
disagrees with the step count, or a scheduler position past the
batches consumed, fails even when the resume restored it
faithfully.

```python
from agent_eval import CheckpointState, ResumeConfig, audit_resume

config = ResumeConfig(learning_rate=3e-4, weight_decay=0.1,
                      warmup_steps=500, total_steps=20000,
                      batch_size=64, accumulation_steps=2,
                      optimizer="adamw", mixed_precision=True)
checkpoint = CheckpointState(step=5250, epoch=10, data_cursor=500,
                             config=config, ...)
resumed = CheckpointState(step=5250, epoch=10, data_cursor=500,
                          config=resume_config, ...)
summary = audit_resume("pretrain-run", checkpoint, resumed)
print(summary.verdict, summary.drifted_fields)
for check in summary.checks:
    print(check.name, check.status, check.detail)
```

A config change declared up front through `declared_changes`
is reported as declared rather than silent, and still breaks
equivalence, because a branch from a checkpoint is not the
uninterrupted run however honest the branch is. Unknown
declared field names are refused, since a mistyped declaration
that declares nothing is the failure the audit exists to catch.
`config_drift` exposes the field level comparison on its own,
and `resume_markdown` renders the audit for a pull request.

`examples/resume_audit.py` works three constructed resumes from
one checkpoint at step 5250: a clean restore (equivalent), the
weights loaded with a fresh optimiser (not equivalent, buffers
and step count reset), and a restore under an edited config
with the cursor rewound (not equivalent, 500 batches replay at
an undeclared learning rate). Numbers there are constructed;
nothing trained a model or read a checkpoint file. The audit
judges caller telemetry, so a hash or count recorded wrong
audits wrong, and buffer norms are a summary two different
tensors can share. The cursor arithmetic assumes a checkpoint
on an optimiser step boundary with fixed accumulation and
batches per epoch.

## Gradient all-reduce audit: the world size changed throughput, not the objective

A data parallel step is usually declared equivalent to the
single device step because every rank finished and the loss
went down. The equivalence lives in one arithmetic identity
nobody checks: the reduced gradient on every rank must equal
the mean of the per sample gradients over the whole global
batch. Averaging rank means instead of weighting by samples
silently upweights examples on ranks that saw fewer of them,
which happens whenever sequence packing, variable batch sizes,
or a short final shard make the shards uneven, and the run
then optimises a different objective than the one in the
config. Summing instead of averaging scales the effective
learning rate by the world size. A rank dropped from the
collective, or counted twice through a retry, shifts the
gradient toward or away from one shard. A silently zero rank,
from a leaked no-sync context or a padding shard, dilutes the
update. And ranks that disagree after the collective take
different optimiser steps and drift apart while every log line
still says step complete.

`audit_allreduce` recomputes the reduction from per rank
telemetry: samples contributed, the local mean gradient over
those samples for a probe tensor or flattened probe slice, and
the reduced gradient each rank actually handed to the
optimiser. Equivalence is a conjunction: rank coverage exact,
local gradients finite, no silently zero contributing rank,
every rank holding the same reduced gradient, that gradient
matching the declared reduction recomputed from the local
gradients, and the declared reduction itself weighting every
sample equally, because a faithfully implemented rank mean
over uneven shards is still not the global mean. Unrecorded
reduced gradients read `unknown`, never equivalent.

When the reported gradient does not match the declared
reduction, the audit attributes the fault by counterfactual:
it recomputes the reductions a buggy implementation plausibly
ran instead (the other modes, one rank dropped, one rank
zeroed but still counted in the denominator, one rank counted
twice) and names the one the reported gradient actually
matches. `compute_reduction` and `weight_distortion` expose
the arithmetic on their own: distortion is the heaviest to
lightest per sample weight, 1.0 when every sample counts
equally. The companion `audit_sharding` covers the partition
side in the style of ZeRO and fully sharded data parallel:
every expected tensor assigned to exactly one owner rank
inside the world, parameter counts per rank balanced within a
declared ratio, since the heaviest rank sets the memory
ceiling and the gather time for everyone. Without the
expected tensor list, coverage reads `unknown`.

```python
from agent_eval import RankGradient, audit_allreduce

rows = [
    RankGradient(rank=0, samples=100,
                 local_gradient=(1.0, 2.0),
                 reduced_gradient=(2.0, 0.5)),
    RankGradient(rank=1, samples=50,
                 local_gradient=(3.0, -1.0),
                 reduced_gradient=(2.0, 0.5)),
]
summary = audit_allreduce("pretrain-run", rows, world_size=2)
print(summary.verdict, summary.suspected_fault)
# not_equivalent rank_mean: the small shard's samples counted
# twice as hard as the large shard's
```

`examples/allreduce_audit.py` works three constructed steps
over uneven shards (a correct weighted mean, a rank mean, a
dropped rank) plus a balanced partition. Numbers there are
constructed; nothing ran a collective or trained a model. The
audit judges caller telemetry for one step and one probe
gradient, so a local gradient recorded after clipping or
scaling was folded in audits as a different reduction than the
one that ran, and a fault touching only tensors outside the
probe is invisible, so probes should rotate across parameter
groups. Sample counts must use the unit the loss normalises
by, examples or tokens, or the weighting check judges the
wrong objective.

## Mixture of experts routing audit: balanced is a claim, not a log line

A sparse mixture of experts model advertises capacity cheaply:
many experts, a router that sends each token to a few of them,
and a load balancing loss that is supposed to keep the work
spread. The failure mode is quiet. The router collapses onto a
handful of experts, the rest go dead and stop learning, the hot
experts overflow their capacity and tokens are dropped, and the
training loss still goes down, because the surviving experts are
the ones doing all the work. A single utilisation number averaged
over layers and traffic hides every part of that: one collapsed
layer, one domain slice routed to a single expert, one hot window
averaged away by the quiet windows around it.

`audit_moe_routing` judges the claim from caller telemetry: per
layer and traffic slice, tokens routed, the top-k selections that
landed on each expert, selections dropped at capacity, and
optionally summed router probability mass and per expert
capacity. The accounting must close first: selections landed plus
selections dropped equals tokens times top-k, and telemetry that
does not add up reads `unknown`, never balanced. Shares are then
tested per layer and per slice. An expert is flagged only when
its share sits outside a declared ratio band around its expected
share (uniform by default, or a declared `expected_shares`) and
the deviation survives Holm correction across every expert,
layer, and slice tested, so a huge token count cannot convict a
trivial wobble and a family of tests cannot manufacture a false
alarm. Dead experts beyond a declared allowance, an effective
expert count (the exponential of the share entropy) below a
fraction of the roster, a Switch style load balancing loss above
its bound when gate mass is reported, and a dropped selection
rate above its bound each fail the claim on their own. Thin
evidence reads `unknown`: too few tokens in a layer or slice, or
capacity declared with dropped selections unreported.
`tokens_needed_for_share_tolerance` states the planning number
before the routing budget is spent.

```python
from agent_eval import RoutingWindow, audit_moe_routing

rows = [RoutingWindow(
    layer="layer-4", tokens=8000,
    assignments=(5200, 900, 700, 450, 300, 200, 150, 100),
    dropped=0)]
summary = audit_moe_routing("run", rows)
print(summary.verdict)
# imbalanced: expert 0 took share 0.650 against expected 0.125,
# effective experts 3.47 of 8
```

`examples/moe_audit.py` works constructed telemetry over eight
experts: a balanced router (effective experts 8.00 of 8, share
ratios 0.98 to 1.02) reads `balanced`; the collapsed router
above reads `imbalanced`; a router whose aggregate is perfectly
uniform while every domain slice goes to a single expert also
reads `imbalanced`, which is the case an aggregate utilisation
dashboard certifies; the same balanced shape on 400 tokens reads
`unknown`; and uniform dispatch dropping 4.76 percent of
selections at capacity reads `imbalanced` on the dropped rate
alone. Counts there are constructed; nothing ran a model or a
router. The audit judges whether work spread as claimed, not
whether the right expert got the token: balanced routing can
still route badly. A router designed to specialise by domain
will read imbalanced on a domain slice unless the caller declares
the expected shares or looser ratios, because uniform is the
claim being tested. Selections from one token under top-k above
1, and tokens inside one sequence, are correlated, so intervals
read narrower than independent draws would deserve.

## Loss reduction audit: the denominator is part of the objective

Fine-tuning code rarely argues about the per token loss. It argues,
usually by accident, about the reduction. Dividing the summed token
loss by the number of supervised tokens weights every token equally.
Averaging per sequence means first weights every sequence equally,
so a token in a short completion carries many times the gradient of
a token in a long one. Averaging microbatch means during gradient
accumulation weights a microbatch with few supervised tokens the
same as a full one. Dividing by padded length keeps the relative
token weights and quietly shrinks the gradient scale. None of these
is wrong in isolation. Each one optimises a different objective,
and the failure is claiming one objective while the denominator
implements another, which matters most when sequence length
correlates with the slice that matters.

`audit_loss_reduction` judges the claim from caller batches: per
sequence supervised token counts and summed token losses, grouped
into microbatches so accumulation stays visible, plus optional
padded counts and the reduced loss the run actually logged. Weights
are exact rationals. For a declared objective (`token` or
`sequence`) and an implemented policy (`token_mean`,
`sequence_mean`, `microbatch_mean`, `padded_token_mean`, or
`sequence_sum_mean`) the audit computes the exact per token and per
sequence weight of every sequence, the total variation distance
between the implemented and ideal sequence weight distributions,
the ratio between the most and least weighted tokens relative to
the objective, the gradient scale (total token weight, 1 for a
normalised reduction), and the weight share each slice receives
against the share the objective promises it. A reported loss is
recomputed under every known policy and matched by name: a number
matching a different policy than the one claimed reads `biased`
however clean the claimed weights look, and a number matching no
known policy reads `unknown`. Thin evidence also reads `unknown`:
too few sequences, every sequence the same supervised length where
the policies coincide, or a padded policy without padded counts.

```python
from agent_eval import LossBatch, LossSequence, audit_loss_reduction

rows = [LossBatch("micro-0", tuple(
    LossSequence(f"s{i}", length, length * 2.0)
    for i, length in enumerate([8, 256] * 8)))]
summary = audit_loss_reduction("run", rows, policy="sequence_mean")
print(summary.verdict)
# biased: short slice weight share far above its token share,
# most weighted token at 32 times the least weighted one
```

`examples/loss_reduction_audit.py` works seeded constructed
batches, 32 sequences split between short (8 to 16 supervised
tokens) and long (128 to 256): token mean reads `unbiased` for a
token objective at skew 0.0000; sequence mean reads `biased` for
that objective at skew 0.4458 with the short slice taking weight
share 0.5000 against an ideal 0.0542, a ratio of 9.23, and reads
`unbiased` for a declared sequence objective, because equal weight
per example is a legitimate claim when it is the claim; equal
microbatch averaging over uneven microbatches reads `biased` at
skew 0.6267; padded token mean reads `biased` on gradient scale
0.3965 alone with zero skew; a reported loss matching sequence
mean under a token mean claim reads `biased`; and equal lengths
and a three sequence window both read `unknown`, stated plainly.
Lengths and losses there are constructed; nothing trained a model.
The audit judges weighting against the declared objective, not
whether that objective suits the task, and it sees one accumulation
window, not a length grouped sampler skewing which lengths share a
step over time.

## Logprob mismatch audit: the ratio is only as honest as its logprobs

In RL post-training the rollout engine samples completions and logs a
per token log probability for each sampled token. The trainer then
recomputes log probabilities for the same tokens under its own copy of
the policy, and the policy gradient ratio is built from the gap. When
the engines agree, the gap is numeric noise. When they disagree,
because of a stale weight sync, a sampler temperature or top-p the
trainer does not assume, or a differently batched inference stack, the
ratio stops being the ratio the algorithm thinks it is: tokens clip
that should not, stale behaviour data trains as if current, and the
loss still falls.

`audit_logprob_mismatch` judges the claim from caller supplied paired
logprobs. Each `RolloutSequence` carries the rollout logprobs, the
trainer recomputed logprobs for the same tokens in the same order,
the policy version and step that produced the rollout, and the
temperature and top-p actually sampled with; the audit call carries
the trainer version, step, and assumed sampling config. Per token,
delta is trainer minus rollout logprob, so `exp(delta)` is the
importance ratio. The audit reports mean, mean absolute, p95 absolute,
and maximum absolute delta, two sampled token KL estimates (k1, the
mean of `-delta`, and k3, the mean of `exp(delta) - 1 - delta`, never
negative per token), the clipping fraction outside the ratio band
`[1 - epsilon, 1 + epsilon]` split above and below the band, and
sequence level drift: summed delta, mean absolute delta, and the
share of sequences past the drift bound, with the worst sequences
named. A version mismatch, a step lag past the bound, or a
temperature or top-p disagreement fails the claim however small the
logprob gap looks. Thin evidence and missing version, step, or
sampling config on either side read `unknown`, because freshness that
is not recorded cannot be proven from logprobs.

```python
from agent_eval import RolloutSequence, audit_logprob_mismatch

rows = [RolloutSequence(
    f"seq-{i}", (-2.0,) * 64, (-2.15,) * 64,
    policy_version="policy-v42", policy_step=420,
    temperature=1.0, top_p=0.95) for i in range(32)]
summary = audit_logprob_mismatch(
    "run", rows, trainer_policy_version="policy-v42",
    trainer_policy_step=420, assumed_temperature=1.0,
    assumed_top_p=0.95)
print(summary.verdict)
# mismatched: signed mean delta -0.1500, a systematic shift rather
# than symmetric numeric noise
```

`examples/logprob_mismatch_audit.py` works seeded constructed
batches of 32 sequences and 64 tokens each. Clean engines with small
numeric noise read `aligned` at mean absolute delta 0.0063, p95
0.0155, mean k3 KL estimate 0.000031, and clipping fraction 0.0000. A
planted systematic shift of 0.15 nats reads `mismatched` at observed
mean absolute delta 0.1398 and k3 0.010825 with every sequence
drifted; a heavy tail with 8 percent of tokens off by 0.6 reads
`mismatched` at clipping fraction 0.0742; half the sequences shifted
up and half down reads `mismatched` even though the signed mean
cancels; agreeing logprobs on a stale policy version, at the wrong
temperature, or at the wrong top-p each read `mismatched` on
provenance alone; and three sequences and unrecorded provenance both
read `unknown`. Logprobs there are constructed; nothing ran a model
or trained one. The audit sees sampled token logprobs only, so the KL
numbers are estimates on sampled tokens, not full vocabulary
divergences, it cannot say which engine is right when they disagree,
and temperature and top-p are compared as recorded config rather
than inferred, because sampled logprobs do not identify the sampler
settings that produced them.

## Sequence packing audit: packed is not the same as isolated

Packing concatenates several documents into one training sequence so
no compute is wasted on padding. It matches training on the documents
separately only when three isolations hold at every boundary inside
the pack: attention must not cross it (a varlen kernel enforces this
from `cu_seqlens`, some stacks from restarted `position_ids`),
position ids must restart at zero for each document, and the first
token of each document after the first must be masked out of the
labels, because the shifted loss otherwise predicts it from the last
token of the previous document. Each failure is quiet: a packer that
never restarts positions, emits `cu_seqlens` for the whole pack, or
copies labels straight from input ids still produces a falling loss
and a full batch.

`audit_packing` judges the claim from caller supplied packs. Each
`PackedSequence` carries per token `document_ids` (`-1` for padding),
`position_ids`, and `labels` (`-100` masked), plus optional
`token_ids` and `cu_seqlens`. The caller declares how attention
isolation is enforced, `attention_mode="cu_seqlens"`,
`"position_ids"`, or `"both"`; with no mode declared, or the recorded
artifact missing, clean packs read `unknown`, because document ids
alone do not prove what attention did. Position errors, boundary
label leaks, label and token mismatches (the signature of labels
shifted against the inputs), interleaved document segments, merged
or extra `cu_seqlens` boundaries, missing end or beginning of
sequence tokens where claimed, and padding that is not a masked
suffix each read `leaky`. Padding fraction is reported and gated
only when the caller claims a fill bound. Thin evidence reads
`unknown`: too few packs, or too few document boundaries inside
them, since packs holding one document each test no isolation at
all. A proven leak reads `leaky` at any sample size; the floors only
gate a clean verdict.

```python
from agent_eval import PackedSequence, audit_packing

rows = [PackedSequence(
    f"pack-{i}", (0,) * 50 + (1,) * 70,
    tuple(range(50)) + tuple(range(70)),
    tuple([7] * 50 + [-100] + [9] * 69),
    cu_seqlens=(0, 120)) for i in range(16)]
summary = audit_packing("run", rows, attention_mode="cu_seqlens")
print(summary.verdict)
# leaky: cu_seqlens merges all 16 document boundaries, so attention
# crosses them however clean positions and labels look
```

`examples/packing_audit.py` works seeded constructed packs of 16
sequences and four documents each, 48 boundaries per batch. Clean
packs read `isolated`, and so do clean packs with a prompt mask and
a padded suffix at padding fraction 0.0284, because both are training
choices, not leaks. Positions that never restart read `leaky` at
3,069 of 4,111 document tokens carrying the wrong position, largest
offset error 230; boundary labels left supervised read `leaky` at 48
of 48 document starts; `cu_seqlens` spanning the whole pack reads
`leaky` at 48 merged boundaries; an interleaved document tail reads
`leaky` at 16 reappearing segments; documents missing their end of
sequence token read `leaky` at 64 of 64; labels shifted against the
inputs read `leaky` with every boundary label exposed. One document
per pack, an undeclared attention mode, and three packs each read
`unknown`. The packs are constructed; nothing tokenised text or
trained a model. The audit checks the recorded artifacts, not the
kernel: correct `cu_seqlens` that the attention kernel ignores still
leak, and only a forward pass comparison catches that. It also
cannot tell whether a document was truncated to fit the pack or
whether document ids were assigned correctly upstream.

## Paged KV audit: shared cache is a claim about every table

Paged attention stores each request key-value cache in fixed size
physical blocks named by a per request block table. Sharing a prompt
prefix means several tables name the same physical blocks,
copy-on-write protects a shared block one request wants to extend,
reference counts decide when a block returns to the free list, and
the free list plus the tables must account for the whole pool. Each
piece fails quietly: a block freed while another request still names
it gets handed to a new request that overwrites it, a shared block
left writable is appended to in place under every reader, and a
reference count that drifts up leaks capacity while one that drifts
down frees live cache. Answers get worse or the pool starves, and
nothing raises.

`audit_paged_kv` judges the claim from a caller supplied snapshot.
Each `BlockTable` carries a request id, a token count, physical
`block_ids` in logical order, and optionally a content hash and a
writable flag per logical block. Table length must match the token
count at the declared block size; a block named twice in one table,
a shared or full block marked writable, one physical block carrying
two content hashes, reference counts that disagree with the tables,
a free list that overlaps the tables or repeats a block, and pool
blocks in neither place each read `unsound`. With
`claim_prefix_sharing`, one content hash on full blocks must resolve
to one physical block, so a prefix copied per request breaks the
claim it was sold under; without the claim it is only reported.
Internal fragmentation is reported and gated only when the caller
claims a bound. Thin evidence reads `unknown`: too few requests,
sharing claimed but too few shared blocks observed, or a missing
artifact the claim needs, from block size and pool size to reference
counts, the free list, and full block hashes. A proven fault reads
`unsound` at any sample size; the floors only gate a clean verdict.

```python
from agent_eval import BlockTable, audit_paged_kv

rows = [BlockTable(f"request-{i}", 200, tuple(range(12)) + (12 + i,),
                   content_hashes=tuple(f"prefix-{j}" for j in range(12)) + (None,),
                   writable=(False,) * 12 + (True,)) for i in range(32)]
summary = audit_paged_kv(
    "run", rows, block_size=16, total_blocks=108,
    free_block_ids=list(range(44, 108)),
    refcounts={**{b: 32 for b in range(12)},
               **{12 + i: 1 for i in range(32)}},
    require_sharing=True, claim_prefix_sharing=True)
print(summary.verdict)
# sound: 12 shared prefix blocks, 44 distinct blocks, counts and
# pool accounting match the tables
```

`examples/paged_kv_audit.py` works seeded constructed snapshots of
32 requests sharing a twelve block prefix at block size 16. The
clean snapshot reads `sound` at 242 distinct blocks, pool
utilisation 0.7908, and internal fragmentation 0.0290, and so does
the same traffic with no sharing when none is claimed. A shared
prefix left writable reads `unsound` at 384 writable shared
references; a shared block reference count drifted from 32 to 1
reads `unsound` with largest error 31; a live block on the free
list, ten leaked pool blocks, one block named twice in a table, a
table longer than its token count, one shared block carrying two
content hashes, and a prefix block copied instead of shared each
read `unsound`. Four requests, sharing claimed with none observed,
and missing reference counts and free list each read `unknown`, and
a claimed fragmentation bound of 0.01 is missed at 0.0290. The
snapshots are constructed; nothing ran a model or a server. The
audit checks one recorded snapshot, not the allocator: a race
between snapshots, a kernel writing outside its table, or a content
hash computed over the wrong tokens all pass here.

## GRPO audit: the group is the baseline

Group Relative Policy Optimization samples several completions per
prompt, scores each with a reward, and turns the rewards inside one
group into advantages by centring on the group mean, usually also
dividing by the group standard deviation. The group is the baseline,
so the arithmetic inside the group is the training signal, and a bug
there does not raise: the loss still falls and rewards still climb
while the policy learns from advantages nobody intended. A degenerate
group where every completion earns the same reward has no signal, yet
stale advantages kept from an earlier step invent a gradient from
nothing. A dropped completion changes the mean every survivor is
judged against. A duplicated completion votes twice in its own
baseline. A clip flag that disagrees with the recorded importance
ratio means the trust region that was logged is not the one applied.

`audit_grpo` judges the claim from caller supplied recorded groups.
Each `GRPOCompletion` carries a completion id and a reward, and
optionally the recorded advantage, length in tokens, importance
ratio, clip flag, KL estimate and penalty, and a content hash. Each
`GRPOGroup` carries a prompt id, its completions, and optionally the
declared group size. Recorded advantages must match the declared
normalisation recomputed from the recorded rewards: `std` divides
the centred reward by the group standard deviation plus `epsilon`,
`mean_only` keeps the centred reward, and `ddof` states the
population or sample form. A degenerate group must record zero
advantages. Group size must match the declared size, one content
hash with two rewards inside a group is a scoring fault, clip flags
must agree with recorded ratios at a declared clip range, and a
recorded KL penalty must equal the declared coefficient times the
recorded KL. The degenerate fraction and the within group length
advantage correlation are reported and gated only when claimed.
Thin evidence reads `unknown`: too few informative groups with
nonzero reward spread, no normalisation declared, or advantages
missing while required. A proven fault reads `unsound` at any sample
size; the floors only gate a clean verdict.

The objective arithmetic is audited when the records carry it.
Per token policy, behaviour, and reference log probabilities
recompute the clipped surrogate at the declared ratio level:
`token` clips each token ratio, `sequence` clips one ratio per
completion, the exponential of the mean log ratio. The declared
KL estimator (`k1`, `k2`, or `k3`) is recomputed against the
reference log probabilities; `k2` and `k3` cannot be negative.
Per token losses recompute the declared aggregation
(`token_mean`, `sequence_mean`, `group_mean`, or
`constant_denominator`, the Dr. GRPO style fixed constant per
completion), and a token mean over varying lengths claimed
length unbiased is flagged. Reward bounds and clipping from a
recorded raw reward, the entropy bonus sign and term, policy
version staleness, and a hard importance ratio cap are checked
the same declared way. A group of one has no baseline, and a
completion recorded under another prompt id was judged against
the wrong one.

```python
from agent_eval import GRPOCompletion, GRPOGroup, audit_grpo, group_advantages

groups = []
for g in range(32):
    rewards = [((g + i * 3) % 5) * 0.25 for i in range(8)]
    advantages = group_advantages(rewards)
    groups.append(GRPOGroup(f"prompt-{g}", tuple(
        GRPOCompletion(f"c{g}-{i}", rewards[i], advantage=advantages[i])
        for i in range(8)), declared_group_size=8))
summary = audit_grpo("run", groups)
print(summary.verdict)
# sound: recorded advantages match the declared std normalisation
# across 32 informative groups
```

`examples/grpo_audit.py` works seeded constructed groups of 32
prompts with 8 completions each. The clean std recipe and the mean
only recipe each read `sound` on their own terms; mean only
advantages recorded under a std claim read `unsound` at 256
mismatches with largest error 1.7700. One stale advantage of 0.75
inside a degenerate group, two dropped completions (6 advantage
mismatches, largest error 0.2909, against the baseline the survivors
were actually judged by), and a ratio of 1.6 flagged unclipped at a
declared 0.8 to 1.2 clip range each read `unsound`. Half the groups
degenerate against a claimed 0.25 bound reads `unsound` at 0.5000.
Four prompts and no declared normalisation each read `unknown`.
With per token objective records added, the clean records read
`sound`; a surrogate loss recorded 0.5 past the clipped value, a
sequence mean aggregate of 0.0321 recorded under a token mean
claim recomputing to 0.0376, a token mean over varying lengths
claimed length unbiased, and a negative entropy coefficient each
read `unsound`. The groups are constructed; nothing ran a model
or a trainer. The audit checks recorded groups, not the trainer:
rewards wrong the same way for every completion in a group and
advantages applied to the wrong tokens pass here, and the
sequence ratio convention is the mean log ratio form, not the
summed form some trainers use.

## DPO audit: the margin is the signal

Direct Preference Optimization trains on chosen and rejected pairs
for one prompt, and the loss is a logistic function of one number,
the margin: beta times the gap between how much the policy moved
toward the chosen completion relative to a frozen reference model
and how much it moved toward the rejected one. SimPO drops the
reference model and compares length normalised average log
probabilities with a target margin subtracted. A bug in the margin
does not raise: the loss still falls and the reported accuracy still
climbs while the policy learns from a signal nobody declared. A beta
in the config that is not the beta the margins were computed with
rescales every update. Chosen and rejected columns swapped in a data
join flip the lesson while the recorded margin still reads positive.
Sum log probabilities fed to a length normalised recipe reward longer
completions for their length alone. The same pair recorded with the
labels both ways is two contradictory lessons.

`audit_dpo` judges the claim from caller supplied recorded pairs.
Each `PreferencePair` carries a pair id, a prompt id, and the policy
log probabilities of the chosen and rejected completions, and
optionally the reference log probabilities, completion lengths, the
recorded margin, loss, and implicit rewards, and content hashes
naming the two texts. Recorded margins must match the declared
recipe recomputed from the recorded log probabilities: `sigmoid` is
the reference based form, `simpo` the reference free length
normalised form with target margin `gamma`, and `label_smoothing`
mixes in the flipped loss term as in conservative DPO. A recorded
loss must equal the logistic loss of the recomputed margin, and
under `sigmoid` a recorded implicit reward must equal beta times the
policy minus reference gap. A log probability above zero is a fault,
identical chosen and rejected hashes with differing log probabilities
are a fault, exact duplicates are counted but not gated, and the same
prompt and hashes with labels reversed is a label conflict. Margin
accuracy, the length gap margin correlation, the identical fraction,
and the fraction of pairs whose chosen implicit reward is negative
are reported and gated only when claimed. Thin evidence reads
`unknown`: too few informative pairs, no beta declared, reference log
probabilities or lengths missing for the declared recipe, or recorded
margins and losses missing while required. A proven fault reads
`unsound` at any sample size; the floors only gate a clean verdict.

```python
from agent_eval import PreferencePair, audit_dpo, pair_margin, preference_loss

pairs = []
for i in range(40):
    pair = PreferencePair(
        f"pair-{i}", f"prompt-{i}",
        chosen_policy_logp=-20.0, rejected_policy_logp=-32.5,
        chosen_reference_logp=-22.5, rejected_reference_logp=-30.0,
        chosen_length_tokens=50, rejected_length_tokens=50,
        chosen_hash=f"chosen-{i}", rejected_hash=f"rejected-{i}")
    margin = pair_margin(pair, beta=0.1)
    pairs.append(PreferencePair(
        pair.pair_id, pair.prompt_id,
        pair.chosen_policy_logp, pair.rejected_policy_logp,
        chosen_reference_logp=pair.chosen_reference_logp,
        rejected_reference_logp=pair.rejected_reference_logp,
        chosen_length_tokens=50, rejected_length_tokens=50,
        recorded_margin=margin,
        recorded_loss=preference_loss(margin),
        chosen_hash=pair.chosen_hash,
        rejected_hash=pair.rejected_hash))
summary = audit_dpo("run", pairs, beta=0.1)
print(summary.verdict)
# sound: recorded margins match the declared sigmoid recipe at beta
# 0.1 across 40 informative pairs
```

`examples/dpo_audit.py` works seeded constructed pairs for 40
prompts. The clean sigmoid recipe and the clean simpo recipe each
read `sound` on their own terms; margins recorded at beta 0.3 under a
beta 0.1 claim read `unsound` at 40 margin mismatches with largest
error 4.2544. One swapped pair, one identical pair with differing log
probabilities, one pair recorded with labels both ways, and sum log
probabilities under a simpo claim (40 mismatches, largest error
79.1758) each read `unsound`. Eight pairs and no declared beta each
read `unknown`. The pairs are constructed; nothing ran a model or a
trainer. The audit checks recorded pairs, not the trainer and not the
labels: a preference label that is simply wrong, a chosen completion
that is easier to tell apart for reasons the run did not intend, and
log probabilities computed over the prompt tokens as well as the
completion all pass here as long as the arithmetic is consistent.

## Distillation audit: the soft target is the recipe

Knowledge distillation trains a student model on a teacher
distribution instead of, or alongside, hard labels, and the
declared recipe has four moving parts. The temperature softens
both distributions and the soft loss is scaled by the square of
the temperature, so dropping the square at temperature two
quietly quarters the soft signal. The direction of the divergence
decides what the student is punished for: forward KL charges the
student wherever the teacher puts mass, reverse KL wherever the
student puts mass the teacher does not. The blend weight decides
how much of the loss is the soft term and how much is the hard
label cross entropy. And when only the teacher top-k candidates
are recorded, the tempered target is renormalised over that
support, so a top-k carrying little of the teacher mass teaches a
distribution that is not the teacher. None of these bugs raises:
the loss still falls while the student learns from a signal
nobody declared.

`audit_distillation` judges the claim from caller supplied
recorded positions. Each `DistillationPosition` carries a
position id, a sequence id, and the teacher and student log
probabilities over the same candidate tokens in the same order,
and optionally the candidate token ids, the recorded loss and KL,
and the hard label cross entropy. Recorded losses must match the
declared recipe recomputed from the recorded log probabilities:
temper both distributions over the recorded support at the
declared `temperature`, take the divergence in the declared
`direction`, scale by the square of the temperature, weight by
`alpha`, and add the hard label term weighted by one minus
`alpha`. A recorded KL must equal the unscaled divergence. A log
probability above zero, candidate probabilities summing above
one, a negative hard label cross entropy, and a candidate token
recorded twice in one support are faults; a single candidate
position carries no distributional signal and is not informative.
Top-one agreement, the mean teacher and student support mass, the
mean divergence, and the tempered entropies are reported and
gated only when claimed. Thin evidence reads `unknown`: too few
informative positions, no temperature declared, hard label terms
missing under a blended recipe, or recorded losses and KL values
missing while required. A proven fault reads `unsound` at any
sample size; the floors only gate a clean verdict.

```python
import math

from agent_eval import (
    DistillationPosition, audit_distillation, distillation_kl,
    distillation_loss)

def log_softmax(values):
    peak = max(values)
    total = peak + math.log(sum(math.exp(v - peak) for v in values))
    return tuple(v - total for v in values)

positions = []
for i in range(40):
    position = DistillationPosition(
        f"pos-{i}", f"seq-{i // 8}",
        teacher_logps=log_softmax([3.0 - 0.8 * k for k in range(6)]),
        student_logps=log_softmax([1.2 - 0.15 * k for k in range(6)]),
        candidate_ids=tuple(range(100, 106)), hard_label_ce=0.3)
    positions.append(DistillationPosition(
        position.position_id, position.sequence_id,
        position.teacher_logps, position.student_logps,
        candidate_ids=position.candidate_ids,
        recorded_loss=distillation_loss(position, temperature=2.0),
        recorded_kl=distillation_kl(position, temperature=2.0),
        hard_label_ce=0.3))
summary = audit_distillation("run", positions, temperature=2.0)
print(summary.verdict)
# sound: recorded losses match the declared forward recipe at
# temperature 2.0 and alpha 1.0 across 40 informative positions
```

`examples/distillation_audit.py` works seeded constructed
positions. The clean forward, reverse, and blended recipes each
read `sound` on their own terms; losses recorded without the
temperature square read `unsound` at 40 mismatches with largest
error 0.4185, untempered losses under a temperature two claim at
40 mismatches with largest error 0.1790, reverse KL under a
forward claim at 40 mismatches with largest error 0.0557, and a
dropped hard label term at 40 mismatches with largest error
0.0777. One swapped teacher and student row reads `unsound`, and
a top-k support carrying half the teacher mass against a claimed
0.9 bound reads `unsound` at 0.5000. Eight positions and no
declared temperature each read `unknown`. The positions are
constructed; nothing ran a model or a trainer. The audit checks
recorded positions, not the trainer and not the teacher: teacher
mass outside the recorded support, student mass outside the
recorded candidates, and a teacher that is simply wrong all pass
here as long as the arithmetic is consistent and any claimed
support mass bound is met.

## PPO audit: the trust region is the recipe

PPO updates a policy from a recorded batch of steps, and the
declared recipe has five moving parts. The importance ratio
compares the new log probability of the taken action against the
old one, and the clipped surrogate takes the pessimistic side of
the raw and clipped ratio times the advantage, so dropping the
clipping, or swapping the old and new columns, trains without the
trust region the run claims. The advantage usually comes from
generalised advantage estimation, a backwards recursion over
rewards, values, the discount, and the trace decay, cut at
episode ends; bootstrap through a terminal step, or swap the
discount and the decay, and every advantage in the trajectory
shifts while the loss curve still falls. Advantage normalisation
is a batch statistic, so normalising inside each trajectory under
a batch claim rescales trajectories against each other. The value
loss may be clipped around the old value, in which case the
recorded loss is the pessimistic side of the plain and clipped
squared errors. And the approximate KL that gates early stopping
is an estimator with a sign convention: the first order estimator
can be negative on one step, the third order one cannot.

`audit_ppo` judges the claim from caller supplied recorded steps.
Each `PPOStep` carries a step id, a trajectory id, the step index
inside its trajectory, the old and new log probabilities of the
taken action, the advantage the update used, the reward, the old
and new value estimates, whether the episode ended, and
optionally the bootstrap value, the entropy, and the recorded
ratio, policy loss, GAE value, value loss, and approximate KL.
Recorded ratios, policy losses, GAE values, advantages, value
losses, and approximate KL values must match the declared recipe
recomputed from the recorded steps: clipped surrogate at
`clip_epsilon`, GAE recursion at `gamma` and `gae_lambda` cut at
terminal steps, batch normalisation with the sample standard
deviation when claimed, value loss against the GAE return with
the pessimistic clip when `value_clip_epsilon` is declared, and
the `k1` or `k3` approximate KL estimator as declared. A log
probability above zero, a negative entropy, a non-positive
recorded ratio, a negative recorded value loss, a bootstrap value
disagreeing with the next step old value, and non-consecutive
step indices inside one trajectory are faults. Mean approximate
KL, clip fraction, and mean entropy are reported and gated only
when claimed. Thin evidence reads `unknown`: too few steps, no
clip epsilon declared, bootstrap values missing, recorded ratios
and policy losses missing while required, or a clip range no
recorded step ever leaves, because then the clipping arithmetic
was never exercised. A proven fault reads `unsound` at any sample
size; the floors only gate a clean verdict.

```python
from dataclasses import replace

from agent_eval import (
    PPOStep, approx_kl, audit_ppo, clipped_surrogate_loss,
    gae_advantages, ppo_ratio, value_loss)

steps = []
for traj in range(5):
    trajectory = [
        PPOStep(f"s-{traj}-{i}", f"traj-{traj}", i,
                old_logprob=-1.2, new_logprob=-1.2, advantage=0.0,
                reward=1.0 if i % 3 == 0 else -0.2,
                old_value=0.5, value=0.5, done=i == 7,
                next_value=2.0 if i == 7 else None, entropy=0.8)
        for i in range(8)]
    gae = gae_advantages(trajectory, gamma=0.99, gae_lambda=0.95)
    for step in trajectory:
        advantage = gae[step.step_id]
        step = replace(
            step, advantage=advantage,
            value=step.old_value + (0.5 if advantage > 0 else -0.5)
            if step.step_index % 2 == 0 else step.old_value,
            new_logprob=step.old_logprob + (
                0.35 if advantage > 0 else -0.45)
            if step.step_index % 4 == 0 else step.old_logprob)
        steps.append(replace(
            step, recorded_ratio=ppo_ratio(step),
            recorded_policy_loss=clipped_surrogate_loss(step, 0.2),
            recorded_gae=advantage,
            recorded_value_loss=value_loss(
                step, advantage + step.old_value, 0.2),
            recorded_approx_kl=approx_kl(step)))
summary = audit_ppo(
    "run", steps, clip_epsilon=0.2, gamma=0.99, gae_lambda=0.95,
    value_clip_epsilon=0.2)
print(summary.verdict)
# sound: recorded losses match the declared recipe at clip epsilon
# 0.2, gamma 0.99, and lambda 0.95 across 40 steps in 5
# trajectories, with clipping binding on 10 steps
```

`examples/ppo_audit.py` works seeded constructed steps, five
trajectories of eight. The clean recipe and clean batch
normalised advantages each read `sound` on their own terms; raw
advantages under a normalised claim read `unsound` at 40
mismatches with largest error 1.0854, clipping dropped from the
surrogate at 10 mismatches with largest error 0.5039, swapped old
and new columns at 40 ratio and policy loss mismatches, GAE
bootstrapped through the terminal step at 40 GAE mismatches with
largest error 1.9800, gamma and lambda swapped at 35 mismatches
with largest error 0.1333, value clipping dropped at 14
mismatches with largest error 1.1702, and k1 approximate KL under
a k3 claim at 40 mismatches with largest error 0.4047. A clip
range no step leaves, eight steps, and no declared clip epsilon
each read `unknown`, and a claimed mean approximate KL bound of
0.001 reads `unsound` at 0.0145. The steps are constructed;
nothing ran a model, an environment, or a trainer. The audit
checks recorded steps, not the trainer, not the reward, and not
the environment: whether the old log probabilities came from the
behaviour policy, whether rewards were shaped before recording,
whether a time limit truncation should have kept its bootstrap,
and whether the trainer normalisation batch was larger than the
batch supplied here all pass as long as the arithmetic is
consistent.

## Reward model audit: the scalar is the signal

A reward model turns a prompt and a completion into one scalar,
and everything downstream trusts that scalar: best of n selection
picks its argmax, PPO and GRPO climb it, and a reported pairwise
accuracy is quoted as evidence the model knows good from bad. The
Bradley-Terry loss is the negative log sigmoid of the winner
margin over a declared temperature, so recording the loss at a
different temperature, or recording the probability that the
winner wins under a claim about the first shown completion,
trains on a signal nobody declared. Swapping the two score
columns after logging flips every margin while the loss column
keeps describing the old order. Reusing one completion in several
pairs with a different score each time joins scoring passes that
were not one model. And a score difference that tracks the length
difference is a preference for longer text that pairwise accuracy
will happily report as quality.

`audit_reward_model` judges the claim from caller supplied
recorded pairs with shown order kept, because pairs recorded only
as chosen against rejected have outcome one by construction and
no calibration statement about them can fail. Each `RewardPair`
carries a pair id, a prompt id, the ids and scores of the first
and second shown completions, which side the label prefers, and
optionally the two lengths and the recorded margin, win
probability, loss, and correctness flag. The margin is first
minus second score, the win probability is the sigmoid of the
margin over the declared `temperature`, and the recorded loss
must match the declared `loss_type`, `bradley_terry` or `hinge`
at `hinge_margin`. One completion id must carry one score, one
length, and one prompt across pairs; the same two completions
recorded with opposite winners is a label conflict; a pair naming
the same completion on both sides, a recorded probability outside
[0, 1], and a negative recorded loss are faults. Accuracy, mean
loss, Brier score, calibration error over ten probability bins,
first shown win rate, tie and saturated fractions, mean score,
and the correlation between score difference and length
difference are reported and gated only when claimed. Thin
evidence reads `unknown`: too few pairs, no temperature declared,
recorded artifacts missing while required, labels naming only
one shown side, or a length bound claimed without lengths. A
proven fault reads `unsound` at any sample size; the floors only
gate a clean verdict.

```python
from dataclasses import replace

from agent_eval import (
    RewardPair, audit_reward_model, reward_pair_loss,
    shown_margin, win_probability, winner_margin)

pairs = []
for i in range(40):
    first = ((i * 7) % 9 - 4) * 0.7
    second = ((i * 5) % 7 - 3) * 0.7
    if first == second:
        first += 0.2
    probability = 1.0 / (1.0 + pow(2.718281828459045, -(first - second)))
    uniform = ((i * 1103515245) % 1000 + 0.5) / 1000
    pair = RewardPair(f"pair-{i}", f"prompt-{i}", f"c-{i}-a", f"c-{i}-b",
                      first, second,
                      "first" if uniform < probability else "second",
                      first_length_tokens=80 + (i * 13) % 50,
                      second_length_tokens=90 + (i * 29) % 50)
    pairs.append(replace(
        pair, recorded_margin=shown_margin(pair),
        recorded_probability=win_probability(pair),
        recorded_loss=reward_pair_loss(pair),
        recorded_correct=winner_margin(pair) > 0))
summary = audit_reward_model("run", pairs, temperature=1.0)
print(summary.verdict)
# sound: recorded margins, probabilities, and losses match the
# bradley_terry recipe at temperature 1.0 across 40 pairs,
# accuracy 0.8000, calibration error 0.0567
```

`examples/reward_model_audit.py` works seeded constructed pairs,
40 with labels drawn against the stated win probability so the
clean records are calibrated by construction. The clean recipe
reads `sound` at accuracy 0.8000 and calibration error 0.0567;
losses recorded at temperature 0.5 under a 1.0 claim read
`unsound` at 40 loss mismatches with largest error 1.2386,
swapped score columns at 40 margin mismatches with largest error
9.8000, winner probability under a first shown claim at 19
probability mismatches, one completion rescored under the same
id and the same pair labelled both ways at one fault each, scores
tracking length at correlation 1.0000 against a claimed 0.3
bound, and scores scaled sixfold at calibration error 0.1785
against a claimed 0.1 bound. Labels naming only the first shown
side, eight pairs, and no declared temperature each read
`unknown`. The pairs are constructed; nothing ran a model or a
trainer. The audit checks recorded pairs, not the model and not
the labels: labels wrong the same way the scores are wrong, and
a length correlation that reflects genuinely better longer
answers, pass as long as the arithmetic is consistent and no
bound is claimed. Calibration here is pairwise, so it says
whether a stated 80 percent win probability wins about 80
percent of such pairs, not whether the raw score means anything
across prompts, and one pair set says nothing about an optimiser
climbing scores far outside the recorded range.

## Best of n audit: selection is a claim

Best of n sampling generates n candidates per prompt, scores each
with a verifier, and keeps the argmax. The headline is usually the
selected accuracy, and it can be wrong in quiet ways. The kept
candidate may not be the argmax of the scores that were recorded,
because selection ran on a different score column than the one
logged, or because ties were broken by a rule nobody declared.
Selected accuracy may be quoted next to a pass@k coverage it cannot
exceed, since a kept candidate that passes is itself one of the
candidates coverage counts. Oracle regret, the best true outcome in
the set minus the kept one, may be recorded with the sign flipped,
which turns verifier misses into verifier wins. And the budget is n
times the generation plus verifier cost, so single sample cost next
to best of n accuracy prices a different procedure than the one
that produced the number.

`audit_best_of_n` judges the claim from caller supplied candidate
sets. Each `BestOfNPrompt` carries a prompt id, its candidates, and
the id selection kept; each `BestOfNCandidate` carries the verifier
score, optionally the held out true outcome in [0, 1], exact and
near duplicate content keys from the caller dedup pass, and the
generation and verifier costs. Selection is recomputed as the
argmax under the declared `tie_rule` (`first`, `last`, `lowest_id`,
or `highest_id`); no tie rule declared reads `unknown`, and a kept
candidate below the top score is a fault either way. A selected id
naming no candidate, a candidate id repeated inside one prompt, one
candidate id carrying different scores across prompts, and a set
size other than a declared `declared_n` are faults. Recorded
regret, selected and oracle outcomes, selected score, and prompt
cost must match the recomputed values, and a negative recorded
regret is impossible on its face. Selected accuracy, pass@k
coverage over the recorded sets, the coverage gap between them,
mean and max regret, the single sample baseline and the selection
and oracle gains against it, mean per prompt Spearman rank
correlation between verifier score and true outcome, and the
winner's curse estimate, mean selected score percentile among all
recorded candidate scores minus mean selected outcome, are reported
and gated only when claimed. Duplicate and near duplicate waste is
counted from the declared keys, with effective candidates per
prompt beside it. Budget accounting recomputes total cost from
recorded candidate costs or declared unit costs, so n candidates
cannot be billed as one. Claimed statistics are refused where
impossible: selected accuracy above pass@k coverage, a negative
mean regret, or a rank correlation outside [-1, 1] reads `unsound`
before it is compared with the sets. Thin evidence reads `unknown`:
too few prompts, single candidate sets, missing true outcomes,
recorded values missing while required, or a cost or duplicate
bound claimed without the inputs to recompute it. A proven fault
reads `unsound` at any sample size; the floors only gate a clean
verdict.

```python
from dataclasses import replace

from agent_eval import (
    BestOfNCandidate, BestOfNPrompt, argmax_candidate,
    audit_best_of_n, oracle_regret)

prompts = []
for i in range(40):
    candidates = []
    for j in range(8):
        quality = 0.3 + ((i * 31 + j * 17) % 40) / 100.0
        noise = (((i * 13 + j * 29) % 21) - 10) / 50.0
        candidates.append(BestOfNCandidate(
            f"c-{i}-{j}", verifier_score=quality + noise,
            true_outcome=1.0 if quality > 0.55 else 0.0,
            content_key=f"text-{i}-{j}",
            near_duplicate_key=f"near-{i}-{j}",
            generation_cost=0.01, verifier_cost=0.002))
    prompt = BestOfNPrompt(f"prompt-{i}", tuple(candidates), "x")
    kept = argmax_candidate(prompt, "first")
    prompt = replace(prompt, selected_id=kept.candidate_id)
    prompts.append(replace(
        prompt, recorded_regret=oracle_regret(prompt),
        recorded_selected_outcome=kept.true_outcome,
        recorded_oracle_outcome=max(
            c.true_outcome for c in candidates),
        recorded_selected_score=kept.verifier_score,
        recorded_cost=sum(
            c.generation_cost + c.verifier_cost
            for c in candidates)))
summary = audit_best_of_n(
    "run", prompts, tie_rule="first", declared_n=8)
print(summary.verdict)
# sound: selection kept the argmax verifier score under the first
# tie rule across 40 prompts at mean 8.00 candidates, selected
# accuracy 0.8500 against pass@k coverage 1.0000, mean regret 0.1500
```

`examples/best_of_n_audit.py` works constructed candidate sets, 40
prompts of 8 candidates with verifier scores tracking latent
quality plus noise. The clean sets read `sound` at selected
accuracy 0.8500 against coverage 1.0000, mean regret 0.1500, rank
correlation 0.5984, mean selected percentile 0.9110 for selection
inflation 0.0610, and total cost 3.8400; keeping the second best
candidate reads `unsound` at 40 selection mismatches, recorded
regret with the sign flipped at 40 recorded mismatches, selected
accuracy claimed above coverage, a negative mean regret claim, and
a rank correlation claimed at 1.4 each refused as impossible, a
budget claimed at single candidate cost 0.4800 against the
recomputed 3.8400, half the candidates exact duplicates at
duplicate fraction 0.5000 against a claimed 0.1 bound, a verifier
ranking against quality at correlation -0.8165 and mean regret
1.0000 against a claimed correlation bound, and a declared n of 16
against sets of 8. Eight prompts, no tie rule declared, and true
outcomes not graded each read `unknown`. The sets are constructed;
nothing ran a model or a verifier, and scores and outcomes are
taken as given. The audit checks recorded sets, not the sampler:
candidates generated but not recorded, a verifier that scored
different text than the candidate kept, and outcomes graded by the
same flawed checker behind the verifier scores pass as long as the
arithmetic is consistent. Coverage is over the recorded n only, so
it says nothing about pass@k for a larger k, regret is bounded by
the best candidate sampled rather than the best the model could
produce, and the inflation number is a descriptive gap on these
prompts, not a causal estimate separating a noisy verifier from a
hard prompt mix.

## Checkpoint shard audit: completeness is slice arithmetic

A sharded checkpoint in the ZeRO or FSDP style is usually declared
complete because every rank wrote a file and the loader did not
raise. The completeness lives in the flattened element ranges: the
slices saved across ranks must partition each tensor exactly once.
A slice boundary computed from a padded flattened size saves
padding as real data, an off by one at a boundary drops one element
and duplicates its neighbour, a stale shard from the previous save
leaves one range covered twice and another missing, and optimiser
moments sharded on a different partition than their parameters
resume attached to the wrong elements. A file count sees none of
this, and training resumes either way.

`audit_checkpoint_shards` judges the claim from a caller supplied
manifest and shard records. Each `CheckpointTensor` carries a name,
flattened element count, dtype, and optionally expected probe
values; each `CheckpointShard` carries the rank, tensor, half open
element range, state kind (`parameter`, `exp_avg`, `exp_avg_sq`, or
`other`), dtype, optional trailing padding count, recorded byte
size, and optional slice values. Coverage is recomputed per tensor
and state kind with gaps and overlapped elements counted separately,
padding never counts as coverage, and a slice reaching past the
tensor end, naming a tensor outside the manifest, repeating a shard
id, or sitting outside the declared world is a fault. Stored bytes
recompute from stored elements at the dtype width, so a total
claimed for parameters only next to a checkpoint that also stores
two Adam moments does not add up, and a shard dtype that differs
from the manifest is a fault rather than a silent cast. Padding
fraction and rank balance ratio, heaviest over lightest stored
elements, are reported and gated when bounds are claimed. Required
optimiser state kinds must cover the same full range as the
parameters; claiming completeness with no state requirement declared
reads `unknown`, because parameter coverage alone says nothing about
the optimiser. Where probe values are supplied, the parameter
slices concatenated in range order must reconstruct the manifest
values, with mismatch count and largest error reported.
`reshard_plan` computes the balanced contiguous slices a resume at a
different world size needs, so the new partition can be audited
before anything is loaded. Thin evidence reads `unknown`: too few
manifest tensors, no world size declared, or reconstruction required
without values. A proven fault reads `unsound` at any sample size.

```python
from dataclasses import replace

from agent_eval import (
    CheckpointShard, CheckpointTensor, audit_checkpoint_shards,
    expected_shard_bytes, reshard_plan)

sizes = [1000, 768, 512, 257, 2048, 384, 129, 640, 96, 1536, 33, 800]
tensors, shards = [], []
for index, numel in enumerate(sizes):
    values = tuple(((index + 1) * 100000 + i) / 1000.0
                   for i in range(numel))
    tensor = CheckpointTensor(f"layer{index}.weight", numel,
                              values=values)
    tensors.append(tensor)
    for kind in ("parameter", "exp_avg", "exp_avg_sq"):
        for rank, start, end in reshard_plan(tensor, 4):
            shard = CheckpointShard(
                f"{tensor.name}:{kind}:rank{rank}", rank, tensor.name,
                start, end, state_kind=kind,
                values=values[start:end]
                if kind == "parameter" else None)
            shards.append(replace(
                shard, recorded_bytes=expected_shard_bytes(shard)))
summary = audit_checkpoint_shards(
    "run", tensors, shards, world_size=4,
    required_state_kinds=("exp_avg", "exp_avg_sq"),
    claimed_complete=True,
    claimed_total_bytes=sum(expected_shard_bytes(s) for s in shards),
    max_padding_fraction=0.05, max_balance_ratio=1.5)
print(summary.verdict)
# sound: 12 tensors partition exactly once across 144 shards, 8203
# of 8203 elements covered, balance ratio 1.0015, 98436 stored bytes
```

`examples/checkpoint_shard_audit.py` works a constructed manifest
of 12 tensors over 4 ranks with Adam state beside the parameters.
The clean records read `sound` at 8203 of 8203 elements covered,
balance ratio 1.0015, and 98436 stored bytes; a stale shard
repeating its neighbour range reads `unsound` at 250 gap and 250
overlapped elements, padding saved as three real elements past a
tensor end, the Adam second moment missing for two tensors under a
completeness claim, total bytes claimed for parameters only at
32812 against the recomputed 98436, and one slice holding shifted
values at 128 reconstruction mismatches. Three tensors, no world
size declared, and completeness claimed with optimiser state
undeclared each read `unknown`. The records are constructed;
nothing read a checkpoint file or ran a trainer. The audit checks
recorded ranges, not the bytes on disk: a correctly ranged shard
holding stale or corrupt values passes unless probe values were
supplied for that tensor, checksums are not recomputed, and a
tensor missing from both the manifest and the shards cannot be
ruled out.

## EMA shadow audit: the decay is a claim about arithmetic

An exponential moving average claim usually rests on a config line:
decay 0.999, shadow weights swapped in for evaluation. The
arithmetic behind that line fails quietly. A decay applied per
micro step under gradient accumulation averages over a far shorter
horizon than the config says. A shadow updated before the optimiser
step averages the previous weights and lags its own log. A warmup
decay schedule left on, or a constant decay where the recipe
declared warmup, changes the effective horizon early in training
when the shadow is most sensitive. A shadow initialised at zero and
evaluated without debiasing is shrunk toward zero by the weight
still on the initialisation, and the same debias applied to a
shadow initialised as a copy of the weights inflates it instead. An
eval swap that restores the shadow into the training weights, or
never swaps while reporting EMA numbers, corrupts either the run or
the report. A tensor left out of the shadow set is evaluated at its
online values under an EMA headline.

`audit_ema` judges the claim from caller supplied probe records.
Each `EmaTensor` carries a manifest name, element count, and
optionally initial probe values; each `EmaUpdate` carries the
optimiser step, tensor, online probe values after that step, the
recorded shadow, and optionally the recorded decay and debiased
shadow; each `EmaSwap` carries the values evaluation ran on and
what training resumed from. The shadow is recomputed update by
update per tensor, `shadow = d * shadow + (1 - d) * online`, with
the decay at each update recomputed from the declared schedule:
`constant`, or `warmup` at `min(decay, (1 + n) / (10 + n))` on the
n-th applied update. Recorded decays and shadows that disagree are
faults, priced by mismatched updates, mismatched elements, and
largest error. Cadence is checked against the declared
`update_every`: a wider step gap is a skipped update, a narrower
gap is an update on a step the recipe did not declare, a repeated
step is a double update, and a manifest tensor with no updates is
a fault. Debiasing recomputes from the applied decays: a zero init
shadow divides by `1 - prod(d)`, a copy init shadow needs no
correction and dividing it by that factor is a fault. Horizon
`1 / (1 - decay)`, weight still on the initialisation, and the
final shadow to online gap are recomputed and gated when claimed
or bounded, and `ema_weights` exposes the weight each update and
the initialisation carry in the final shadow. A recorded shadow
outside the per element range spanned by the initialisation and
the online values seen so far is a fault at any decay, because a
convex average cannot leave that range. Swap records must show
evaluation on the claimed source and training restored to the
online values. Thin evidence reads `unknown`: too few tensors, too
few updates per tensor, an undeclared decay, schedule, or init
kind, or missing initial values for a copy init. A proven fault
reads `unsound` at any sample size.

```python
import math

from agent_eval import EmaTensor, EmaUpdate, audit_ema, effective_decay

tensors, updates = [], []
for index in range(6):
    name = f"layer{index}.weight"
    initial = tuple(0.1 * (index + 1) + 0.01 * j for j in range(8))
    tensors.append(EmaTensor(name, 4096, initial_values=initial))
    shadow = list(initial)
    for step in range(1, 41):
        online = tuple(value + 0.02 * math.sin(step / 5.0 + j)
                       + 0.001 * step
                       for j, value in enumerate(initial))
        applied = effective_decay(0.99, "warmup", step)
        shadow = [applied * old + (1.0 - applied) * new
                  for old, new in zip(shadow, online)]
        updates.append(EmaUpdate(step, name, online, tuple(shadow),
                                 recorded_decay=applied))
summary = audit_ema("run", tensors, updates, decay=0.99,
                    schedule="warmup", init_kind="copy",
                    claimed_update_count=40, claimed_horizon=100.0)
print(summary.verdict)
# sound: 6 tensors recompute under decay 0.99 warmup from a copy
# init across 40 update steps, horizon 100 updates
```

`examples/ema_audit.py` works a constructed manifest of 6 tensors
over 40 steps at decay 0.99 warmup from a copy init. The clean
records read `sound` at horizon 100 updates, weight on the
initialisation 3.99132e-09, and mean final shadow to online gap
0.00817166; a shadow actually run at a constant 0.9 decay reads
`unsound` at 240 mismatched updates with largest error 0.0178893,
one skipped update at 20 mismatched updates, updates on micro steps
under a declared every-two cadence, zero init debias applied to the
copy init shadow, a horizon claimed at 1000 updates, evaluation run
on online values under an EMA claim, and a restore that left the
shadow in place for training. Three tensors and an undeclared
recipe each read `unknown`. The records are constructed; nothing
ran a trainer, and online values, recorded shadows, and swap
records are taken as given. The audit checks recorded probe values,
not the training run: online values recorded from the wrong
tensor, a shadow updated on tensors outside the manifest, and a
fault touching probe elements the caller did not record all pass as
long as the recorded arithmetic is consistent. The warmup schedule
is the one formula named above, so a trainer using a different ramp
must declare the schedule it actually ran rather than borrow this
claim.

## Adam and AdamW step audit: the optimiser is a claim about arithmetic

An Adam claim usually rests on a config line: AdamW, betas 0.9 and
0.95, weight decay 0.1. The arithmetic behind that line fails
quietly. Weight decay folded into the gradient is Adam with an L2
penalty, not AdamW, and the decay a parameter actually feels then
depends on its gradient history instead of its own value. Bias
correction dropped, or restarted from step one after a resume that
restored the moments, scales the early updates by the wrong factor
exactly when the moments are least settled. Epsilon inside the
square root and epsilon outside it are different optimisers once
the second moment is small, which is where sparse and late
training gradients live. Decay applied to biases and norm gains,
the tensors most recipes exclude, shrinks them toward zero a
little every step while the config still reads no decay.

`audit_adam` judges the claim from caller supplied probe records.
Each `AdamParameter` carries a manifest name, element count,
initial probe values, whether weight decay applies to it, and
optionally the moments a resumed run restored; each `AdamStep`
carries the step number, gradient probe values, recorded values
after the step, and optionally the recorded moments and the
learning rate the step actually used. The step is recomputed
parameter by parameter: moments from the recorded gradients, bias
correction at `initial_step` plus the recorded step number so a
resume declares the steps already taken, epsilon placed as
declared (`outside_sqrt` after the root, `inside_sqrt` added to
the second moment before it), and decay decoupled under `adamw`
or coupled through the gradient under `adam`, with parameters
declared outside the decay set feeling neither. Recorded values
and moments that disagree are faults, priced by mismatched steps,
mismatched probe elements, and largest error; a recorded second
moment below zero is a fault at any recipe, because no average of
squares produces it. Steps must be consecutive, a manifest
parameter with no steps is a fault, and a claimed step count must
match the distinct steps recorded. Recipe fields left undeclared
read `unknown` only where they could change the recomputation:
at zero weight decay the variant stops mattering, and with no
decay parameters the decay value does. From zero moments the
normalised update also carries a bound no gradient history can
pass, `max_normalized_update(beta1, beta2, step)` by
Cauchy-Schwarz on the two moment averages, and a recorded step
past it, net of decoupled decay, was not produced by the declared
betas at the recorded rate whatever the gradients were.
`decay_shrinkage` exposes the factor decay alone leaves after a
run of steps. Thin evidence reads `unknown`: too few parameters,
too few steps per parameter, an undeclared recipe field that
matters, or a step with no learning rate recorded or declared. A
proven fault reads `unsound` at any sample size.

```python
import math

from agent_eval import AdamParameter, AdamStep, audit_adam

parameters, records = [], []
for index in range(6):
    name = f"layer{index}.weight" if index < 4 else (
        "norm.weight" if index == 4 else "layer0.bias")
    decay = index < 4
    initial = tuple(0.1 * (index + 1) + 0.01 * j for j in range(8))
    parameters.append(AdamParameter(name, 4096, initial, decay=decay))
    values, moment, moment_sq = list(initial), [0.0] * 8, [0.0] * 8
    for step in range(1, 41):
        grads = tuple(0.01 * (j + 1) for j in range(8))
        updated = []
        for j in range(8):
            moment[j] = 0.9 * moment[j] + 0.1 * grads[j]
            moment_sq[j] = 0.95 * moment_sq[j] + 0.05 * grads[j] ** 2
            m_hat = moment[j] / (1 - 0.9 ** step)
            v_hat = moment_sq[j] / (1 - 0.95 ** step)
            value = values[j]
            if decay:
                value -= 3e-3 * 0.1 * value
            value -= 3e-3 * m_hat / (math.sqrt(v_hat) + 1e-8)
            updated.append(value)
        values = updated
        records.append(AdamStep(step, name, grads, tuple(values),
                                recorded_learning_rate=3e-3))
summary = audit_adam("run", parameters, records, variant="adamw",
                     beta1=0.9, beta2=0.95, epsilon=1e-8,
                     epsilon_placement="outside_sqrt",
                     weight_decay=0.1, learning_rate=3e-3,
                     claimed_step_count=40)
print(summary.verdict)
# sound: 6 parameters recompute under adamw betas 0.9 and 0.95
# across 40 steps, mean absolute update 0.00304501
```

`examples/adam_audit.py` works a constructed manifest of 6
parameters over 40 steps at AdamW betas 0.9 and 0.95, weight decay
0.1 on the four weight matrices and none on the norm gain or the
bias. The clean records read `sound` at mean absolute update
0.00295246 and largest normalised update 1.03584; weight decay
coupled into the gradient under the AdamW claim reads `unsound`
at 160 mismatched steps with largest error 0.228245, bias
correction dropped at 240 mismatched steps, decay leaked onto
the norm gain and bias at 80 mismatched steps, beta2 run at 0.999
under a 0.95 claim at 234 mismatched steps and 240 mismatched
moment steps, epsilon inside the root on gradients small enough
for the placement to matter at 240 mismatched steps, and a resume
with moments restored but the step count reset at 240 mismatched
steps, while the same resume with the step count declared reads
`sound`. One skipped step, three parameters, and an undeclared
recipe read `unsound`, `unknown`, and `unknown`. The records are
constructed; nothing ran a trainer, and gradients, recorded
values, and recorded moments are taken as given. The audit checks
recorded probe values, not the training run: gradients recorded
from the wrong parameter, a schedule misreported in every record,
and a fault touching unrecorded probe elements all pass as long as
the recorded arithmetic is consistent. Only the two named
variants and epsilon placements are recomputed, so AMSGrad and
decay that is not scaled by the learning rate must be declared as
what they are rather than borrowed under an AdamW claim, and
epsilon placement is only observable once the second moment is
comparable to epsilon.

## LoRA merge audit: the merged checkpoint is a claim about scaling

A merged LoRA checkpoint usually rests on a config line: rank 16,
alpha 32, target modules q_proj and v_proj. The arithmetic behind
that line fails quietly. The scaling factor is where most of it
hides: `alpha / r` and the rsLoRA `alpha / sqrt(r)` differ by a
factor of `sqrt(r)`, alpha dropped entirely leaves the adapter at
unit scale, and a merge run twice on an already merged checkpoint
adds the adapter twice while the config still reads merged once.
An adapter applied outside the target set, a target module whose
adapter was dropped on export, A and B swapped in the record, and
a base weight that drifted between training and merging all
produce a checkpoint that loads, runs, and is not the model the
config describes.

`audit_lora_merge` judges the claim from caller supplied probe
records. Each `LoraModule` carries a manifest name, the full row
and column counts of the weight, and whether the module is in the
declared target set; each `LoraMerge` carries probe values for the
base weight, the adapter matrices A and B over the matching probe
rows and columns, the recorded merged probe values, and optionally
the alpha the merge actually used. The merge is recomputed module
by module as `base + scale * B @ A` under the declared scaling
mode (`alpha_over_r`, `alpha_over_sqrt_r`, or `unit` for recipes
that fold the scale into the adapter weights). A recorded alpha
that differs from the declared one, a module outside the target
set that moved or carries an adapter, a targeted module with no
adapter, shape disagreement between A, B, and the probe block,
and an adapter rank that differs from the declared rank are
faults. The recorded delta carries its own bound: `merged - base`
for a rank `r` adapter has rank at most `r` on any probe block,
so a delta whose probe rank passes the declared rank was not
produced by that adapter alone, whatever A and B say.
`lora_scaling` exposes the factor each mode applies and
`adapter_parameter_count` the trainable count one targeted module
carries, so a claimed trainable total must recompute from the
manifest dimensions instead of the headline. Thin evidence reads
`unknown`: too few targeted modules, a probe block thinner than
the floor, a recipe field undeclared where it matters, or a delta
that is zero on every targeted module, because a merge that moved
nothing proves nothing about the scaling. A proven fault reads
`unsound` at any sample size.

```python
import math

from agent_eval import LoraMerge, LoraModule, audit_lora_merge

modules, records = [], []
for index, name in enumerate(
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
         "up_proj"]):
    modules.append(LoraModule(f"layer0.{name}", 64, 64))
    base = tuple(tuple(0.05 * math.sin(index + 0.9 * i + 0.4 * j)
                       for j in range(10)) for i in range(8))
    lora_a = tuple(tuple(0.03 * math.cos(index + 1.3 * k + 0.5 * j)
                         + 0.011 * math.sin(0.7 * k * j + index)
                         for j in range(10)) for k in range(4))
    lora_b = tuple(tuple(0.04 * math.sin(index + 0.7 * i + 1.9 * k)
                         + 0.013 * math.cos(0.9 * i * k - index)
                         for k in range(4)) for i in range(8))
    merged = tuple(
        tuple(base[i][j] + 2.0 * sum(lora_b[i][k] * lora_a[k][j]
                                     for k in range(4))
              for j in range(10)) for i in range(8))
    records.append(LoraMerge(f"layer0.{name}", base, merged,
                             lora_a=lora_a, lora_b=lora_b,
                             recorded_alpha=8.0))
summary = audit_lora_merge("run", modules, records, rank=4,
                           alpha=8.0,
                           scaling_mode="alpha_over_r",
                           claimed_trainable_parameters=3072)
print(summary.verdict, summary.mean_abs_delta,
      summary.max_delta_rank)
# sound 0.0023903648941837217 4
```

`examples/lora_audit.py` works a constructed manifest of 6
targeted modules at rank 4 and alpha 8 under alpha over r
scaling, with a norm gain and a bias outside the target set. The
clean records read `sound` at mean absolute delta 0.00247155,
relative delta norm 0.0559896, largest delta rank 4, and 3200
trainable parameters; rsLoRA scaling run under the alpha over r
claim reads `unsound` at 6 mismatched modules and 480 mismatched
probe elements with largest error 0.00664334, alpha dropped at
480 elements with largest error 0.00332167, a double merge at
480, the adapter dropped on v_proj at 1 module and 80 elements,
the norm gain and bias moved at 2 modules and 16 elements, A and
B swapped on shape accounting, and a full rank delta at probe
rank 8 under the rank 4 claim. Three targeted modules and an
undeclared recipe each read `unknown`. The records are
constructed; nothing loaded a checkpoint or ran a model, and base
values, adapter values, and merged values are taken as given. The
audit checks recorded probe values, not the checkpoint: base
values recorded from the wrong module, a scaling misreported the
same way in every record, and a fault touching unrecorded probe
rows or columns all pass as long as the recorded arithmetic is
consistent. Only the three named scaling modes are recomputed, so
DoRA magnitude vectors and merges that dequantise a quantised
base first must be declared as what they are rather than borrowed
under a plain LoRA claim, and the rank bound only bites where the
probe block is larger than the rank in both dimensions.

## Seeded-fault benchmark

A harness should be tested the way it tests agents: inject known
faults and check they are caught. `benchmark` runs 260 seeded faults
against the graders and gates: off by one and thousandfold numeric
errors, missing, extra, swapped, and forbidden tool calls, wrong tool
arguments, skipped trajectory steps, looping trajectories, contract
violations including a sum that does not conserve, leaked forbidden
text, malformed JSON, cost and latency budget breaches, pass rate,
cost, and latency regressions, a statistically significant
regression, one flipped task in forty that must not be called a
regression, a flaky task across repeated runs, a lucky pass
presented as reliable, a never passing task credited by retries,
pass@k extrapolated past the attempts run, an agent crash counted as
a wrong answer, a forbidden tool buried in a composite failure, a
cost budget breach hidden as a contract violation, three clean runs
presented as proven reliability, a flaky rate from three runs
presented as pinned down, a slice regression masked by an improving
headline, one noisy slice among many that must not be called a
regression, a retagged task compared as if nothing changed, a slow
decline no single step gate catches, one bad final run that must
not be called a declining trend, three runs presented as a trend,
an always-pass judge at 90% accuracy called trustworthy, a coin-flip
judge called trustworthy, an overconfident judge called trustworthy,
twelve perfect labels presented as a proven judge, two judges
agreeing with each other while both always pass, a vacuous
contract, the same prompt graded against two expected answers, an
expected answer leaked into its own prompt, one question counted
twice as two tasks, a constant headline hiding tasks that flip every
run, a coin-flip agent presented as repeatable, two identical
runs presented as proven repeatability, the same answers at a
hundred times the cost called a frontier run, a cheaper weaker run
called dominated, identical twins with one called dominated, ten
straight fixes called a proven improvement, concordant tasks
counted as sequential evidence, a decided comparison run to
the end of the suite, a contaminated checkpoint selected on its
headline, forgetting masked by a primary score gain, reward
climbing while held-out quality falls, a data mixture drifted
from the designed run, an advertised context window with a
collapsed middle, a context claim past the longest tested length,
a thin perfect middle cell presented as proof, a genuine hold
at the claimed window flagged, the same pass rate with outputs
rewritten under batching, greedy answers flipping one way at
production batch size, thirty clean pairs presented as proven batch
invariance, sampling flips blamed on batching, genuine
invariance at the claimed batch size flagged, a pairwise judge
picking the first-shown answer, a steady judge whose gold errors
favour the longer answer, thirty clean pairs presented as a proven
unbiased judge, longer answers winning called verbosity bias
without gold, a steady judge with symmetric errors flagged as
biased, a verbatim score collapsing under paraphrase and entity
swap, thirty concordant items presented as proof of no
contamination, one perturbation type presented as a clean bill,
heavy two-way churn netting to zero called clean, a steady
model with symmetric discordance flagged, a slice collapse hidden
by a steady headline after quantization, a quantized checkpoint
neither faster nor smaller, thirty clean pairs presented as a
proven safe quantization, a pass rate held while every output
changed after quantization, a steady faster quantized
checkpoint flagged, speculative outputs diverging under a steady
pass rate, thirty matching items presented as proven lossless
speculation, high draft acceptance with no speedup called a
benefit, a code slice slower under speculation hidden by chat
traffic, steady lossless faster speculation flagged, a gradient
spike whose loss never heals called stable, eighty clean logged
steps presented as proven stable training, a severe unclipped
gradient spike excused by a recovered loss, the clip bound
setting the step size on half a run, a steady training log
flagged as unstable, weights resumed with a fresh optimiser
called equivalent, a scheduler restarted at warmup on resume, a
generator reseeded on resume, a learning rate edited between
checkpoint and resume, a data cursor rewound to the epoch start
on resume, a clean resume flagged as not equivalent, a rank
mean over uneven shards called the global mean, a sum of rank
means called an average, a rank dropped from the collective
called equivalent, a silently zero rank diluting the update
called equivalent, a declared rank mean over uneven shards
called equivalent to the single device step, a clean weighted
reduction flagged as not equivalent, the draft distribution
served as the target under sampling, half of would-be
rejections accepted anyway, rejections redrawn from the draft
instead of the residual, a target verified at the wrong
temperature, an undeclared top-p truncation, a bonus token
dropped while the distribution stays exact, correct rejection
sampling flagged as distorted, a router collapsed onto one expert
called balanced, every domain slice routed to one expert under a
uniform aggregate, a dead expert called balanced routing, tokens
dropped at expert capacity called balanced, four hundred tokens
presented as proven balanced routing, routing telemetry that does
not add up called balanced, balanced routing flagged as
imbalanced, a per sequence mean sold as a per token objective,
microbatch means averaged equally over uneven microbatches, a
padded denominator shrinking the gradient scale, a reported loss
matching a different reduction than claimed, three sequences
presented as proven unbiased reduction, equal lengths presented as
proof of the reduction policy, a clean token mean flagged as
biased reduction, trainer logprobs shifted from rollout logprobs, a
heavy tail of clipped rollout tokens called aligned, stale policy
rollouts trained as current, rollout temperature and top-p different
from the trainer assumption, three rollout sequences presented as
proven aligned, unrecorded policy version presented as proven fresh,
clean rollout and trainer logprobs flagged as mismatched, packed
positions that never restart at documents, the first token of each
packed document left supervised, cu_seqlens spanning a whole pack of
documents, packed documents missing their end of sequence token, one
document per pack presented as proven isolation, packed isolation
claimed with no attention mode declared, three packs presented as
proven isolation, clean isolated packs flagged as leaky, shared
KV prefix blocks left writable, a shared KV block reference count
drifted to one, a live KV block on the free list, pool blocks
leaked out of every table and free list, a shared prefix copied
per request under a sharing claim, KV sharing claimed with no
shared blocks observed, a paged KV snapshot with no reference
counts or free list, a clean shared paged KV snapshot flagged
as unsound, mean only advantages recorded under a std recipe
claim, a stale nonzero advantage inside a degenerate GRPO group, a
GRPO group two completions short of the declared size, an
importance ratio past the clip range flagged unclipped, four GRPO
groups presented as proven advantage arithmetic, GRPO advantages
claimed with no normalisation declared, clean GRPO groups
flagged as unsound, a GRPO surrogate past the clipped value, k1
KL under a k3 GRPO claim, a sequence mean GRPO loss under a
token mean claim, a token mean over varying lengths claimed
unbiased, a negative GRPO entropy coefficient, stale GRPO
completions, GRPO ratios past the declared cap, a GRPO
completion under another prompt, a single completion GRPO group,
clean GRPO objective records flagged as unsound, DPO margins recorded at the wrong beta, chosen
and rejected DPO columns swapped after logging, an identical DPO
pair with differing log probabilities, the same DPO pair recorded
with labels both ways, sum log probabilities under a simpo claim,
eight DPO pairs presented as proven preference arithmetic, DPO
margins claimed with no beta declared, clean DPO pairs flagged
as unsound, distillation losses recorded without the temperature
square, untempered distillation losses under a temperature two
claim, reverse KL distillation recorded under a forward claim, a
hard label term dropped from a blended distillation loss, teacher
and student distillation columns swapped after logging, eight
distillation positions presented as proven arithmetic, distillation
losses claimed with no temperature declared, clean distillation
positions flagged as unsound, a PPO surrogate recorded without
clipping, old and new PPO log probability columns swapped, GAE
bootstrapped through a terminal step, gamma and lambda swapped,
value clipping dropped, k1 approximate KL under a k3 PPO claim,
eight PPO steps presented as proven update arithmetic, PPO losses
claimed with no clip epsilon declared, clean PPO steps flagged as
unsound, reward losses recorded at the wrong temperature, first
and second reward score columns swapped, winner probability
recorded under a first shown claim, one completion rescored under
the same id, the same reward pair labelled both ways, reward
scores tracking length under a correlation bound, eight reward
pairs presented as proven preference arithmetic, reward losses
claimed with no temperature declared, clean reward pairs flagged as unsound, an EMA shadow run at a
constant 0.9 decay under a 0.99 warmup claim, an EMA update skipped
for one tensor, an EMA shadow moved on gradient accumulation micro
steps, a manifest tensor left out of the EMA shadow, zero init
debias applied to a copy init shadow, an EMA horizon claimed at ten
times the decay horizon, an EMA eval swap that restored the shadow
into training, three EMA tensors presented as proven shadow
arithmetic, an EMA shadow claimed with no recipe declared,
clean EMA shadow updates flagged as unsound, weight decay coupled
into the gradient under an AdamW claim, Adam steps recorded
without bias correction, epsilon inside the square root under an
outside claim, weight decay applied to norm and bias parameters
declared outside the decay set, an Adam second moment run at
beta2 0.999 under a 0.95 claim, an Adam resume with moments
restored and the step count reset, an Adam step skipped for one
parameter, three Adam parameters presented as proven optimiser
arithmetic, AdamW steps claimed with no recipe declared, clean AdamW
steps flagged as unsound, rsLoRA scaling merged under an
alpha over r claim, LoRA alpha dropped at merge time, an
adapter merged twice, an adapter dropped on one targeted
module, modules outside the target set moved by the merge,
A and B swapped in the merge record, a full rank delta
under a rank 4 claim, three LoRA modules presented as a
proven merge, a LoRA merge claimed with no recipe
declared, and a clean LoRA merge flagged as unsound.

```console
$ PYTHONPATH=src python3 -m agent_eval benchmark
  [caught] numeric scaled by a thousand (numeric grader)
  [caught] invoice parts do not sum to total (contract grader)
  ...
seeded faults: 260/260 caught
```

Current result: 260 of 260 caught. `benchmarks/seeded_faults.py` writes
the same result to `benchmarks/results.json`. A missed fault is a hole
in a grader, and the benchmark names it.

## Limits, stated plainly

- Graders are deterministic. There is no model based judging built
  in, so open ended quality (tone, style, helpfulness) is out of
  scope for the graders. Where a task needs judgement, encode the
  checkable part as a contract, and if a judge labels the rest,
  calibrate that judge against gold first: the calibration above
  measures agreement with gold, and gold that is wrong or
  unrepresentative makes the verdict precise about the wrong
  question. Kappa also has a known prevalence behaviour: on a very
  skewed gold set a good judge can score a modest kappa, which is
  why per class recall and the confusion matrix ship next to it
  instead of kappa standing alone.
- One run is still one sample. The intervals quantify uncertainty
  from a finite task set, and repeated runs expose flaky tasks, but
  neither fixes a suite that does not resemble production traffic.
  The bootstrap also treats tasks as the resampling unit, so a
  suite with near duplicate tasks will look more certain than it
  is. Compare like with like: same suite version, similar
  conditions.
- pass@k and pass^k treat attempts as independent draws at a fixed
  per task pass probability. Shared state between attempts, retries
  that change the prompt, or an agent that adapts between attempts
  break that assumption, and k beyond the attempts actually run is
  refused rather than extrapolated.
- Repeatability treats runs as independent repeats of the same
  system. Changes between runs land in the spread, the noise floor
  assumes tasks flip independently so correlated failures make it
  optimistic, and runs needed is a planning estimate from the
  observed spread, not a guarantee about future runs.
- The failure taxonomy classifies what the graders recorded. A
  failure whose grade details are missing or unfamiliar lands in
  `unclassified` rather than being guessed at, and the primary
  category is a precedence choice, not a root cause analysis: it
  names the most urgent recorded cause, and the any-category counts
  carry the rest.
- Slice verdicts correct for the tags tested, not for tags chosen
  after seeing the failures, and overlapping tags mean slices share
  tasks. Small slices will often read `inconclusive` even when every
  task flipped; that is the evidence at that size, and the fix is
  more tasks in the slice or a coarser tag, not a raw p-value.
- A trend verdict is about the ordering of the runs given, at
  equal spacing. Runs are treated as one step apart however far
  apart in time they were, the slope is per run and not per week,
  and nothing here forecasts past the last run. A step change
  inside the window also reads as a trend; the largest single step
  is reported so the two can be told apart by eye. Runs chosen
  after seeing where quality dropped will look like a trend no
  matter what test is applied, because the selection happened
  outside the test.
- The Pareto frontier is only as honest as its three inputs. One run
  per system is one sample, so a frontier over single runs inherits
  their noise; a quality gap inside the noise belongs in an epsilon,
  not a verdict. Nothing here knows about objectives the reports do
  not carry, such as safety or style. A dominated run may still be
  the right choice for a reason outside quality, cost, and latency,
  and then the reason should be written down next to the choice.
- The sequential test assumes flips arrive as independent draws at
  a fixed theta and that direction and theta1 were fixed before
  outcomes were seen. Correlated flips (one outage breaking a block
  of tasks) make it overconfident, an ordered suite makes an early
  stop speak for the prefix, and a truncated test's error rates are
  approximations. It also sees pass and fail only: score movement
  inside passing or failing tasks is invisible to it.
- Tool calls and trajectories are graded as reported by the agent
  wrapper. If the wrapper misreports them, the grades are wrong in
  the same direction. Wire the wrapper to real logs where you can.
- The prefix cache audit trusts reported cached-token counts and
  compares medians inside cold and warm strata. It cannot see
  cache effects the telemetry does not report, such as a shared
  prefix that was evicted mid-run, and a warm stratum still mixes
  half-cached prompts with fully cached ones. It flags when cache
  state can explain a headline; it does not estimate what the
  latency would have been with matched cache state.
- The paged KV audit checks one recorded snapshot of block
  tables, not the allocator, so a race that frees and reallocates
  a block between snapshots, a kernel writing outside the table
  it was handed, or a content hash computed over the wrong
  tokens all pass. Its reference count model assumes the tables
  are every holder and cached but unreferenced blocks sit on the
  free list with a count of zero; a stack that counts a cache
  index as a holder must record counts on that basis or scope
  the claim down. Internal fragmentation is logical waste summed
  over tables, so a shared final block counts once per holder.
- The effective context audit treats probes inside a cell as
  independent draws and depth buckets as equal width in prompt
  fraction. A suite that reuses one document with the needle moved
  has correlated cells, so its intervals read narrower than the
  evidence deserves, and a bucket boundary is a reporting choice,
  not a physical one. Pass and fail is all that is recorded, so
  partial credit retrieval is invisible, and holding at the
  lengths tested says nothing about lengths between or past them
  beyond the prefix rule the effective length already states.
- The batch invariance audit treats batch size as the condition,
  but two batches of the same size with different neighbours,
  sequence lengths, or positions are different computations, and
  the audit averages over whatever compositions the caller ran.
  Pairing is by task, so a prompt that changed between sizes is a
  caller error it cannot detect, and output hashes compare exact
  text, so harmless formatting drift counts as divergence unless
  the caller normalises before hashing.
- The judge bias audit measures the total effect of swapping
  order, which mixes slot preference with reading-order effects; it
  cannot separate them, and a single-order ranking inherits the
  total either way. Length is the caller unit, so formatting and
  list structure ride along with it, and gold that itself rewards
  length turns the verbosity check into agreement with a
  length-loving gold. Pairs chosen for double judging may not
  resemble the pairs the judge gates in production.
- The speculative decoding audit covers the greedy claim only.
  Under sampling, correct speculative decoding preserves the
  target distribution rather than the target text, so item level
  divergence proves nothing there and a distributional test
  would be needed. Acceptance tokens inside one item are
  correlated, so the acceptance interval reads narrower than the
  evidence deserves and is a diagnostic rather than a gate. A
  speedup proven at batch one can also vanish at production
  batch sizes, where verification becomes compute bound and the
  draft stops being nearly free.
- The gradient norm audit sees logged steps only, so spikes
  between logging intervals are invisible and every window
  counts logged steps, not optimiser steps; subsampled logs need
  thresholds chosen for that cadence. Spike steps inside an
  episode are correlated, so the spike rate interval reads
  narrower than the evidence deserves and the episode count is
  the conservative read. Loss elevation is relative to the
  pre-episode median, so a curriculum or data phase change
  inside the recovery window can look like damage.
- The checkpoint resume audit judges caller telemetry, not
  checkpoint files, so a hash or count recorded wrong audits
  wrong. Hash equality proves the recorded state matches, not
  that every random stream and worker seed was captured in the
  hash, and buffer norms are a summary two different tensors
  can share. The data cursor arithmetic assumes a checkpoint
  on an optimiser step boundary with fixed accumulation and
  batches per epoch; variable batch sizes and mid-accumulation
  checkpoints need the cursor interpreted by the caller.
- The gradient all-reduce audit judges caller telemetry for
  one step and one probe gradient, not the collective itself,
  so a local gradient recorded after clipping, scaling, or
  weight decay was folded in audits as a different reduction
  than the one that ran, and a fault touching only tensors
  outside the probe slice is invisible; probes should rotate
  across parameter groups. Tolerance must sit above float32
  summation order noise and below the smallest fault worth
  catching. Sample counts must use the unit the loss
  normalises by, or the weighting check judges the wrong
  objective, and the sharding audit balances parameter counts,
  not optimiser state bytes or gather time, which differ when
  tensors carry different dtypes or state layouts.
- Prices in the example suite are illustrative. Put your provider
  prices in your suite defaults, or report cost directly.

## Development

```console
$ PYTHONPATH=src python3 -m unittest discover -s tests
Ran 1335 tests

OK
```

Layout: `src/agent_eval/` holds the package (models, graders,
contracts, runner, accounting, regression, stats, sampling,
failures, slices, trend, judge calibration, suite hygiene,
repeatability, Pareto frontier, sequential testing, training
run contracts, prefix cache audit, effective context audit,
batch invariance audit, judge bias audit, contamination audit,
quantization audit, speculative decoding audit, gradient
norm audit, checkpoint resume audit, gradient all-reduce and
tensor sharding audit, mixture of experts routing audit, loss
reduction audit, logprob mismatch audit, sequence packing
audit, paged KV block table audit, GRPO advantage and objective audit, DPO
preference pair audit, distillation audit, PPO audit, reward
model audit, best of n selection audit, checkpoint shard audit, EMA
shadow audit, Adam and AdamW optimiser step audit,
leaderboard, seeded
faults,
example agents, CLI), `examples/` the smoke suite and demos, `tests/`
the unittest suite, `benchmarks/` the seeded-fault runner and its
results, and `docs/design.md` the design notes.

## Citation

If this software helps your work, please cite it:

```bibtex
@software{agentevalharness2026,
  author = {Kumbar, Prateek Kumar},
  title = {agent-eval-harness: evals for agents that fail loudly},
  version = {0.41.0},
  year = {2026},
  url = {https://github.com/prateekkumbar4546/agent-eval-harness}
}
```

Author record: [ORCID 0009-0004-3194-6672](https://orcid.org/0009-0004-3194-6672).
Citation metadata is also in `CITATION.cff`, which GitHub renders as a
cite-this-repository panel.

## License

MIT. See `LICENSE`.
