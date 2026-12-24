# Contributing

Thanks for looking. This is a small standard library only package, and
keeping it that way is a feature.

## Running the tests

```console
PYTHONPATH=src python3 -m unittest discover -s tests
```

## Adding a grader or invariant

1. Implement it in `src/agent_eval/graders.py` or
   `src/agent_eval/contracts.py`. A grader returns a `GradeResult`
   with a reason a human can act on. An invariant returns a concrete
   counterexample style reason, not just "failed".
2. Register it so suite validation knows the name.
3. Add unit tests for the pass case, the fail case, and the malformed
   spec case.
4. Add a seeded fault in `src/agent_eval/seeded_faults.py` proving the
   new check catches the failure it exists for. A check that cannot
   fail is not a check.
5. Update the grader table or invariant list in `README.md`.

## Ground rules

- No new dependencies. If it cannot be done with the standard
  library, it probably belongs in user code behind the agent callable.
- Deterministic behaviour. No randomness without a seed in the report,
  no wall clock in graded results unless the agent reported it.
- Honest numbers. Costs are reported, priced from a table the suite
  owner supplied, or flagged unpriced. Never guessed.
- Failure reasons name the numbers. "Pass rate dropped" is not enough;
  say from what, to what, and what was allowed.
