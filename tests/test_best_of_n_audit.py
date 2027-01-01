import random
import unittest
from dataclasses import replace

from agent_eval import (
    BestOfNCandidate,
    BestOfNPrompt,
    BestOfNThresholds,
    argmax_candidate,
    audit_best_of_n,
    best_of_n_markdown,
    oracle_regret,
    pass_at_k_coverage,
    prompts_needed_for_fault_tolerance,
    rank_correlation,
    selection_percentile,
)

N = 8
GENERATION_COST = 0.01
VERIFIER_COST = 0.002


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
            (c.generation_cost or 0.0) + (c.verifier_cost or 0.0)
            for c in prompt.candidates))


def clean_prompts(count=40, n=N, seed=0):
    rng = random.Random(seed)
    prompts = []
    for i in range(count):
        candidates = []
        for j in range(n):
            quality = rng.gauss(0.0, 1.0)
            candidates.append(BestOfNCandidate(
                f"c-{i}-{j}",
                verifier_score=quality + rng.gauss(0.0, 0.6),
                true_outcome=1.0 if quality > 0.2 else 0.0,
                content_key=f"text-{i}-{j}",
                near_duplicate_key=f"near-{i}-{j}",
                generation_cost=GENERATION_COST,
                verifier_cost=VERIFIER_COST))
        prompt = BestOfNPrompt(f"prompt-{i}", tuple(candidates), "x")
        kept = argmax_candidate(prompt, "first")
        prompts.append(recorded(
            replace(prompt, selected_id=kept.candidate_id)))
    return prompts


def audit(prompts, **overrides):
    recipe = {"tie_rule": "first", "declared_n": N}
    recipe.update(overrides)
    return audit_best_of_n("run", prompts, **recipe)


def tied_prompts(selected_id, count=40):
    prompts = []
    for i in range(count):
        candidates = (
            BestOfNCandidate(
                f"b-{i}", 1.0, 1.0, content_key=f"t-{i}-b",
                generation_cost=GENERATION_COST,
                verifier_cost=VERIFIER_COST),
            BestOfNCandidate(
                f"a-{i}", 1.0, 0.0, content_key=f"t-{i}-a",
                generation_cost=GENERATION_COST,
                verifier_cost=VERIFIER_COST),
            BestOfNCandidate(
                f"c-{i}", 0.0, 0.0, content_key=f"t-{i}-c",
                generation_cost=GENERATION_COST,
                verifier_cost=VERIFIER_COST))
        kept = selected_id.format(i=i)
        prompts.append(recorded(BestOfNPrompt(
            f"prompt-{i}", candidates, kept)))
    return prompts


class HelperTest(unittest.TestCase):
    def test_argmax_tie_rules(self):
        prompt = BestOfNPrompt("q", (
            BestOfNCandidate("b", 1.0, 0.0),
            BestOfNCandidate("a", 1.0, 1.0),
            BestOfNCandidate("c", 0.5, 1.0)), "b")
        self.assertEqual(
            argmax_candidate(prompt, "first").candidate_id, "b")
        self.assertEqual(
            argmax_candidate(prompt, "last").candidate_id, "a")
        self.assertEqual(
            argmax_candidate(prompt, "lowest_id").candidate_id, "a")
        self.assertEqual(
            argmax_candidate(prompt, "highest_id").candidate_id, "b")
        with self.assertRaises(ValueError):
            argmax_candidate(prompt, "random")

    def test_oracle_regret(self):
        prompt = BestOfNPrompt("q", (
            BestOfNCandidate("a", 2.0, 0.25),
            BestOfNCandidate("b", 1.0, 1.0)), "a")
        self.assertEqual(oracle_regret(prompt), 0.75)
        with self.assertRaises(ValueError):
            oracle_regret(replace(prompt, selected_id="missing"))
        prompt = BestOfNPrompt("q", (
            BestOfNCandidate("a", 2.0),
            BestOfNCandidate("b", 1.0, 1.0)), "a")
        with self.assertRaises(ValueError):
            oracle_regret(prompt)

    def test_pass_at_k_coverage(self):
        prompts = [
            BestOfNPrompt("q1", (
                BestOfNCandidate("a", 1.0, 0.0),
                BestOfNCandidate("b", 0.0, 1.0)), "a"),
            BestOfNPrompt("q2", (
                BestOfNCandidate("c", 1.0, 0.0),
                BestOfNCandidate("d", 0.0, 0.0)), "c")]
        self.assertEqual(pass_at_k_coverage(prompts), 0.5)
        with self.assertRaises(ValueError):
            pass_at_k_coverage([])
        with self.assertRaises(ValueError):
            pass_at_k_coverage([BestOfNPrompt("q", (
                BestOfNCandidate("a", 1.0),), "a")])

    def test_rank_correlation(self):
        prompt = BestOfNPrompt("q", tuple(
            BestOfNCandidate(f"c{j}", float(j), j / 3.0)
            for j in range(4)), "c3")
        self.assertAlmostEqual(rank_correlation(prompt), 1.0)
        prompt = BestOfNPrompt("q", tuple(
            BestOfNCandidate(f"c{j}", float(j), 1.0 - j / 3.0)
            for j in range(4)), "c3")
        self.assertAlmostEqual(rank_correlation(prompt), -1.0)
        constant = BestOfNPrompt("q", (
            BestOfNCandidate("a", 1.0, 1.0),
            BestOfNCandidate("b", 1.0, 0.0)), "a")
        self.assertIsNone(rank_correlation(constant))
        missing = BestOfNPrompt("q", (
            BestOfNCandidate("a", 1.0),
            BestOfNCandidate("b", 0.0, 0.0)), "a")
        self.assertIsNone(rank_correlation(missing))

    def test_selection_percentile(self):
        candidates = tuple(
            BestOfNCandidate(f"c{j}", float(j), 0.0)
            for j in range(4))
        self.assertEqual(selection_percentile(
            BestOfNPrompt("q", candidates, "c3")), 1.0)
        self.assertAlmostEqual(selection_percentile(
            BestOfNPrompt("q", candidates, "c1")), 1.0 / 3.0)
        self.assertEqual(selection_percentile(
            BestOfNPrompt("q", candidates[:1], "c0")), 1.0)
        with self.assertRaises(ValueError):
            selection_percentile(
                BestOfNPrompt("q", candidates, "missing"))

    def test_prompts_needed_for_fault_tolerance(self):
        self.assertEqual(prompts_needed_for_fault_tolerance(0.05), 59)
        with self.assertRaises(ValueError):
            prompts_needed_for_fault_tolerance(1.0)


class AuditBestOfNTest(unittest.TestCase):
    def test_clean_prompts_sound(self):
        summary = audit(clean_prompts())
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.prompts, 40)
        self.assertEqual(summary.candidates, 320)
        self.assertEqual(summary.selection_mismatches, 0)
        self.assertLessEqual(
            summary.selected_accuracy, summary.coverage)
        self.assertAlmostEqual(
            summary.coverage_gap,
            summary.coverage - summary.selected_accuracy)
        self.assertGreaterEqual(summary.mean_regret, 0.0)
        self.assertAlmostEqual(summary.total_cost, 40 * N * 0.012)
        self.assertEqual(summary.effective_candidates, float(N))

    def test_wrong_selection_unsound(self):
        prompts = []
        for prompt in clean_prompts():
            ranked = sorted(
                prompt.candidates,
                key=lambda c: c.verifier_score, reverse=True)
            prompts.append(recorded(replace(
                prompt, selected_id=ranked[1].candidate_id)))
        summary = audit(prompts)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.selection_mismatches, 40)

    def test_tie_rule_first_against_last_kept(self):
        summary = audit(tied_prompts("a-{i}"), declared_n=3)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.selection_mismatches, 40)
        self.assertEqual(summary.tied_prompts, 40)
        summary = audit(tied_prompts("a-{i}"), declared_n=3,
                        tie_rule="last")
        self.assertEqual(summary.verdict, "sound")
        summary = audit(tied_prompts("a-{i}"), declared_n=3,
                        tie_rule="lowest_id")
        self.assertEqual(summary.verdict, "sound")
        summary = audit(tied_prompts("b-{i}"), declared_n=3,
                        tie_rule="highest_id")
        self.assertEqual(summary.verdict, "sound")

    def test_undeclared_tie_rule_unknown(self):
        summary = audit_best_of_n(
            "run", clean_prompts(), declared_n=N)
        self.assertEqual(summary.verdict, "unknown")
        # A kept candidate below the top score is a fault even
        # with no tie rule declared.
        prompts = []
        for prompt in clean_prompts():
            ranked = sorted(
                prompt.candidates,
                key=lambda c: c.verifier_score, reverse=True)
            prompts.append(recorded(replace(
                prompt, selected_id=ranked[-1].candidate_id)))
        summary = audit_best_of_n("run", prompts, declared_n=N)
        self.assertEqual(summary.verdict, "unsound")

    def test_selected_not_in_set_unsound(self):
        prompts = clean_prompts()
        prompts[0] = replace(prompts[0], selected_id="missing")
        summary = audit(prompts)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.selected_not_in_set, 1)
        self.assertEqual(summary.worst_prompts[0].prompt_id, "prompt-0")

    def test_duplicate_candidate_ids_unsound(self):
        prompts = clean_prompts()
        first = prompts[0]
        candidates = list(first.candidates)
        candidates[1] = replace(
            candidates[1],
            candidate_id=candidates[0].candidate_id)
        prompts[0] = replace(first, candidates=tuple(candidates))
        summary = audit(prompts)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.duplicate_candidate_ids, 1)

    def test_candidate_rescored_across_prompts_unsound(self):
        prompts = clean_prompts()
        extra = prompts[0].candidates[0]
        second = prompts[1]
        candidates = (replace(
            extra, verifier_score=extra.verifier_score + 2.0),) \
            + second.candidates[1:]
        prompt = BestOfNPrompt(
            second.prompt_id, candidates, second.selected_id)
        if prompt.selected_id not in {
                c.candidate_id for c in candidates}:
            prompt = replace(
                prompt,
                selected_id=argmax_candidate(
                    prompt, "first").candidate_id)
        prompts[1] = recorded(prompt)
        summary = audit(prompts)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.candidate_inconsistencies, 1)

    def test_declared_n_mismatch_unsound(self):
        summary = audit(clean_prompts(), declared_n=16)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.wrong_candidate_counts, 40)

    def test_recorded_regret_sign_flip_unsound(self):
        prompts = [
            replace(prompt,
                    recorded_regret=-prompt.recorded_regret - 0.5)
            for prompt in clean_prompts()]
        summary = audit(prompts)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.recorded_mismatches, 40)
        self.assertEqual(summary.invalid_values, 40)

    def test_recorded_outcome_and_score_mismatch_unsound(self):
        prompts = clean_prompts()
        prompts[0] = replace(
            prompts[0],
            recorded_selected_outcome=1.0
            - prompts[0].recorded_selected_outcome,
            recorded_selected_score=(
                prompts[0].recorded_selected_score + 1.0))
        summary = audit(prompts)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.recorded_mismatches, 2)

    def test_recorded_cost_understated_unsound(self):
        prompts = [
            replace(prompt, recorded_cost=prompt.recorded_cost / N)
            for prompt in clean_prompts()]
        summary = audit(prompts)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.recorded_mismatches, 40)

    def test_near_miss_within_tolerance_passes(self):
        prompts = clean_prompts()
        prompts[0] = replace(
            prompts[0],
            recorded_regret=prompts[0].recorded_regret + 0.0005)
        self.assertEqual(audit(prompts).verdict, "sound")
        prompts[0] = replace(
            prompts[0],
            recorded_regret=prompts[0].recorded_regret + 0.01)
        self.assertEqual(audit(prompts).verdict, "unsound")

    def test_accuracy_above_coverage_claim_refused(self):
        summary = audit(clean_prompts(),
                        claimed_selected_accuracy=1.0,
                        claimed_coverage=0.5)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreaterEqual(summary.impossible_claims, 1)

    def test_accuracy_above_recorded_coverage_refused(self):
        prompts = clean_prompts()
        coverage = audit(prompts).coverage
        if coverage >= 1.0:
            prompts = clean_prompts(seed=3)
            coverage = audit(prompts).coverage
        summary = audit(
            prompts,
            claimed_selected_accuracy=min(1.0, coverage + 0.2))
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreaterEqual(summary.impossible_claims, 1)

    def test_negative_regret_claim_refused(self):
        summary = audit(clean_prompts(), claimed_mean_regret=-0.1)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreaterEqual(summary.impossible_claims, 1)

    def test_correlation_outside_unit_interval_refused(self):
        for claimed in (1.4, -1.4):
            summary = audit(
                clean_prompts(), claimed_rank_correlation=claimed)
            self.assertEqual(summary.verdict, "unsound")
            self.assertGreaterEqual(summary.impossible_claims, 1)

    def test_accuracy_outside_unit_interval_refused(self):
        summary = audit(clean_prompts(),
                        claimed_selected_accuracy=1.2)
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreaterEqual(summary.impossible_claims, 1)

    def test_claim_mismatches_unsound(self):
        prompts = clean_prompts()
        clean = audit(prompts)
        summary = audit(
            prompts,
            claimed_selected_accuracy=clean.selected_accuracy,
            claimed_coverage=clean.coverage,
            claimed_mean_regret=clean.mean_regret,
            claimed_rank_correlation=clean.rank_correlation,
            claimed_total_cost=clean.total_cost)
        self.assertEqual(summary.verdict, "sound")
        summary = audit(
            prompts,
            claimed_mean_regret=clean.mean_regret + 0.2)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.claim_mismatches, 1)

    def test_budget_claim_at_single_candidate_cost_unsound(self):
        summary = audit(
            clean_prompts(),
            claimed_total_cost=40 * (GENERATION_COST + VERIFIER_COST))
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.claim_mismatches, 1)
        self.assertAlmostEqual(summary.total_cost, 3.84)
        self.assertAlmostEqual(summary.cost_per_prompt, 0.096)

    def test_unit_cost_fallback(self):
        prompts = []
        for prompt in clean_prompts():
            candidates = tuple(
                replace(c, generation_cost=None, verifier_cost=None)
                for c in prompt.candidates)
            prompts.append(replace(prompt, candidates=candidates))
        summary = audit(
            prompts,
            generation_cost_per_candidate=GENERATION_COST,
            verifier_cost_per_candidate=VERIFIER_COST)
        self.assertEqual(summary.verdict, "sound")
        self.assertAlmostEqual(summary.total_cost, 3.84)
        summary = audit(prompts, claimed_total_cost=3.84)
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.total_cost)

    def test_duplicate_waste_gate(self):
        prompts = []
        for prompt in clean_prompts():
            candidates = tuple(
                replace(c, content_key=f"text-{prompt.prompt_id}"
                        f"-{j // 2}")
                for j, c in enumerate(prompt.candidates))
            prompts.append(replace(prompt, candidates=candidates))
        summary = audit(prompts)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.duplicate_fraction, 0.5)
        self.assertEqual(summary.effective_candidates, 4.0)
        summary = audit(prompts, thresholds=BestOfNThresholds(
            max_duplicate_fraction=0.1))
        self.assertEqual(summary.verdict, "unsound")

    def test_near_duplicate_gate_and_missing_keys(self):
        prompts = []
        for prompt in clean_prompts():
            candidates = tuple(
                replace(c, near_duplicate_key="one-cluster")
                for c in prompt.candidates)
            prompts.append(replace(prompt, candidates=candidates))
        summary = audit(prompts, thresholds=BestOfNThresholds(
            max_near_duplicate_fraction=0.5))
        self.assertEqual(summary.verdict, "unsound")
        self.assertAlmostEqual(
            summary.near_duplicate_fraction, 7.0 / 8.0)
        keyless = []
        for prompt in clean_prompts():
            candidates = tuple(
                replace(c, content_key=None,
                        near_duplicate_key=None)
                for c in prompt.candidates)
            keyless.append(replace(prompt, candidates=candidates))
        summary = audit(keyless, thresholds=BestOfNThresholds(
            max_duplicate_fraction=0.1))
        self.assertEqual(summary.verdict, "unknown")
        self.assertIsNone(summary.duplicate_fraction)

    def test_weak_verifier_correlation_gate(self):
        prompts = []
        for prompt in clean_prompts():
            candidates = tuple(
                replace(c, verifier_score=-c.verifier_score)
                for c in prompt.candidates)
            flipped = BestOfNPrompt(
                prompt.prompt_id, candidates, "x")
            kept = argmax_candidate(flipped, "first")
            prompts.append(recorded(replace(
                flipped, selected_id=kept.candidate_id)))
        summary = audit(prompts, thresholds=BestOfNThresholds(
            min_rank_correlation=0.3))
        self.assertEqual(summary.verdict, "unsound")
        self.assertLess(summary.rank_correlation, 0.0)
        self.assertGreater(summary.mean_regret, 0.0)

    def test_quality_gates(self):
        prompts = clean_prompts()
        clean = audit(prompts)
        summary = audit(prompts, thresholds=BestOfNThresholds(
            min_selected_accuracy=clean.selected_accuracy + 0.1
            if clean.selected_accuracy < 0.9 else 1.0,
            max_mean_regret=max(0.0, clean.mean_regret - 0.05),
            max_coverage_gap=max(0.0, clean.coverage_gap - 0.05)))
        self.assertEqual(summary.verdict, "unsound")
        self.assertGreaterEqual(len(summary.reasons), 2)

    def test_selection_inflation_reported_and_gated(self):
        prompts = clean_prompts()
        clean = audit(prompts)
        self.assertIsNotNone(clean.mean_selected_percentile)
        self.assertAlmostEqual(
            clean.selection_inflation,
            clean.mean_selected_percentile
            - clean.mean_selected_outcome)
        summary = audit(prompts, thresholds=BestOfNThresholds(
            max_selection_inflation=0.0))
        if clean.selection_inflation > 0:
            self.assertEqual(summary.verdict, "unsound")

    def test_cost_gates(self):
        prompts = clean_prompts()
        summary = audit(prompts, thresholds=BestOfNThresholds(
            max_total_cost=1.0))
        self.assertEqual(summary.verdict, "unsound")
        summary = audit(prompts, thresholds=BestOfNThresholds(
            max_cost_per_prompt=0.05))
        self.assertEqual(summary.verdict, "unsound")
        summary = audit(prompts, thresholds=BestOfNThresholds(
            max_total_cost=10.0, max_cost_per_prompt=0.2))
        self.assertEqual(summary.verdict, "sound")

    def test_selection_gain_against_single_sample(self):
        summary = audit(clean_prompts())
        self.assertAlmostEqual(
            summary.selection_gain,
            summary.mean_selected_outcome
            - summary.mean_candidate_outcome)
        self.assertAlmostEqual(
            summary.oracle_gain,
            summary.mean_oracle_outcome
            - summary.mean_candidate_outcome)
        self.assertGreaterEqual(
            summary.oracle_gain, summary.selection_gain)
        if summary.selected_accuracy > 0:
            self.assertAlmostEqual(
                summary.cost_per_correct_selection,
                summary.total_cost
                / (summary.selected_accuracy * summary.prompts))

    def test_thin_prompts_unknown(self):
        summary = audit(clean_prompts()[:8])
        self.assertEqual(summary.verdict, "unknown")
        # A proven fault still reads unsound below the floor.
        prompts = clean_prompts()[:8]
        prompts[0] = replace(prompts[0], selected_id="missing")
        self.assertEqual(audit(prompts).verdict, "unsound")

    def test_single_candidate_prompts_unknown(self):
        prompts = clean_prompts(n=1)
        summary = audit(prompts, declared_n=1)
        self.assertEqual(summary.verdict, "unknown")

    def test_missing_outcomes_unknown(self):
        prompts = []
        for prompt in clean_prompts():
            candidates = tuple(
                replace(c, true_outcome=None)
                for c in prompt.candidates)
            prompts.append(replace(
                prompt, candidates=candidates,
                recorded_regret=None,
                recorded_selected_outcome=None,
                recorded_oracle_outcome=None))
        summary = audit(prompts)
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.missing_outcomes, 320)
        self.assertIsNone(summary.selected_accuracy)
        self.assertIsNone(summary.mean_regret)

    def test_missing_recorded_unknown_unless_waived(self):
        prompts = [
            replace(prompt, recorded_regret=None,
                    recorded_selected_outcome=None,
                    recorded_oracle_outcome=None,
                    recorded_selected_score=None,
                    recorded_cost=None)
            for prompt in clean_prompts()]
        self.assertEqual(audit(prompts).verdict, "unknown")
        summary = audit(prompts, require_recorded=False)
        self.assertEqual(summary.verdict, "sound")
        self.assertIn("not required", summary.reasons[0])

    def test_invalid_outcome_unsound(self):
        prompts = clean_prompts()
        first = prompts[0]
        candidates = list(first.candidates)
        candidates[0] = replace(candidates[0], true_outcome=1.5)
        prompts[0] = replace(first, candidates=tuple(candidates))
        summary = audit(prompts)
        self.assertEqual(summary.verdict, "unsound")
        self.assertEqual(summary.invalid_values, 1)

    def test_pass_threshold_continuous_outcomes(self):
        prompts = []
        for i in range(40):
            candidates = tuple(
                BestOfNCandidate(
                    f"c-{i}-{j}", float(j), 0.1 * j,
                    content_key=f"t-{i}-{j}",
                    generation_cost=GENERATION_COST,
                    verifier_cost=VERIFIER_COST)
                for j in range(8))
            prompt = BestOfNPrompt(
                f"prompt-{i}", candidates, f"c-{i}-7")
            prompts.append(recorded(prompt))
        summary = audit(prompts, pass_threshold=0.5)
        self.assertEqual(summary.verdict, "sound")
        self.assertEqual(summary.selected_accuracy, 1.0)
        self.assertAlmostEqual(summary.mean_selected_outcome, 0.7)
        self.assertEqual(summary.mean_regret, 0.0)
        # Scores outside [0, 1] carry no score outcome gap.
        self.assertIsNone(summary.score_outcome_gap)

    def test_score_outcome_gap_when_scores_in_unit_interval(self):
        prompts = []
        for i in range(40):
            candidates = tuple(
                BestOfNCandidate(
                    f"c-{i}-{j}", 0.1 * j, 1.0 if j == 7 else 0.0,
                    content_key=f"t-{i}-{j}",
                    generation_cost=GENERATION_COST,
                    verifier_cost=VERIFIER_COST)
                for j in range(8))
            prompts.append(recorded(BestOfNPrompt(
                f"prompt-{i}", candidates, f"c-{i}-7")))
        summary = audit(prompts)
        self.assertEqual(summary.verdict, "sound")
        self.assertAlmostEqual(summary.score_outcome_gap, -0.3)

    def test_markdown_renders(self):
        text = best_of_n_markdown(audit(clean_prompts()))
        self.assertIn("Best of n audit: run", text)
        self.assertIn("pass@k coverage", text)
        self.assertIn("selection inflation", text)

    def test_bad_inputs_raise(self):
        with self.assertRaises(ValueError):
            audit([])
        prompts = clean_prompts()
        with self.assertRaises(ValueError):
            audit(prompts + [prompts[0]])
        with self.assertRaises(ValueError):
            BestOfNCandidate("a", float("nan"))
        with self.assertRaises(ValueError):
            BestOfNCandidate("a", 1.0, generation_cost=-0.1)
        with self.assertRaises(ValueError):
            BestOfNPrompt("q", (), "a")
        with self.assertRaises(ValueError):
            BestOfNThresholds(min_selected_accuracy=1.5)
        with self.assertRaises(ValueError):
            BestOfNThresholds(min_rank_correlation=1.5)
        with self.assertRaises(ValueError):
            audit(clean_prompts(), tie_rule="random")
        with self.assertRaises(ValueError):
            audit(clean_prompts(), declared_n=0)
        with self.assertRaises(ValueError):
            audit(clean_prompts(), pass_threshold=0.0)

    def test_seeded_fault_sweep(self):
        def fault(kind, seed):
            prompts = clean_prompts(seed=seed)
            overrides = {}
            if kind == "wrong_selection":
                prompts = [
                    recorded(replace(
                        prompt,
                        selected_id=sorted(
                            prompt.candidates,
                            key=lambda c: c.verifier_score,
                            reverse=True)[1].candidate_id))
                    for prompt in prompts]
            elif kind == "regret_sign":
                prompts = [
                    replace(prompt, recorded_regret=(
                        -prompt.recorded_regret - 0.5))
                    for prompt in prompts]
            elif kind == "accuracy_above_coverage":
                overrides = {"claimed_selected_accuracy": 1.0,
                             "claimed_coverage": 0.5}
            elif kind == "negative_regret_claim":
                overrides = {"claimed_mean_regret": -0.1}
            elif kind == "correlation_outside":
                overrides = {"claimed_rank_correlation": 1.4}
            elif kind == "budget_single_candidate":
                overrides = {"claimed_total_cost": 40 * 0.012}
            elif kind == "duplicates":
                prompts = [
                    replace(prompt, candidates=tuple(
                        replace(c, content_key=(
                            f"text-{prompt.prompt_id}-{j // 2}"))
                        for j, c in enumerate(prompt.candidates)))
                    for prompt in prompts]
                overrides = {"thresholds": BestOfNThresholds(
                    max_duplicate_fraction=0.1)}
            elif kind == "weak_verifier":
                flipped = []
                for prompt in prompts:
                    candidates = tuple(
                        replace(c, verifier_score=-c.verifier_score)
                        for c in prompt.candidates)
                    probe = BestOfNPrompt(
                        prompt.prompt_id, candidates, "x")
                    kept = argmax_candidate(probe, "first")
                    flipped.append(recorded(replace(
                        probe, selected_id=kept.candidate_id)))
                prompts = flipped
                overrides = {"thresholds": BestOfNThresholds(
                    min_rank_correlation=0.3)}
            elif kind == "declared_n":
                overrides = {"declared_n": 16}
            elif kind == "selected_not_in_set":
                prompts[0] = replace(
                    prompts[0], selected_id="missing")
            elif kind == "duplicate_ids":
                first = prompts[0]
                candidates = list(first.candidates)
                candidates[1] = replace(
                    candidates[1],
                    candidate_id=candidates[0].candidate_id)
                prompts[0] = replace(
                    first, candidates=tuple(candidates))
            elif kind == "recorded_cost_half":
                prompts = [
                    replace(prompt, recorded_cost=(
                        prompt.recorded_cost / 2.0))
                    for prompt in prompts]
            else:
                raise AssertionError(kind)
            return audit(prompts, **overrides).verdict

        kinds = (
            "wrong_selection", "regret_sign",
            "accuracy_above_coverage", "negative_regret_claim",
            "correlation_outside", "budget_single_candidate",
            "duplicates", "weak_verifier", "declared_n",
            "selected_not_in_set", "duplicate_ids",
            "recorded_cost_half")
        detected = 0
        for kind in kinds:
            for seed in range(10):
                if fault(kind, seed) == "unsound":
                    detected += 1
        self.assertEqual(detected, 120)
        false_positives = sum(
            1 for seed in range(10)
            if audit(clean_prompts(seed=seed)).verdict != "sound")
        self.assertEqual(false_positives, 0)


if __name__ == "__main__":
    unittest.main()
