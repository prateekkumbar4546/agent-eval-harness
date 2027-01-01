"""Best of n selection audit on constructed candidate sets.

Seeded candidate sets with verifier scores and held out outcomes:
whether the kept candidate is the argmax under the declared tie
rule, what oracle regret and the coverage gap say the verifier
left behind, and whether the budget prices all n candidates. The
sets are constructed; nothing here ran a model or a verifier.

    PYTHONPATH=src python3 examples/best_of_n_audit.py
"""

from dataclasses import replace

from agent_eval import (
    BestOfNCandidate,
    BestOfNPrompt,
    BestOfNThresholds,
    argmax_candidate,
    audit_best_of_n,
    oracle_regret,
)

PROMPTS = 40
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
            c.generation_cost + c.verifier_cost
            for c in prompt.candidates))


def make_prompts(kind="clean"):
    prompts = []
    for i in range(PROMPTS):
        candidates = []
        for j in range(N):
            quality = 0.3 + ((i * 31 + j * 17) % 40) / 100.0
            noise = (((i * 13 + j * 29) % 21) - 10) / 50.0
            score = quality + noise
            if kind == "weak_verifier":
                score = -quality
            candidates.append(BestOfNCandidate(
                f"c-{i}-{j}",
                verifier_score=score,
                true_outcome=1.0 if quality > 0.55 else 0.0,
                content_key=f"text-{i}-{j // 2}"
                if kind == "duplicates" else f"text-{i}-{j}",
                near_duplicate_key=f"near-{i}-{j}",
                generation_cost=GENERATION_COST,
                verifier_cost=VERIFIER_COST))
        prompt = BestOfNPrompt(f"prompt-{i}", tuple(candidates), "x")
        kept = argmax_candidate(prompt, "first")
        if kind == "wrong_selection":
            ranked = sorted(
                candidates, key=lambda c: c.verifier_score,
                reverse=True)
            kept = ranked[1]
        prompt = replace(prompt, selected_id=kept.candidate_id)
        if kind == "missing_outcomes":
            prompt = replace(prompt, candidates=tuple(
                replace(c, true_outcome=None) for c in candidates))
            prompts.append(prompt)
            continue
        prompt = recorded(prompt)
        if kind == "regret_sign":
            prompt = replace(
                prompt, recorded_regret=-prompt.recorded_regret - 0.5)
        prompts.append(prompt)
    return prompts


def audit(prompts, **overrides):
    recipe = {"tie_rule": "first", "declared_n": N}
    recipe.update(overrides)
    return audit_best_of_n("run", prompts, **recipe)


def show(label, summary):
    def number(value):
        return "not recorded" if value is None else round(value, 4)

    print(f"{label}: {summary.verdict} "
          f"(prompts {summary.prompts}, "
          f"selected accuracy {number(summary.selected_accuracy)}, "
          f"coverage {number(summary.coverage)}, "
          f"mean regret {number(summary.mean_regret)}, "
          f"rank correlation {number(summary.rank_correlation)}, "
          f"total cost {number(summary.total_cost)})")
    for reason in summary.reasons:
        print(f"  {reason}")


def main():
    clean = make_prompts()
    show("clean selection", audit(clean))
    show("second best kept instead of the argmax",
         audit(make_prompts("wrong_selection")))
    show("recorded regret with the sign flipped",
         audit(make_prompts("regret_sign")))
    show("selected accuracy claimed above pass@k coverage",
         audit(clean, claimed_selected_accuracy=1.0,
               claimed_coverage=0.5))
    show("negative mean regret claimed",
         audit(clean, claimed_mean_regret=-0.1))
    show("rank correlation claimed outside [-1, 1]",
         audit(clean, claimed_rank_correlation=1.4))
    show("budget claimed at single candidate cost",
         audit(clean,
               claimed_total_cost=PROMPTS
               * (GENERATION_COST + VERIFIER_COST)))
    show("half the candidates exact duplicates, bound 0.1 claimed",
         audit(make_prompts("duplicates"),
               thresholds=BestOfNThresholds(
                   max_duplicate_fraction=0.1)))
    show("verifier ranking against quality, correlation bound claimed",
         audit(make_prompts("weak_verifier"),
               thresholds=BestOfNThresholds(
                   min_rank_correlation=0.3)))
    show("declared n of 16 against sets of 8",
         audit(clean, declared_n=16))
    show("eight prompts only", audit(clean[:8]))
    show("no tie rule declared",
         audit_best_of_n("run", clean, declared_n=N))
    show("true outcomes not graded",
         audit(make_prompts("missing_outcomes")))


if __name__ == "__main__":
    main()
