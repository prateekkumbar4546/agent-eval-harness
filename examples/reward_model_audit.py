"""Reward model audit on constructed preference pairs.

Seeded pairs with shown order kept: what the recorded margins,
probabilities, and losses claim against the recipe that was
declared. The pairs are constructed; nothing here ran a model or
a trainer. The question is only whether the recorded signal is
the signal the recipe produces, and whether the stated win
probabilities win at their stated rate.

    PYTHONPATH=src python3 examples/reward_model_audit.py
"""

from dataclasses import replace

from agent_eval import (
    RewardModelThresholds,
    RewardPair,
    audit_reward_model,
    shown_margin,
    reward_pair_loss,
    win_probability,
    winner_margin,
)

TEMPERATURE = 1.0
PAIRS = 40


def recorded(pair, temperature=TEMPERATURE, loss_type="bradley_terry"):
    return replace(
        pair,
        recorded_margin=shown_margin(pair),
        recorded_probability=win_probability(pair, temperature),
        recorded_loss=reward_pair_loss(pair, temperature, loss_type),
        recorded_correct=winner_margin(pair) > 0)


def make_pairs(kind="clean"):
    pairs = []
    for i in range(PAIRS):
        first_score = ((i * 7) % 9 - 4) * 0.7
        second_score = ((i * 5) % 7 - 3) * 0.7
        if first_score == second_score:
            first_score += 0.2
        # Labels drawn against the stated win probability, so the
        # clean records are calibrated by construction: a permuted
        # hashed uniform per pair, first wins when it falls under p.
        probability = 1.0 / (1.0 + pow(
            2.718281828459045, -(first_score - second_score)))
        uniform = ((i * 1103515245) % 1000 + 0.5) / 1000
        winner = "first" if uniform < probability else "second"
        pair = RewardPair(
            f"pair-{i}", f"prompt-{i}", f"c-{i}-a", f"c-{i}-b",
            first_score=first_score, second_score=second_score,
            winner=winner,
            first_length_tokens=80 + (i * 13) % 50,
            second_length_tokens=90 + (i * 29) % 50)
        if kind == "length_tracking":
            pair = replace(
                pair,
                first_score=pair.first_length_tokens / 25.0,
                second_score=pair.second_length_tokens / 25.0)
            winner = "first" if pair.first_score > pair.second_score \
                else "second"
            pair = replace(pair, winner=winner)
        if kind == "overconfident":
            pair = replace(
                pair, first_score=pair.first_score * 6,
                second_score=pair.second_score * 6)
        if kind == "one_sided":
            if pair.winner == "second":
                pair = replace(
                    pair, first_id=pair.second_id,
                    second_id=pair.first_id,
                    first_score=pair.second_score,
                    second_score=pair.first_score,
                    first_length_tokens=pair.second_length_tokens,
                    second_length_tokens=pair.first_length_tokens,
                    winner="first")
        pairs.append(recorded(
            pair, 0.5 if kind == "wrong_temperature" else TEMPERATURE))
    if kind == "swapped_columns":
        pairs = [
            replace(pair, first_score=pair.second_score,
                    second_score=pair.first_score)
            for pair in pairs]
    if kind == "winner_probability":
        pairs = [
            replace(pair, recorded_probability=1.0 / (
                1.0 + pow(2.718281828459045, -winner_margin(pair))))
            for pair in pairs]
    if kind == "reused_completion":
        extra = RewardPair(
            "pair-extra", "prompt-0", "c-0-a", "c-0-c",
            first_score=pairs[0].first_score + 1.5,
            second_score=0.0, winner="first",
            first_length_tokens=pairs[0].first_length_tokens,
            second_length_tokens=100)
        pairs.append(recorded(extra))
    if kind == "label_conflict":
        first = pairs[0]
        flipped = replace(
            first, pair_id="pair-flipped",
            winner="second" if first.winner == "first" else "first")
        pairs.append(recorded(flipped))
    return pairs


def audit(pairs, **overrides):
    recipe = {"temperature": TEMPERATURE}
    recipe.update(overrides)
    return audit_reward_model("run", pairs, **recipe)


def show(label, summary):
    print(f"{label}: {summary.verdict} "
          f"(pairs {summary.pairs}, "
          f"accuracy {summary.accuracy:.4f}, "
          f"calibration error "
          f"{summary.calibration_error if summary.calibration_error is None else round(summary.calibration_error, 4)}, "
          f"loss mismatches {summary.loss_mismatches})")
    for reason in summary.reasons:
        print(f"  {reason}")


def main():
    show("clean recipe", audit(make_pairs()))
    show("losses recorded at temperature 0.5 under a 1.0 claim",
         audit(make_pairs("wrong_temperature")))
    show("first and second score columns swapped",
         audit(make_pairs("swapped_columns")))
    show("winner probability recorded under a first shown claim",
         audit(make_pairs("winner_probability")))
    show("one completion rescored under the same id",
         audit(make_pairs("reused_completion")))
    show("same pair recorded with labels both ways",
         audit(make_pairs("label_conflict")))
    show("scores tracking length, correlation bound 0.3 claimed",
         audit(make_pairs("length_tracking"),
               thresholds=RewardModelThresholds(
                   max_abs_length_correlation=0.3)))
    show("scores scaled sixfold, calibration bound 0.1 claimed",
         audit(make_pairs("overconfident"),
               thresholds=RewardModelThresholds(
                   max_calibration_error=0.1)))
    show("labels naming only the first shown side",
         audit(make_pairs("one_sided")))
    show("eight pairs only", audit(make_pairs()[:8]))
    show("no temperature declared",
         audit_reward_model("run", make_pairs()))


if __name__ == "__main__":
    main()
