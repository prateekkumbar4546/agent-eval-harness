"""Judge bias audit on constructed pairwise numbers.

Three judges over the same 200 pairs, each pair judged in both
orders. The first picks whichever answer is shown first on a fifth
of pairs. The second never flips under swap but its gold errors on
length-skewed pairs run toward the longer answer. The third is
steady with symmetric errors. Headline agreement with gold would
rank the second judge fine; the audit does not.

The numbers are constructed to show the arithmetic. Nothing here
ran a judge.

    PYTHONPATH=src python3 examples/judge_bias.py
"""

from agent_eval import PairwiseJudgement, audit_judge_bias, judge_bias_markdown


def position_biased():
    rows = []
    for i in range(200):
        if i < 40:
            rows.append(PairwiseJudgement(f"p{i}", "a", "b", 120, 110))
        else:
            winner = "a" if i % 2 else "b"
            rows.append(PairwiseJudgement(f"p{i}", winner, winner, 120, 110))
    return rows


def verbosity_biased():
    rows = []
    for i in range(45):
        gold = "b" if i < 40 else "a"
        winner = "a" if i < 40 else "b"
        rows.append(PairwiseJudgement(f"v{i}", winner, winner, 320, 110,
                                      gold_winner=gold))
    for i in range(155):
        rows.append(PairwiseJudgement(f"x{i}", "a", "a", 120, 110,
                                      gold_winner="a"))
    return rows


def steady():
    rows = []
    for i in range(60):
        if i < 30:
            rows.append(PairwiseJudgement(f"v{i}", "a", "a", 320, 110,
                                          gold_winner="b"))
        else:
            rows.append(PairwiseJudgement(f"v{i}", "b", "b", 320, 110,
                                          gold_winner="a"))
    for i in range(140):
        rows.append(PairwiseJudgement(f"x{i}", "a", "a", 120, 110,
                                      gold_winner="a"))
    return rows


for name, rows in (("first-slot-leaning", position_biased()),
                   ("length-leaning", verbosity_biased()),
                   ("steady", steady())):
    print(judge_bias_markdown(audit_judge_bias(name, rows)))
