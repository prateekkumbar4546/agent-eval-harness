"""Judge calibration: is a grader trustworthy enough to gate on?

Deterministic graders cover exact answers, tool sequences, and output
contracts. Open ended quality usually ends up with a model or a human
labelling outputs pass or fail, and that label then gates releases.
The judge is then part of the measurement, and an unmeasured judge is
how an eval lies quietly: a judge that passes everything scores 90%
accuracy on a suite that is 90% passing, and the gate built on it
catches nothing at all.

This module measures a judge against gold labels before it is trusted
with a gate. Four pieces, each answering a different question:

- Cohen's kappa: agreement with gold beyond what the label
  frequencies alone predict. The always-pass judge above has kappa
  exactly 0, because agreeing with the majority label is not
  judgement. Accuracy alone cannot see that; kappa can.
- Per class precision, recall, and F1, with the confusion matrix.
  A judge can be excellent on the common class and blind on the rare
  one, and the rare class is usually the one the gate exists for.
  Recall on the failing class is the number that says whether bad
  outputs actually get stopped.
- Expected calibration error (ECE), when the judge reports a
  confidence per label. A judge that is right 80% of the time and
  says 99% is not calibrated, and any threshold or routing built on
  its confidence inherits that gap. ECE is the count weighted mean
  gap between confidence and accuracy over equal width bins.
- A verdict with documented thresholds, including a Wilson interval
  on accuracy and a minimum gold set size. Twelve perfect labels are
  not proof: 12 of 12 still leaves the true accuracy anywhere above
  about 0.76 at 95% confidence, and the per class numbers behind it
  are thinner still. Below the minimum the verdict is inconclusive
  however clean the labels look.

The thresholds are defaults, not laws. They are stated in
``JudgeGateThresholds``, every verdict lists which checks passed and
which failed, and a team that wants a stricter or looser gate changes
the numbers rather than arguing with a hidden constant. What the
verdict cannot do is fix a gold set that does not resemble the
traffic the judge will gate, or gold labels that are themselves
wrong. Calibration measures agreement with gold, nothing more.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Hashable, Mapping, Optional, Sequence

from .stats import _check_confidence, wilson_interval

Label = Hashable


@dataclass(frozen=True)
class JudgeGateThresholds:
    """Thresholds a judge must clear to gate on its own.

    ``min_items`` is the smallest gold set that can earn a verdict at
    all. ``min_accuracy_lower`` applies to the lower bound of the
    Wilson interval for accuracy, not the point estimate, so a small
    gold set has to be cleaner than a large one to pass. The per
    class recall floor applies to classes with at least
    ``min_class_support`` gold items, and every gold class must reach
    that support: a judge measured on five failing items has not been
    measured on the class the gate exists to stop, however it scored
    on them. ``max_ece`` only applies when
    confidences were supplied.

    The caution band is for a judge that is useful with a human in
    the loop but should not be the only thing between a release and
    production: kappa and accuracy in a middling range and no gross
    miscalibration.
    """

    min_items: int = 50
    min_kappa: float = 0.80
    min_macro_f1: float = 0.80
    min_accuracy_lower: float = 0.80
    min_class_recall: float = 0.70
    min_class_support: int = 10
    max_ece: float = 0.05
    caution_min_kappa: float = 0.60
    caution_min_accuracy: float = 0.80
    caution_max_ece: float = 0.10

    def validate(self) -> None:
        if self.min_items < 1:
            raise ValueError("min_items must be at least 1")
        if self.min_class_support < 1:
            raise ValueError("min_class_support must be at least 1")
        for name in ("min_kappa", "min_macro_f1", "min_accuracy_lower",
                     "min_class_recall", "max_ece", "caution_min_kappa",
                     "caution_min_accuracy", "caution_max_ece"):
            value = getattr(self, name)
            if not -1.0 <= value <= 1.0 or math.isnan(value):
                raise ValueError(f"{name} must be between -1 and 1, got {value}")


@dataclass
class ClassMetrics:
    """Precision, recall, and F1 for one label, with the raw counts.

    Precision is 0.0 when the judge never predicts the label and
    recall is 0.0 when gold never contains it. Those are conventions,
    stated here, and the support and predicted counts next to them
    say which case applies, so a 0.0 is never read as a measurement
    it is not.
    """

    label: Label
    support: int
    predicted: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": str(self.label),
            "support": self.support,
            "predicted": self.predicted,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
        }


@dataclass
class CalibrationBin:
    """One equal width confidence bin: stated versus observed."""

    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        return abs(self.accuracy - self.mean_confidence)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower": round(self.lower, 6),
            "upper": round(self.upper, 6),
            "count": self.count,
            "mean_confidence": round(self.mean_confidence, 6),
            "accuracy": round(self.accuracy, 6),
            "gap": round(self.gap, 6),
        }


@dataclass
class JudgeCalibration:
    name: str
    items: int
    labels: list[Label]
    accuracy: float
    accuracy_ci: tuple[float, float]
    kappa: float
    expected_agreement: float
    macro_f1: float
    weighted_f1: float
    balanced_accuracy: float
    confusion: dict[Label, dict[Label, int]]
    per_class: list[ClassMetrics]
    ece: Optional[float] = None
    mean_confidence: Optional[float] = None
    bins: list[CalibrationBin] = field(default_factory=list)
    ece_bins: int = 10
    verdict: str = "not_trustworthy"
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    confidence: float = 0.95
    thresholds: JudgeGateThresholds = field(
        default_factory=JudgeGateThresholds)

    @property
    def trustworthy(self) -> bool:
        return self.verdict == "trustworthy_for_gating"

    @property
    def confidence_gap(self) -> Optional[float]:
        """Mean stated confidence minus accuracy; positive is overconfident."""
        if self.mean_confidence is None:
            return None
        return self.mean_confidence - self.accuracy

    def class_metrics(self, label: Label) -> ClassMetrics:
        for metrics in self.per_class:
            if metrics.label == label:
                return metrics
        raise KeyError(f"unknown label {label!r}; labels are {self.labels}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "items": self.items,
            "labels": [str(label) for label in self.labels],
            "accuracy": round(self.accuracy, 6),
            "accuracy_ci": [round(self.accuracy_ci[0], 6),
                            round(self.accuracy_ci[1], 6)],
            "kappa": round(self.kappa, 6),
            "expected_agreement": round(self.expected_agreement, 6),
            "macro_f1": round(self.macro_f1, 6),
            "weighted_f1": round(self.weighted_f1, 6),
            "balanced_accuracy": round(self.balanced_accuracy, 6),
            "confusion": {
                str(gold): {str(pred): count
                            for pred, count in row.items()}
                for gold, row in self.confusion.items()
            },
            "per_class": [m.to_dict() for m in self.per_class],
            "ece": None if self.ece is None else round(self.ece, 6),
            "mean_confidence": (None if self.mean_confidence is None
                                else round(self.mean_confidence, 6)),
            "confidence_gap": (None if self.confidence_gap is None
                               else round(self.confidence_gap, 6)),
            "ece_bins": self.ece_bins,
            "bins": [b.to_dict() for b in self.bins],
            "verdict": self.verdict,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "confidence": self.confidence,
        }

    def summary(self) -> str:
        pct = f"{self.confidence:.0%}"
        lines = [
            f"  {self.name}: accuracy {self.accuracy:.3f} "
            f"({pct} Wilson {self.accuracy_ci[0]:.3f} to "
            f"{self.accuracy_ci[1]:.3f}), kappa {self.kappa:.3f}, "
            f"macro F1 {self.macro_f1:.3f}, "
            f"balanced accuracy {self.balanced_accuracy:.3f}",
        ]
        rows = []
        for gold in self.labels:
            cells = ", ".join(
                f"{pred}={self.confusion[gold][pred]}"
                for pred in self.labels)
            rows.append(f"{gold}: {cells}")
        lines.append(
            "    confusion (rows gold, columns judge): "
            + "; ".join(rows))
        for metrics in self.per_class:
            lines.append(
                f"    {metrics.label}: precision "
                f"{metrics.precision:.3f}, recall {metrics.recall:.3f}, "
                f"F1 {metrics.f1:.3f} (support {metrics.support}, "
                f"predicted {metrics.predicted})")
        if self.ece is not None:
            lines.append(
                f"    ECE {self.ece:.3f} over {self.ece_bins} bins "
                f"({len(self.bins)} non-empty) "
                f"(mean confidence {self.mean_confidence:.3f}, "
                f"accuracy {self.accuracy:.3f}, "
                f"gap {self.confidence_gap:+.3f})")
        else:
            lines.append(
                "    ECE not computed: no confidences supplied, so "
                "confidence calibration is untested")
        lines.append(f"    verdict: {self.verdict}")
        for reason in self.reasons:
            lines.append(f"    - {reason}")
        for warning in self.warnings:
            lines.append(f"    warning: {warning}")
        return "\n".join(lines)


@dataclass
class JudgeCalibrationSummary:
    items: int
    judges: list[JudgeCalibration]
    pairwise_kappa: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.95

    @property
    def best(self) -> JudgeCalibration:
        """Highest kappa, then macro F1, then accuracy.

        Ranked on the same gold set used to measure every judge, so
        picking the winner on a small set is itself a selection
        effect. The ranking orders candidates; it does not certify
        the winner. The winner's own verdict does that, or does not.
        """
        return max(self.judges,
                   key=lambda j: (j.kappa, j.macro_f1, j.accuracy))

    @property
    def trustworthy_judges(self) -> list[str]:
        return [j.name for j in self.judges if j.trustworthy]

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "confidence": self.confidence,
            "best": self.best.name,
            "trustworthy_judges": self.trustworthy_judges,
            "pairwise_kappa": {pair: round(value, 6)
                               for pair, value in
                               self.pairwise_kappa.items()},
            "judges": [j.to_dict() for j in self.judges],
        }

    def summary(self) -> str:
        lines = [
            f"judge calibration ({self.items} gold items, "
            f"{len(self.judges)} judge(s), "
            f"{self.confidence:.0%} Wilson intervals):",
        ]
        lines.extend(j.summary() for j in self.judges)
        for pair, value in self.pairwise_kappa.items():
            lines.append(f"  pairwise kappa {pair}: {value:.3f}")
        if len(self.judges) > 1:
            lines.append(
                f"  best by kappa: {self.best.name} "
                f"(ranked on this gold set; see its verdict before "
                f"gating on it)")
        return "\n".join(lines)


def _check_labels(gold: Sequence[Label], judge: Sequence[Label],
                  judge_name: str = "judge") -> None:
    if len(gold) == 0:
        raise ValueError("gold labels are empty; there is nothing to "
                         "calibrate against")
    if len(gold) != len(judge):
        raise ValueError(
            f"gold has {len(gold)} labels but {judge_name} has "
            f"{len(judge)}; they must line up item for item")
    for source, values in (("gold", gold), (judge_name, judge)):
        for value in values:
            if value is None:
                raise ValueError(
                    f"{source} contains a None label; encode a missing "
                    f"or abstained judgement as an explicit label such "
                    f"as 'abstain' so it is measured, not hidden")
            try:
                hash(value)
            except TypeError:
                raise ValueError(
                    f"{source} label {value!r} is not hashable; labels "
                    f"must be categorical values such as strings, "
                    f"booleans, or ints") from None


def _label_order(gold: Sequence[Label], judge: Sequence[Label],
                 labels: Optional[Sequence[Label]]) -> list[Label]:
    if labels is not None:
        ordered = list(labels)
        if len(set(ordered)) != len(ordered):
            raise ValueError(f"labels contain duplicates: {ordered}")
        if not ordered:
            raise ValueError("labels must not be empty")
        unknown = (set(gold) | set(judge)) - set(ordered)
        if unknown:
            raise ValueError(
                f"labels {ordered} do not cover observed label(s) "
                f"{sorted(unknown, key=str)}")
        return ordered
    # Deterministic order that also works for mixed label types.
    return sorted(set(gold) | set(judge),
                  key=lambda v: (str(type(v).__name__), str(v)))


def _kappa_from_counts(observed: float, expected: float) -> float:
    if expected >= 1.0:
        # Both sides constant on the same label. Agreement is total
        # and chance agreement is total, so kappa is 1 by convention
        # and carries no information; calibrate_judge warns about
        # the single class gold set behind it.
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def cohens_kappa(first: Sequence[Label], second: Sequence[Label]) -> float:
    """Cohen's kappa between two label sets over the same items.

    Kappa is observed agreement corrected for the agreement the two
    label distributions predict by chance. Two constant labellers on
    the majority class agree perfectly and score 0, which is the
    point: agreement that the base rate already explains is not
    judgement.
    """
    _check_labels(first, second, "second label set")
    n = len(first)
    observed = sum(1 for a, b in zip(first, second) if a == b) / n
    first_counts = Counter(first)
    second_counts = Counter(second)
    expected = sum(
        (first_counts[label] / n) * (second_counts[label] / n)
        for label in set(first_counts) | set(second_counts))
    return _kappa_from_counts(observed, expected)


def _calibration_bins(gold: Sequence[Label], judge: Sequence[Label],
                      confidences: Sequence[float],
                      bins: int) -> list[CalibrationBin]:
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError(f"bins must be a positive integer, got {bins!r}")
    if len(confidences) != len(gold):
        raise ValueError(
            f"confidences has {len(confidences)} values for "
            f"{len(gold)} items; they must line up item for item")
    grouped: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for gold_label, judge_label, confidence in zip(gold, judge, confidences):
        if isinstance(confidence, bool) \
                or not isinstance(confidence, (int, float)) \
                or math.isnan(confidence) \
                or not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"confidence {confidence!r} is not a number between "
                f"0 and 1; confidence is the stated probability that "
                f"the judge label is correct")
        # Equal width bins, last bin inclusive so 1.0 has a home.
        index = min(int(confidence * bins), bins - 1)
        grouped[index].append((float(confidence), gold_label == judge_label))
    result = []
    for index, entries in enumerate(grouped):
        if not entries:
            continue
        result.append(CalibrationBin(
            lower=index / bins,
            upper=(index + 1) / bins,
            count=len(entries),
            mean_confidence=sum(c for c, _ in entries) / len(entries),
            accuracy=sum(1 for _, ok in entries if ok) / len(entries),
        ))
    return result


def expected_calibration_error(
        gold: Sequence[Label], judge: Sequence[Label],
        confidences: Sequence[float], bins: int = 10) -> float:
    """Expected calibration error of judge confidences against gold.

    Items are grouped into equal width confidence bins and ECE is
    the count weighted mean of |accuracy - mean confidence| per bin.
    A judge that says 0.99 and is right 80% of the time has an ECE
    near 0.19 however good its labels are, because the number it
    reports does not mean what it claims. Empty bins contribute
    nothing, so ECE says nothing about confidence ranges the judge
    never uses; the bin table in a full calibration shows which
    ranges those are.
    """
    _check_labels(gold, judge)
    grouped = _calibration_bins(gold, judge, confidences, bins)
    n = len(gold)
    return sum(b.count / n * b.gap for b in grouped)


def calibrate_judge(
        gold: Sequence[Label],
        judge: Sequence[Label],
        confidences: Optional[Sequence[float]] = None,
        *,
        name: str = "judge",
        labels: Optional[Sequence[Label]] = None,
        bins: int = 10,
        confidence: float = 0.95,
        thresholds: JudgeGateThresholds = JudgeGateThresholds(),
) -> JudgeCalibration:
    """Calibrate one judge against gold labels.

    ``gold`` and ``judge`` line up item for item. ``confidences``,
    when given, is the judge's stated probability that each of its
    labels is correct, and earns an ECE. ``labels`` fixes the label
    set and its order, including labels that never occur; by default
    the union of observed labels is used. The verdict is
    ``trustworthy_for_gating`` only when every documented threshold
    clears, ``use_with_caution`` in the caution band,
    ``inconclusive_small_sample`` below the minimum gold set size,
    and ``not_trustworthy`` otherwise. Reasons name every check.
    """
    _check_confidence(confidence)
    thresholds.validate()
    _check_labels(gold, judge, name)
    ordered = _label_order(gold, judge, labels)
    n = len(gold)

    confusion: dict[Label, dict[Label, int]] = {
        gold_label: {pred: 0 for pred in ordered} for gold_label in ordered}
    for gold_label, judge_label in zip(gold, judge):
        confusion[gold_label][judge_label] += 1

    correct = sum(confusion[label][label] for label in ordered)
    accuracy = correct / n
    gold_counts = Counter(gold)
    judge_counts = Counter(judge)
    expected = sum(
        (gold_counts[label] / n) * (judge_counts[label] / n)
        for label in ordered)
    kappa = _kappa_from_counts(accuracy, expected)

    per_class = []
    for label in ordered:
        tp = confusion[label][label]
        fp = judge_counts[label] - tp
        fn = gold_counts[label] - tp
        precision = tp / judge_counts[label] if judge_counts[label] else 0.0
        recall = tp / gold_counts[label] if gold_counts[label] else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall > 0 else 0.0)
        per_class.append(ClassMetrics(
            label=label, support=gold_counts[label],
            predicted=judge_counts[label], true_positives=tp,
            false_positives=fp, false_negatives=fn,
            precision=precision, recall=recall, f1=f1))
    macro_f1 = sum(m.f1 for m in per_class) / len(per_class)
    weighted_f1 = sum(m.f1 * m.support for m in per_class) / n
    gold_present = [m for m in per_class if m.support > 0]
    balanced = sum(m.recall for m in gold_present) / len(gold_present)

    bin_table: list[CalibrationBin] = []
    ece = None
    mean_confidence = None
    if confidences is not None:
        bin_table = _calibration_bins(gold, judge, confidences, bins)
        ece = sum(b.count / n * b.gap for b in bin_table)
        mean_confidence = sum(float(c) for c in confidences) / n

    accuracy_ci = wilson_interval(correct, n, confidence)

    checks: list[tuple[bool, str]] = []
    checks.append((
        kappa >= thresholds.min_kappa,
        f"kappa {kappa:.3f} against a floor of "
        f"{thresholds.min_kappa:.2f} (agreement beyond the label "
        f"frequencies, which alone predict "
        f"{expected:.3f} agreement)"))
    checks.append((
        accuracy_ci[0] >= thresholds.min_accuracy_lower,
        f"accuracy {accuracy:.3f} with Wilson lower bound "
        f"{accuracy_ci[0]:.3f} against a floor of "
        f"{thresholds.min_accuracy_lower:.2f}"))
    checks.append((
        macro_f1 >= thresholds.min_macro_f1,
        f"macro F1 {macro_f1:.3f} against a floor of "
        f"{thresholds.min_macro_f1:.2f}"))
    checks.append((
        len(gold_present) >= 2,
        f"{len(gold_present)} gold class(es) present; a gating "
        f"verdict needs at least 2, because a judge never shown a "
        f"failing item has not been tested on stopping one"))
    thinnest = min(gold_present, key=lambda m: m.support)
    checks.append((
        thinnest.support >= thresholds.min_class_support,
        f"thinnest gold class {thinnest.label} has support "
        f"{thinnest.support} against a minimum of "
        f"{thresholds.min_class_support}"))
    worst = min(gold_present, key=lambda m: m.recall)
    checks.append((
        worst.recall >= thresholds.min_class_recall,
        f"worst class recall {worst.label} {worst.recall:.3f} "
        f"against a floor of {thresholds.min_class_recall:.2f}"))
    if ece is not None:
        checks.append((
            ece <= thresholds.max_ece,
            f"ECE {ece:.3f} against a ceiling of "
            f"{thresholds.max_ece:.2f}"))

    warnings: list[str] = []
    if n < thresholds.min_items:
        warnings.append(
            f"small gold set: {n} items, below the "
            f"{thresholds.min_items} minimum for a gating verdict; "
            f"accuracy {accuracy:.3f} has a {confidence:.0%} Wilson "
            f"interval of {accuracy_ci[0]:.3f} to "
            f"{accuracy_ci[1]:.3f}, so the point estimates are not "
            f"pinned down")
    thin = [m for m in per_class
            if 0 < m.support < thresholds.min_class_support]
    if thin:
        named = ", ".join(f"{m.label} (support {m.support})"
                          for m in thin)
        warnings.append(
            f"thin gold class(es) {named}: per class recall there "
            f"is a handful of items, so no gating verdict is earned "
            f"until that class is measured properly; oversample it "
            f"in the gold set rather than lowering the bar")
    if len(gold_present) == 1:
        warnings.append(
            f"gold contains a single class ({gold_present[0].label}); "
            f"kappa and per class recall say nothing about the "
            f"classes the judge will meet in production")
    never_predicted = [m.label for m in per_class
                       if m.support > 0 and m.predicted == 0]
    if never_predicted:
        warnings.append(
            f"judge never predicts {never_predicted}, so every gold "
            f"item of that class is missed by construction")
    if confidences is None:
        warnings.append(
            "no confidences supplied; label quality is measured but "
            "confidence calibration is not")

    if n < thresholds.min_items:
        verdict = "inconclusive_small_sample"
        reasons = [
            f"gold set of {n} is below the {thresholds.min_items} "
            f"item minimum, so no gating verdict is earned however "
            f"the labels look; the checks below are reported for "
            f"reading, not for gating",
        ] + [("pass: " if ok else "fail: ") + text
             for ok, text in checks]
    elif all(ok for ok, _ in checks):
        verdict = "trustworthy_for_gating"
        reasons = ["pass: " + text for _, text in checks]
    elif kappa >= thresholds.caution_min_kappa \
            and accuracy >= thresholds.caution_min_accuracy \
            and (ece is None or ece <= thresholds.caution_max_ece):
        verdict = "use_with_caution"
        reasons = [
            "useful with a human in the loop, not as the only gate: "
            f"kappa {kappa:.3f} and accuracy {accuracy:.3f} clear "
            f"the caution band but not every gating threshold",
        ] + [("pass: " if ok else "fail: ") + text
             for ok, text in checks]
    else:
        verdict = "not_trustworthy"
        reasons = [("pass: " if ok else "fail: ") + text
                   for ok, text in checks]

    return JudgeCalibration(
        name=name, items=n, labels=ordered, accuracy=accuracy,
        accuracy_ci=accuracy_ci, kappa=kappa,
        expected_agreement=expected, macro_f1=macro_f1,
        weighted_f1=weighted_f1, balanced_accuracy=balanced,
        confusion=confusion, per_class=per_class, ece=ece,
        mean_confidence=mean_confidence, bins=bin_table,
        ece_bins=bins,
        verdict=verdict, reasons=reasons, warnings=warnings,
        confidence=confidence, thresholds=thresholds)


def calibrate_judges(
        gold: Sequence[Label],
        judges: Mapping[str, Sequence[Label]],
        confidences: Optional[Mapping[str, Optional[Sequence[float]]]] = None,
        *,
        labels: Optional[Sequence[Label]] = None,
        bins: int = 10,
        confidence: float = 0.95,
        thresholds: JudgeGateThresholds = JudgeGateThresholds(),
) -> JudgeCalibrationSummary:
    """Calibrate several judges against the same gold labels.

    Every judge is measured against gold, and pairwise kappa between
    judges is reported alongside: two judges can agree with each
    other almost perfectly and both be wrong in the same direction,
    which agreement alone would call quality. Gold is the arbiter;
    pairwise agreement is context.
    """
    if not judges:
        raise ValueError("no judges supplied; nothing to calibrate")
    if confidences is not None:
        unknown = set(confidences) - set(judges)
        if unknown:
            raise ValueError(
                f"confidences supplied for unknown judge(s) "
                f"{sorted(unknown)}")
    calibrated = [
        calibrate_judge(
            gold, judge_labels,
            None if confidences is None else confidences.get(name),
            name=name, labels=labels, bins=bins, confidence=confidence,
            thresholds=thresholds)
        for name, judge_labels in judges.items()
    ]
    names = list(judges)
    pairwise = {}
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            pairwise[f"{first} vs {second}"] = cohens_kappa(
                judges[first], judges[second])
    return JudgeCalibrationSummary(
        items=len(gold), judges=calibrated, pairwise_kappa=pairwise,
        confidence=confidence)


def judge_markdown(summary: JudgeCalibrationSummary) -> str:
    """A pull-request-ready table of judge verdicts."""
    lines = [
        f"Judge calibration over {summary.items} gold items. "
        f"Trustworthy for gating: "
        f"{', '.join(summary.trustworthy_judges) or 'none'}.",
        "",
        "| Judge | Accuracy | Wilson interval | Kappa | Macro F1 | "
        "ECE | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for judge in summary.judges:
        ece = "not computed" if judge.ece is None else f"{judge.ece:.3f}"
        lines.append(
            f"| {judge.name} | {judge.accuracy:.3f} | "
            f"{judge.accuracy_ci[0]:.3f} to {judge.accuracy_ci[1]:.3f} | "
            f"{judge.kappa:.3f} | {judge.macro_f1:.3f} | {ece} | "
            f"{judge.verdict} |")
    for judge in summary.judges:
        for warning in judge.warnings:
            lines += ["", f"Warning ({judge.name}): {warning}."]
    return "\n".join(lines) + "\n"
