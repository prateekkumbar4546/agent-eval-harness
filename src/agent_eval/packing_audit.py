"""Sequence packing isolation audit for training data pipelines.

Packing concatenates several documents into one training sequence so
no compute is wasted on padding. It is only equivalent to training on
the documents separately when three isolations hold at every document
boundary inside the pack. Attention must not cross the boundary,
which a varlen kernel enforces from ``cu_seqlens`` and some stacks
enforce by deriving block diagonal masks from restarted
``position_ids``. Position ids must restart at zero for each
document, or later documents train at positions they will never
occupy at inference. And the first token of each document after the
first must be masked out of the labels, because the shifted loss
predicts it from the last token of the previous document, teaching
the model to continue one document with another.

Each isolation fails quietly. A packer that forgets to restart
positions, emits ``cu_seqlens`` for the whole pack, or copies labels
straight from input ids still produces a falling loss and a full
batch. The damage shows up later as documents that bleed into each
other and quality that depends on what a document happened to be
packed next to.

This module audits the claim from caller supplied packed sequences.
Nothing here tokenises text or trains a model.

- Each ``PackedSequence`` carries per token ``document_ids`` (the
  document each token belongs to, ``-1`` for padding),
  ``position_ids``, and ``labels`` (``-100`` for masked positions,
  the usual ignore index), plus optional ``token_ids`` and
  ``cu_seqlens``. Documents must form contiguous segments; a
  document id that reappears after another document is interleaving,
  not packing.
- Position errors count non padding tokens whose position id is not
  the offset inside their document. Boundary label leaks count
  document starts after the first token whose label is supervised:
  under the standard shifted loss that label is predicted from the
  previous document. The first token of the pack is exempt because
  the shift drops it. Label and token mismatches, when token ids are
  supplied, catch labels shifted by one against the inputs.
- The caller declares how attention isolation is implemented:
  ``attention_mode="cu_seqlens"`` requires the recorded cumulative
  lengths to match the document boundaries exactly, merged or extra
  boundaries both failing; ``"position_ids"`` requires restarted
  positions to be the mask source, so position errors fail twice
  over; ``"both"`` requires both artifacts. With no mode declared,
  or ``cu_seqlens`` missing where the mode needs it, the verdict is
  ``unknown``: document ids alone do not prove what attention did.
- Optional separator claims: with ``require_eos`` every document
  must end on the end of sequence token, and with ``require_bos``
  every document must start on the beginning of sequence token.
  Claiming either without token ids reads ``unknown``.
- Padding must be a suffix with masked labels. The padding fraction
  is always reported, and fails the claim only when the caller sets
  ``max_padding_fraction``, because fill is an efficiency claim, not
  an isolation one.
- Thin evidence reads ``unknown``: too few packed sequences, or too
  few document boundaries inside them. Packs holding one document
  each contain no boundary at all and prove nothing about isolation,
  however clean they look. A proven leak reads ``leaky`` at any
  sample size; the floors only gate a clean verdict.

Verdicts: ``isolated`` when every invariant holds on enough
boundaries with the attention artifact recorded; ``leaky`` when any
invariant breaks; ``unknown`` on thin evidence, an undeclared or
unrecorded attention mode, separator claims without token ids, or
packs with no supervised tokens to audit.

Limits, stated plainly: the audit checks the recorded artifacts, not
the kernel. Correct ``cu_seqlens`` that the attention kernel ignores
still leak, and only a forward pass comparison catches that. It
cannot tell whether a document was truncated to fit the pack, whether
document ids were assigned correctly upstream, or whether masking
more than the boundary token (a prompt mask, say) was intended.
Thresholds are the caller claim about how much leakage their run
tolerates; the defaults allow none, because every invariant here is
exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

__all__ = [
    "ATTENTION_MODES",
    "PackedSequence",
    "PackingSequenceSummary",
    "PackingSummary",
    "PackingThresholds",
    "audit_packing",
    "boundaries_needed_for_leak_tolerance",
    "document_segments",
    "expected_cu_seqlens",
    "expected_position_ids",
    "packing_markdown",
]

VERDICTS = ("isolated", "leaky", "unknown")
ATTENTION_MODES = ("cu_seqlens", "position_ids", "both")
PADDING_DOCUMENT = -1
IGNORE_INDEX = -100


def _check_int_sequence(name: str, values: Any,
                        minimum: int) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of ints")
    out = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} entries must be ints, got {value!r}")
        if value < minimum:
            raise ValueError(
                f"{name} entries must be at least {minimum}, got {value}")
        out.append(value)
    return tuple(out)


@dataclass(frozen=True)
class PackedSequence:
    """One packed training sequence.

    ``document_ids`` names the document each token belongs to, with
    ``-1`` for padding. ``position_ids`` and ``labels`` are the arrays
    handed to the trainer; labels use ``-100`` for masked positions.
    ``token_ids`` and ``cu_seqlens`` are optional recorded artifacts:
    token ids enable label consistency and separator checks, and
    cumulative lengths are what a varlen attention kernel consumes.
    ``slice`` names the data slice; the default is the whole stream.
    """

    sequence_id: str
    document_ids: tuple[int, ...]
    position_ids: tuple[int, ...]
    labels: tuple[int, ...]
    token_ids: Optional[tuple[int, ...]] = None
    cu_seqlens: Optional[tuple[int, ...]] = None
    slice: str = "all"

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id:
            raise ValueError("sequence_id must be a non-empty string")
        if not isinstance(self.slice, str) or not self.slice:
            raise ValueError("slice must be a non-empty string")
        documents = _check_int_sequence(
            "document_ids", self.document_ids, PADDING_DOCUMENT)
        positions = _check_int_sequence("position_ids", self.position_ids, 0)
        labels = _check_int_sequence("labels", self.labels, IGNORE_INDEX)
        if not documents:
            raise ValueError("document_ids must be non-empty")
        if not (len(documents) == len(positions) == len(labels)):
            raise ValueError(
                "document_ids, position_ids, and labels must cover the "
                f"same tokens, got {len(documents)}, {len(positions)}, "
                f"and {len(labels)}")
        for label in labels:
            if label != IGNORE_INDEX and label < 0:
                raise ValueError(
                    f"labels entries must be -100 or a token id, got {label}")
        if all(doc == PADDING_DOCUMENT for doc in documents):
            raise ValueError("a packed sequence needs at least one document")
        object.__setattr__(self, "document_ids", documents)
        object.__setattr__(self, "position_ids", positions)
        object.__setattr__(self, "labels", labels)
        if self.token_ids is not None:
            tokens = _check_int_sequence("token_ids", self.token_ids, 0)
            if len(tokens) != len(documents):
                raise ValueError(
                    "token_ids must cover the same tokens as "
                    f"document_ids, got {len(tokens)} and {len(documents)}")
            object.__setattr__(self, "token_ids", tokens)
        if self.cu_seqlens is not None:
            cu = _check_int_sequence("cu_seqlens", self.cu_seqlens, 0)
            if len(cu) < 2:
                raise ValueError("cu_seqlens needs at least a start and end")
            object.__setattr__(self, "cu_seqlens", cu)

    @property
    def tokens(self) -> int:
        return len(self.document_ids)

    @property
    def document_tokens(self) -> int:
        return sum(1 for doc in self.document_ids
                   if doc != PADDING_DOCUMENT)


@dataclass(frozen=True)
class PackingThresholds:
    """Bounds for calling packed sequences isolated.

    The leak fractions default to zero because every invariant is
    exact: a restarted position either restarts or it does not.
    ``max_padding_fraction`` is unset by default, so fill is reported
    but not gated unless the caller claims it. ``min_sequences`` and
    ``min_boundaries`` are the evidence floors for a clean verdict;
    boundaries are the unit of evidence, since a pack with one
    document tests nothing.
    """

    max_position_error_fraction: float = 0.0
    max_boundary_label_leak_fraction: float = 0.0
    max_padding_fraction: Optional[float] = None
    min_sequences: int = 8
    min_boundaries: int = 24

    def __post_init__(self) -> None:
        for name in ("max_position_error_fraction",
                     "max_boundary_label_leak_fraction",
                     "max_padding_fraction"):
            value = getattr(self, name)
            if value is None:
                if name == "max_padding_fraction":
                    continue
                raise ValueError(f"{name} must be a number")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(float(value)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")
            object.__setattr__(self, name, float(value))
        for name in ("min_sequences", "min_boundaries"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int")
            if value < 1:
                raise ValueError(f"{name} must be at least 1")


@dataclass(frozen=True)
class PackingSequenceSummary:
    """Isolation accounting for one packed sequence."""

    sequence_id: str
    slice: str
    tokens: int
    documents: int
    boundaries: int
    supervised_tokens: int
    padding_tokens: int
    position_errors: int
    boundary_label_leaks: int
    label_token_mismatches: int
    interleaved_documents: int
    cu_seqlens_merged_boundaries: int
    cu_seqlens_extra_boundaries: int
    missing_eos_documents: int
    missing_bos_documents: int
    padding_faults: int

    @property
    def faults(self) -> int:
        return (self.position_errors + self.boundary_label_leaks
                + self.label_token_mismatches + self.interleaved_documents
                + self.cu_seqlens_merged_boundaries
                + self.cu_seqlens_extra_boundaries
                + self.missing_eos_documents + self.missing_bos_documents
                + self.padding_faults)


@dataclass(frozen=True)
class PackingSummary:
    name: str
    verdict: str
    attention_mode: Optional[str]
    sequences: int
    tokens: int
    document_tokens: int
    documents: int
    boundaries: int
    supervised_tokens: int
    supervised_fraction: float
    padding_tokens: int
    padding_fraction: float
    position_errors: int
    position_error_fraction: float
    max_position_offset_error: int
    boundary_label_leaks: int
    boundary_label_leak_fraction: float
    label_token_mismatches: int
    interleaved_documents: int
    cu_seqlens_merged_boundaries: int
    cu_seqlens_extra_boundaries: int
    cu_seqlens_missing_sequences: int
    missing_eos_documents: int
    missing_bos_documents: int
    padding_faults: int
    sequences_with_faults: int
    worst_sequences: tuple[PackingSequenceSummary, ...]
    reasons: tuple[str, ...]


def document_segments(
        document_ids: Sequence[int]) -> tuple[tuple[int, int, int], ...]:
    """Contiguous document segments as ``(document_id, start, end)``.

    Padding (``-1``) is not a document and forms no segment. A document
    id appearing in two segments is interleaving; the segments are
    still reported as they lie so the caller can see the split.
    """
    ids = _check_int_sequence("document_ids", document_ids, PADDING_DOCUMENT)
    segments: list[tuple[int, int, int]] = []
    start: Optional[int] = None
    current: Optional[int] = None
    for index, doc in enumerate(ids):
        if doc != current:
            if current is not None and current != PADDING_DOCUMENT:
                segments.append((current, start, index))  # type: ignore[arg-type]
            current = doc
            start = index
    if current is not None and current != PADDING_DOCUMENT:
        segments.append((current, start, len(ids)))  # type: ignore[arg-type]
    return tuple(segments)


def expected_position_ids(
        document_ids: Sequence[int]) -> tuple[int, ...]:
    """Position ids that restart at zero for every document segment.

    Padding positions are zero; nothing should attend to them and
    their position value carries no claim.
    """
    ids = _check_int_sequence("document_ids", document_ids, PADDING_DOCUMENT)
    out = [0] * len(ids)
    for _doc, start, end in document_segments(ids):
        for index in range(start, end):
            out[index] = index - start
    return tuple(out)


def expected_cu_seqlens(
        document_ids: Sequence[int]) -> tuple[int, ...]:
    """Cumulative lengths a varlen kernel needs for these documents.

    Starts at zero, lists every document start, and ends at the last
    document token, so padding is outside every segment.
    """
    segments = document_segments(document_ids)
    if not segments:
        raise ValueError("document_ids holds no document")
    return tuple([segments[0][1]]
                 + [start for _doc, start, _end in segments[1:]]
                 + [segments[-1][2]])


def boundaries_needed_for_leak_tolerance(
        tolerance: float, confidence: float = 0.95) -> int:
    """Boundaries to inspect with zero leaks to bound the leak rate.

    With no leaks in ``n`` independent boundaries, the leak rate is
    below ``tolerance`` at the stated confidence when
    ``(1 - tolerance) ** n <= 1 - confidence``. Boundaries inside one
    pack share a packer, so treat the result as a floor across packs,
    not a guarantee within one.
    """
    for name, value in (("tolerance", tolerance),
                        ("confidence", confidence)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number, got {value!r}")
        if not math.isfinite(float(value)) or not 0 < value < 1:
            raise ValueError(f"{name} must be in (0, 1), got {value!r}")
    return math.ceil(math.log(1.0 - confidence) / math.log(1.0 - tolerance))


def _summarise_sequence(
        row: PackedSequence,
        eos_token_id: Optional[int],
        bos_token_id: Optional[int],
) -> tuple[PackingSequenceSummary, int]:
    segments = document_segments(row.document_ids)
    expected_positions = expected_position_ids(row.document_ids)
    position_errors = 0
    max_offset_error = 0
    for index, doc in enumerate(row.document_ids):
        if doc == PADDING_DOCUMENT:
            continue
        error = abs(row.position_ids[index] - expected_positions[index])
        if error:
            position_errors += 1
            max_offset_error = max(max_offset_error, error)
    boundary_leaks = sum(
        1 for _doc, start, _end in segments
        if start > 0 and row.labels[start] != IGNORE_INDEX)
    mismatches = 0
    if row.token_ids is not None:
        mismatches = sum(
            1 for label, token in zip(row.labels, row.token_ids)
            if label != IGNORE_INDEX and label != token)
    seen: set[int] = set()
    interleaved = 0
    for doc, _start, _end in segments:
        if doc in seen:
            interleaved += 1
        seen.add(doc)
    merged = extra = 0
    if row.cu_seqlens is not None:
        expected = expected_cu_seqlens(row.document_ids)
        recorded = row.cu_seqlens
        merged = sum(1 for boundary in expected[1:-1]
                     if boundary not in recorded)
        extra = sum(1 for boundary in recorded
                    if boundary not in expected)
        if tuple(recorded) != tuple(sorted(set(recorded))):
            extra += 1
        if recorded[0] != expected[0] or recorded[-1] != expected[-1]:
            # A wrong span merges or invents coverage at the edges even
            # when every internal boundary happens to be present.
            extra += 1
    missing_eos = missing_bos = 0
    if row.token_ids is not None:
        if eos_token_id is not None:
            missing_eos = sum(
                1 for _doc, _start, end in segments
                if row.token_ids[end - 1] != eos_token_id)
        if bos_token_id is not None:
            missing_bos = sum(
                1 for _doc, start, _end in segments
                if row.token_ids[start] != bos_token_id)
    padding_tokens = row.tokens - row.document_tokens
    padding_faults = 0
    seen_padding = False
    for index, doc in enumerate(row.document_ids):
        if doc == PADDING_DOCUMENT:
            seen_padding = True
            if row.labels[index] != IGNORE_INDEX:
                padding_faults += 1
        elif seen_padding:
            padding_faults += 1
    supervised = sum(
        1 for doc, label in zip(row.document_ids[1:], row.labels[1:])
        if doc != PADDING_DOCUMENT and label != IGNORE_INDEX)
    summary = PackingSequenceSummary(
        sequence_id=row.sequence_id,
        slice=row.slice,
        tokens=row.tokens,
        documents=len(segments),
        boundaries=max(0, len(segments) - 1),
        supervised_tokens=supervised,
        padding_tokens=padding_tokens,
        position_errors=position_errors,
        boundary_label_leaks=boundary_leaks,
        label_token_mismatches=mismatches,
        interleaved_documents=interleaved,
        cu_seqlens_merged_boundaries=merged,
        cu_seqlens_extra_boundaries=extra,
        missing_eos_documents=missing_eos,
        missing_bos_documents=missing_bos,
        padding_faults=padding_faults)
    return summary, max_offset_error


def audit_packing(
        name: str,
        sequences: Sequence[PackedSequence],
        attention_mode: Optional[str] = None,
        require_eos: bool = False,
        eos_token_id: Optional[int] = None,
        require_bos: bool = False,
        bos_token_id: Optional[int] = None,
        thresholds: Optional[PackingThresholds] = None,
) -> PackingSummary:
    """Audit whether packed sequences keep documents isolated.

    ``attention_mode`` declares how attention isolation is enforced:
    ``"cu_seqlens"``, ``"position_ids"``, or ``"both"``. Leaving it
    unset reads ``unknown`` on otherwise clean packs, because the
    artifacts alone do not say what the kernel consumed.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    if attention_mode is not None and attention_mode not in ATTENTION_MODES:
        raise ValueError(
            f"attention_mode must be one of {ATTENTION_MODES} or None, "
            f"got {attention_mode!r}")
    for label, required, token in (("eos", require_eos, eos_token_id),
                                   ("bos", require_bos, bos_token_id)):
        if required and (isinstance(token, bool)
                         or not isinstance(token, int) or token < 0):
            raise ValueError(
                f"require_{label} needs a non-negative {label}_token_id")
    if isinstance(sequences, (str, bytes)) or not sequences:
        raise ValueError("sequences must be a non-empty sequence")
    rows = list(sequences)
    for row in rows:
        if not isinstance(row, PackedSequence):
            raise ValueError("sequences must hold PackedSequence rows")
    ids = [row.sequence_id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("sequence_id values must be unique")
    bounds = thresholds if thresholds is not None else PackingThresholds()
    if not isinstance(bounds, PackingThresholds):
        raise ValueError("thresholds must be a PackingThresholds")

    per_sequence = []
    max_offset_error = 0
    for row in rows:
        summary, offset_error = _summarise_sequence(
            row,
            eos_token_id if require_eos else None,
            bos_token_id if require_bos else None)
        per_sequence.append(summary)
        max_offset_error = max(max_offset_error, offset_error)

    tokens = sum(row.tokens for row in rows)
    document_tokens = sum(row.document_tokens for row in rows)
    documents = sum(item.documents for item in per_sequence)
    boundaries = sum(item.boundaries for item in per_sequence)
    supervised = sum(item.supervised_tokens for item in per_sequence)
    padding_tokens = tokens - document_tokens
    position_errors = sum(item.position_errors for item in per_sequence)
    boundary_leaks = sum(item.boundary_label_leaks for item in per_sequence)
    mismatches = sum(item.label_token_mismatches for item in per_sequence)
    interleaved = sum(item.interleaved_documents for item in per_sequence)
    merged = sum(item.cu_seqlens_merged_boundaries for item in per_sequence)
    extra = sum(item.cu_seqlens_extra_boundaries for item in per_sequence)
    cu_missing = sum(1 for row in rows if row.cu_seqlens is None)
    missing_eos = sum(item.missing_eos_documents for item in per_sequence)
    missing_bos = sum(item.missing_bos_documents for item in per_sequence)
    padding_faults = sum(item.padding_faults for item in per_sequence)
    position_error_fraction = position_errors / document_tokens
    leak_fraction = boundary_leaks / boundaries if boundaries else 0.0
    padding_fraction = padding_tokens / tokens

    leaks: list[str] = []
    if position_error_fraction > bounds.max_position_error_fraction:
        leaks.append(
            f"position ids do not restart at document boundaries: "
            f"{position_errors} of {document_tokens} document tokens "
            f"carry the wrong position (largest offset error "
            f"{max_offset_error}), so later documents train at "
            f"positions they never occupy alone")
    if leak_fraction > bounds.max_boundary_label_leak_fraction:
        leaks.append(
            f"boundary labels are supervised: {boundary_leaks} of "
            f"{boundaries} document starts keep their label, so the "
            f"shifted loss predicts each from the previous document")
    if mismatches:
        leaks.append(
            f"labels disagree with token ids at {mismatches} supervised "
            f"positions, which is the signature of labels shifted "
            f"against the inputs")
    if interleaved:
        leaks.append(
            f"{interleaved} document segments reappear after another "
            f"document inside a pack, so documents are interleaved "
            f"rather than packed")
    if merged:
        leaks.append(
            f"cu_seqlens merges {merged} document boundaries, so "
            f"attention crosses them inside the varlen kernel")
    if extra:
        leaks.append(
            f"cu_seqlens records {extra} boundaries the documents do "
            f"not have, so the recorded segments are not the documents")
    if missing_eos:
        leaks.append(
            f"{missing_eos} of {documents} documents do not end on the "
            f"end of sequence token the claim requires")
    if missing_bos:
        leaks.append(
            f"{missing_bos} of {documents} documents do not start on "
            f"the beginning of sequence token the claim requires")
    if padding_faults:
        leaks.append(
            f"padding is not a masked suffix: {padding_faults} padding "
            f"faults across the packs")
    if (bounds.max_padding_fraction is not None
            and padding_fraction > bounds.max_padding_fraction):
        leaks.append(
            f"padding fraction {padding_fraction:.4f} exceeds the "
            f"claimed fill bound {bounds.max_padding_fraction:.4f}")

    unknown: list[str] = []
    if len(rows) < bounds.min_sequences:
        unknown.append(
            f"only {len(rows)} packed sequences, below the evidence "
            f"floor of {bounds.min_sequences}")
    if boundaries < bounds.min_boundaries:
        unknown.append(
            f"only {boundaries} document boundaries inside the packs, "
            f"below the evidence floor of {bounds.min_boundaries}; "
            f"packs with one document test no isolation at all")
    if attention_mode is None:
        unknown.append(
            "attention mode is not declared, so nothing records "
            "whether cu_seqlens or restarted positions kept attention "
            "inside documents")
    elif attention_mode in ("cu_seqlens", "both") and cu_missing:
        unknown.append(
            f"cu_seqlens is missing on {cu_missing} of {len(rows)} "
            f"sequences the declared attention mode relies on")
    if (require_eos or require_bos) and any(
            row.token_ids is None for row in rows):
        unknown.append(
            "a separator claim is made but token ids are not recorded "
            "on every sequence, so document edges cannot be checked")
    if supervised == 0:
        unknown.append(
            "no supervised tokens after the shift, so there is no "
            "training signal whose isolation could be audited")

    if leaks:
        verdict = "leaky"
        reasons = tuple(leaks + unknown)
    elif unknown:
        verdict = "unknown"
        reasons = tuple(unknown)
    else:
        verdict = "isolated"
        reasons = (
            f"positions restart at all {boundaries} boundaries, "
            f"boundary labels are masked, and the declared "
            f"{attention_mode} attention artifact matches the "
            f"documents on {len(rows)} packs",)

    worst = tuple(sorted(
        per_sequence,
        key=lambda item: (-item.faults, item.sequence_id))[:5])
    return PackingSummary(
        name=name,
        verdict=verdict,
        attention_mode=attention_mode,
        sequences=len(rows),
        tokens=tokens,
        document_tokens=document_tokens,
        documents=documents,
        boundaries=boundaries,
        supervised_tokens=supervised,
        supervised_fraction=supervised / document_tokens,
        padding_tokens=padding_tokens,
        padding_fraction=padding_fraction,
        position_errors=position_errors,
        position_error_fraction=position_error_fraction,
        max_position_offset_error=max_offset_error,
        boundary_label_leaks=boundary_leaks,
        boundary_label_leak_fraction=leak_fraction,
        label_token_mismatches=mismatches,
        interleaved_documents=interleaved,
        cu_seqlens_merged_boundaries=merged,
        cu_seqlens_extra_boundaries=extra,
        cu_seqlens_missing_sequences=cu_missing,
        missing_eos_documents=missing_eos,
        missing_bos_documents=missing_bos,
        padding_faults=padding_faults,
        sequences_with_faults=sum(
            1 for item in per_sequence if item.faults),
        worst_sequences=worst,
        reasons=reasons)


def packing_markdown(summary: PackingSummary) -> str:
    """Markdown table for one packing isolation audit."""
    if not isinstance(summary, PackingSummary):
        raise ValueError("summary must be a PackingSummary")
    lines = [
        f"## Packing isolation: {summary.name}",
        "",
        f"Verdict: **{summary.verdict}** "
        f"(attention mode: {summary.attention_mode or 'not declared'})",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Packed sequences | {summary.sequences} |",
        f"| Documents | {summary.documents} |",
        f"| Document boundaries | {summary.boundaries} |",
        f"| Document tokens | {summary.document_tokens} |",
        f"| Supervised tokens | {summary.supervised_tokens} "
        f"({summary.supervised_fraction:.4f} of document tokens) |",
        f"| Padding fraction | {summary.padding_fraction:.4f} |",
        f"| Position errors | {summary.position_errors} "
        f"({summary.position_error_fraction:.4f}) |",
        f"| Boundary label leaks | {summary.boundary_label_leaks} "
        f"of {summary.boundaries} "
        f"({summary.boundary_label_leak_fraction:.4f}) |",
        f"| Label token mismatches | {summary.label_token_mismatches} |",
        f"| Interleaved document segments | "
        f"{summary.interleaved_documents} |",
        f"| cu_seqlens merged boundaries | "
        f"{summary.cu_seqlens_merged_boundaries} |",
        f"| cu_seqlens extra boundaries | "
        f"{summary.cu_seqlens_extra_boundaries} |",
        f"| Documents missing end of sequence | "
        f"{summary.missing_eos_documents} |",
        f"| Documents missing beginning of sequence | "
        f"{summary.missing_bos_documents} |",
        f"| Padding faults | {summary.padding_faults} |",
        "",
    ]
    lines.extend(f"- {reason}" for reason in summary.reasons)
    return "\n".join(lines) + "\n"
