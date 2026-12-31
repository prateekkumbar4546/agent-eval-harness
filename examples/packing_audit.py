"""Packing isolation audit on constructed packed training sequences.

Seeded packs of four documents each: what a packer hands the trainer
against the isolation a packed run claims. The packs are constructed;
nothing here tokenised text or trained a model. The question is only
whether positions, labels, and the recorded attention artifact keep
documents from bleeding into each other inside a pack.

    PYTHONPATH=src python3 examples/packing_audit.py
"""

import random

from agent_eval import PackedSequence, audit_packing

rng = random.Random(7)
PACKS = 16
DOCS_PER_PACK = 4
EOS = 2


def make_pack(index, fault=None, docs=DOCS_PER_PACK, padding=0,
              prompt_mask=False):
    lengths = [rng.randint(40, 90) for _ in range(docs)]
    document_ids = []
    token_ids = []
    for doc, length in enumerate(lengths):
        document_ids.extend([doc] * length)
        tokens = [rng.randint(10, 5000) for _ in range(length)]
        tokens[-1] = EOS if fault != "missing_eos" else 99
        token_ids.extend(tokens)
    if fault == "interleaved":
        # Move the tail of the first document behind the second.
        first = lengths[0]
        document_ids = (document_ids[:first - 5]
                        + document_ids[first:first + lengths[1]]
                        + document_ids[first - 5:first]
                        + document_ids[first + lengths[1]:])
    starts = []
    offset = 0
    for length in lengths:
        starts.append(offset)
        offset += length
    total = offset
    if fault == "continuous_positions":
        position_ids = list(range(total))
    else:
        position_ids = []
        for length in lengths:
            position_ids.extend(range(length))
        if fault == "interleaved":
            position_ids = list(range(total))
            # Restart only where the recorded segments restart is not
            # the fault under test; keep positions honest per segment.
            position_ids = []
            run = 0
            previous = None
            for doc in document_ids:
                run = 0 if doc != previous else run + 1
                position_ids.append(run)
                previous = doc
    labels = list(token_ids)
    for start in starts[1:]:
        if fault != "boundary_labels":
            labels[start] = -100
    if prompt_mask:
        # A prompt mask inside each document is a training choice,
        # not a leak: mask the first quarter of every document.
        for start, length in zip(starts, lengths):
            for position in range(start, start + length // 4):
                labels[position] = -100
    if fault == "interleaved":
        # Mask every recorded segment start, so interleaving is the
        # only fault under test.
        for position in range(1, total):
            if document_ids[position] != document_ids[position - 1]:
                labels[position] = -100
    if fault == "shifted_labels":
        labels = labels[1:] + [-100]
    if fault == "merged_cu":
        cu_seqlens = (0, total)
    elif fault == "interleaved":
        cu_seqlens = None
    else:
        cu_seqlens = tuple(starts + [total])
    if padding:
        document_ids.extend([-1] * padding)
        position_ids.extend([0] * padding)
        labels.extend([-100] * padding)
        token_ids.extend([0] * padding)
    return PackedSequence(
        sequence_id=f"pack-{index}",
        document_ids=tuple(document_ids),
        position_ids=tuple(position_ids),
        labels=tuple(labels),
        token_ids=tuple(token_ids),
        cu_seqlens=cu_seqlens)


def make_batch(fault=None, packs=PACKS, **kwargs):
    return [make_pack(index, fault=fault, **kwargs)
            for index in range(packs)]


scenarios = [
    # Clean near misses: exact isolation, then the same packs with a
    # prompt mask and a padded suffix, which are choices, not leaks.
    ("clean packs, cu_seqlens recorded", make_batch(),
     dict(attention_mode="both", require_eos=True, eos_token_id=EOS)),
    ("clean packs, prompt mask and padding",
     make_batch(padding=8, prompt_mask=True),
     dict(attention_mode="both", require_eos=True, eos_token_id=EOS)),
    # Planted faults, one isolation at a time.
    ("positions never restart", make_batch("continuous_positions"),
     dict(attention_mode="both")),
    ("boundary labels left supervised", make_batch("boundary_labels"),
     dict(attention_mode="both")),
    ("cu_seqlens spans the whole pack", make_batch("merged_cu"),
     dict(attention_mode="cu_seqlens")),
    ("document tail interleaved", make_batch("interleaved"),
     dict(attention_mode="position_ids")),
    ("documents missing end of sequence", make_batch("missing_eos"),
     dict(attention_mode="both", require_eos=True, eos_token_id=EOS)),
    ("labels shifted against inputs", make_batch("shifted_labels"),
     dict(attention_mode="both")),
    # Evidence that proves nothing reads unknown.
    ("one document per pack", make_batch(docs=1),
     dict(attention_mode="both")),
    ("attention mode not declared", make_batch(), dict()),
    ("three packs only", make_batch(packs=3),
     dict(attention_mode="both")),
]

for name, rows, overrides in scenarios:
    summary = audit_packing(name, rows, **overrides)
    print(f"{name:<40} {summary.verdict:<9} "
          f"boundaries {summary.boundaries}, "
          f"position errors {summary.position_errors}, "
          f"boundary leaks {summary.boundary_label_leaks}, "
          f"merged {summary.cu_seqlens_merged_boundaries}, "
          f"padding {summary.padding_fraction:.4f}")
    for reason in summary.reasons[:1]:
        print(f"    {reason}")
