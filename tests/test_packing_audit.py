"""Tests for the sequence packing isolation audit."""

import random
import unittest

from agent_eval import (
    PackedSequence,
    PackingThresholds,
    audit_packing,
    boundaries_needed_for_leak_tolerance,
    document_segments,
    expected_cu_seqlens,
    expected_position_ids,
    packing_markdown,
)

EOS = 2
BOS = 1


def make_pack(index, fault=None, docs=4, padding=0, prompt_mask=False,
              seed=7):
    rng = random.Random(seed + index)
    lengths = [rng.randint(40, 90) for _ in range(docs)]
    document_ids = []
    token_ids = []
    for doc, length in enumerate(lengths):
        document_ids.extend([doc] * length)
        tokens = [rng.randint(10, 5000) for _ in range(length)]
        tokens[0] = BOS
        tokens[-1] = EOS if fault != "missing_eos" else 99
        token_ids.extend(tokens)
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
    labels = list(token_ids)
    for start in starts[1:]:
        if fault != "boundary_labels":
            labels[start] = -100
    if prompt_mask:
        for start, length in zip(starts, lengths):
            for position in range(start, start + length // 4):
                labels[position] = -100
    if fault == "shifted_labels":
        labels = labels[1:] + [-100]
    if fault == "merged_cu":
        cu_seqlens = (0, total)
    elif fault == "extra_cu":
        cu_seqlens = tuple(sorted(starts + [starts[1] + 5, total]))
    elif fault == "missing_cu":
        cu_seqlens = None
    else:
        cu_seqlens = tuple(starts + [total])
    if fault == "interleaved":
        first = lengths[0]
        document_ids = (document_ids[:first - 5]
                        + document_ids[first:first + lengths[1]]
                        + document_ids[first - 5:first]
                        + document_ids[first + lengths[1]:])
        position_ids = []
        run = 0
        previous = None
        for doc in document_ids:
            run = 0 if doc != previous else run + 1
            position_ids.append(run)
            previous = doc
        labels = list(token_ids)
        for position in range(1, total):
            if document_ids[position] != document_ids[position - 1]:
                labels[position] = -100
        cu_seqlens = None
    if fault == "padding_middle":
        document_ids = document_ids[:10] + [-1] * 4 + document_ids[10:]
        position_ids = position_ids[:10] + [0] * 4 + position_ids[10:]
        labels = labels[:10] + [-100] * 4 + labels[10:]
        token_ids = token_ids[:10] + [0] * 4 + token_ids[10:]
        cu_seqlens = None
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


def make_batch(fault=None, packs=16, **kwargs):
    return [make_pack(index, fault=fault, **kwargs)
            for index in range(packs)]


class CleanPackTests(unittest.TestCase):
    def test_clean_packs_read_isolated(self):
        summary = audit_packing("run", make_batch(),
                                attention_mode="both",
                                require_eos=True, eos_token_id=EOS,
                                require_bos=True, bos_token_id=BOS)
        self.assertEqual(summary.verdict, "isolated")
        self.assertEqual(summary.sequences, 16)
        self.assertEqual(summary.documents, 64)
        self.assertEqual(summary.boundaries, 48)
        self.assertEqual(summary.position_errors, 0)
        self.assertEqual(summary.boundary_label_leaks, 0)
        self.assertEqual(summary.sequences_with_faults, 0)

    def test_prompt_mask_and_padding_are_not_leaks(self):
        summary = audit_packing(
            "run", make_batch(padding=8, prompt_mask=True),
            attention_mode="both", require_eos=True, eos_token_id=EOS)
        self.assertEqual(summary.verdict, "isolated")
        self.assertGreater(summary.padding_fraction, 0.0)
        self.assertLess(summary.supervised_fraction, 0.85)

    def test_position_ids_mode_needs_no_cu_seqlens(self):
        summary = audit_packing("run", make_batch("missing_cu"),
                                attention_mode="position_ids")
        self.assertEqual(summary.verdict, "isolated")
        self.assertEqual(summary.cu_seqlens_missing_sequences, 16)

    def test_first_token_label_is_not_a_boundary_leak(self):
        rows = make_batch()
        self.assertNotEqual(rows[0].labels[0], -100)
        summary = audit_packing("run", rows, attention_mode="both")
        self.assertEqual(summary.boundary_label_leaks, 0)


class LeakTests(unittest.TestCase):
    def test_continuous_positions_read_leaky(self):
        summary = audit_packing("run", make_batch("continuous_positions"),
                                attention_mode="both")
        self.assertEqual(summary.verdict, "leaky")
        self.assertGreater(summary.position_error_fraction, 0.5)
        self.assertGreater(summary.max_position_offset_error, 100)
        self.assertTrue(any("do not restart" in reason
                            for reason in summary.reasons))

    def test_boundary_labels_read_leaky(self):
        summary = audit_packing("run", make_batch("boundary_labels"),
                                attention_mode="both")
        self.assertEqual(summary.verdict, "leaky")
        self.assertEqual(summary.boundary_label_leaks, 48)
        self.assertEqual(summary.boundary_label_leak_fraction, 1.0)

    def test_merged_cu_seqlens_read_leaky(self):
        summary = audit_packing("run", make_batch("merged_cu"),
                                attention_mode="cu_seqlens")
        self.assertEqual(summary.verdict, "leaky")
        self.assertEqual(summary.cu_seqlens_merged_boundaries, 48)
        self.assertEqual(summary.cu_seqlens_extra_boundaries, 0)

    def test_extra_cu_boundary_reads_leaky(self):
        summary = audit_packing("run", make_batch("extra_cu"),
                                attention_mode="cu_seqlens")
        self.assertEqual(summary.verdict, "leaky")
        self.assertEqual(summary.cu_seqlens_extra_boundaries, 16)

    def test_interleaved_documents_read_leaky(self):
        summary = audit_packing("run", make_batch("interleaved"),
                                attention_mode="position_ids")
        self.assertEqual(summary.verdict, "leaky")
        self.assertEqual(summary.interleaved_documents, 16)
        self.assertEqual(summary.boundary_label_leaks, 0)

    def test_missing_eos_reads_leaky_when_claimed(self):
        summary = audit_packing("run", make_batch("missing_eos"),
                                attention_mode="both",
                                require_eos=True, eos_token_id=EOS)
        self.assertEqual(summary.verdict, "leaky")
        self.assertEqual(summary.missing_eos_documents, 64)

    def test_missing_eos_is_silent_when_not_claimed(self):
        summary = audit_packing("run", make_batch("missing_eos"),
                                attention_mode="both")
        self.assertEqual(summary.verdict, "isolated")
        self.assertEqual(summary.missing_eos_documents, 0)

    def test_shifted_labels_read_leaky(self):
        summary = audit_packing("run", make_batch("shifted_labels"),
                                attention_mode="both")
        self.assertEqual(summary.verdict, "leaky")
        self.assertGreater(summary.label_token_mismatches, 1000)

    def test_padding_in_the_middle_reads_leaky(self):
        summary = audit_packing("run", make_batch("padding_middle"),
                                attention_mode="position_ids")
        self.assertEqual(summary.verdict, "leaky")
        self.assertGreater(summary.padding_faults, 0)

    def test_padding_bound_gates_only_when_claimed(self):
        rows = make_batch(padding=200)
        ungated = audit_packing("run", rows, attention_mode="both")
        self.assertEqual(ungated.verdict, "isolated")
        gated = audit_packing(
            "run", rows, attention_mode="both",
            thresholds=PackingThresholds(max_padding_fraction=0.10))
        self.assertEqual(gated.verdict, "leaky")
        self.assertGreater(gated.padding_fraction, 0.10)

    def test_leak_beats_thin_evidence(self):
        summary = audit_packing("run", make_batch("boundary_labels",
                                                  packs=2),
                                attention_mode="both")
        self.assertEqual(summary.verdict, "leaky")


class UnknownTests(unittest.TestCase):
    def test_one_document_per_pack_proves_nothing(self):
        summary = audit_packing("run", make_batch(docs=1),
                                attention_mode="both")
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.boundaries, 0)

    def test_undeclared_attention_mode_reads_unknown(self):
        summary = audit_packing("run", make_batch())
        self.assertEqual(summary.verdict, "unknown")
        self.assertTrue(any("not declared" in reason
                            for reason in summary.reasons))

    def test_missing_cu_seqlens_reads_unknown_in_cu_mode(self):
        summary = audit_packing("run", make_batch("missing_cu"),
                                attention_mode="cu_seqlens")
        self.assertEqual(summary.verdict, "unknown")

    def test_three_packs_read_unknown(self):
        summary = audit_packing("run", make_batch(packs=3),
                                attention_mode="both")
        self.assertEqual(summary.verdict, "unknown")

    def test_separator_claim_without_token_ids_reads_unknown(self):
        rows = [PackedSequence(row.sequence_id, row.document_ids,
                               row.position_ids, row.labels,
                               cu_seqlens=row.cu_seqlens)
                for row in make_batch()]
        summary = audit_packing("run", rows, attention_mode="both",
                                require_eos=True, eos_token_id=EOS)
        self.assertEqual(summary.verdict, "unknown")

    def test_no_supervised_tokens_reads_unknown(self):
        rows = [PackedSequence(row.sequence_id, row.document_ids,
                               row.position_ids,
                               tuple([-100] * row.tokens),
                               cu_seqlens=row.cu_seqlens)
                for row in make_batch()]
        summary = audit_packing("run", rows, attention_mode="both")
        self.assertEqual(summary.verdict, "unknown")
        self.assertEqual(summary.supervised_tokens, 0)


class HelperTests(unittest.TestCase):
    def test_document_segments(self):
        self.assertEqual(document_segments((0, 0, 1, 1, 1, -1, -1)),
                         ((0, 0, 2), (1, 2, 5)))

    def test_expected_position_ids_restart(self):
        self.assertEqual(expected_position_ids((0, 0, 0, 1, 1, -1)),
                         (0, 1, 2, 0, 1, 0))

    def test_expected_cu_seqlens(self):
        self.assertEqual(expected_cu_seqlens((0, 0, 1, 1, 1, -1)),
                         (0, 2, 5))

    def test_boundaries_needed(self):
        # Zero leaks in 299 boundaries bounds the rate under 1 percent
        # at 95 percent confidence.
        self.assertEqual(boundaries_needed_for_leak_tolerance(0.01), 299)
        self.assertLess(boundaries_needed_for_leak_tolerance(0.05), 299)

    def test_markdown_names_verdict_and_counts(self):
        summary = audit_packing("run", make_batch("boundary_labels"),
                                attention_mode="both")
        text = packing_markdown(summary)
        self.assertIn("leaky", text)
        self.assertIn("48 of 48", text)

    def test_worst_sequences_name_faulty_packs(self):
        rows = make_batch()
        rows[3] = make_pack(3, fault="boundary_labels")
        summary = audit_packing("run", rows, attention_mode="both")
        self.assertEqual(summary.verdict, "leaky")
        self.assertEqual(summary.sequences_with_faults, 1)
        self.assertEqual(summary.worst_sequences[0].sequence_id, "pack-3")
        self.assertEqual(summary.worst_sequences[0].boundary_label_leaks, 3)


class ValidationTests(unittest.TestCase):
    def test_mismatched_lengths_raise(self):
        with self.assertRaises(ValueError):
            PackedSequence("pack", (0, 0, 1), (0, 1), (5, 6, 7))

    def test_bad_label_raises(self):
        with self.assertRaises(ValueError):
            PackedSequence("pack", (0, 0), (0, 1), (5, -50))

    def test_all_padding_raises(self):
        with self.assertRaises(ValueError):
            PackedSequence("pack", (-1, -1), (0, 0), (-100, -100))

    def test_duplicate_sequence_ids_raise(self):
        rows = make_batch(packs=2)
        rows[1] = rows[0]
        with self.assertRaises(ValueError):
            audit_packing("run", rows, attention_mode="both")

    def test_bad_attention_mode_raises(self):
        with self.assertRaises(ValueError):
            audit_packing("run", make_batch(), attention_mode="mask")

    def test_require_eos_without_token_raises(self):
        with self.assertRaises(ValueError):
            audit_packing("run", make_batch(), attention_mode="both",
                          require_eos=True)

    def test_bad_thresholds_raise(self):
        with self.assertRaises(ValueError):
            PackingThresholds(max_padding_fraction=1.5)
        with self.assertRaises(ValueError):
            PackingThresholds(min_boundaries=0)


if __name__ == "__main__":
    unittest.main()
