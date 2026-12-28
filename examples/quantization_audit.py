"""Quantization audit on constructed paired numbers.

Three quantized checkpoints against the same reference, each item
run on both sides with a slice label and per-item latencies. The
first is twice as fast and half the size with quality intact. The
second is faster still and its headline drop looks small, but the
arithmetic slice collapses. The third keeps quality and is neither
faster nor meaningfully smaller, so it carries quantization risk
for no return.

The numbers are constructed to show the arithmetic. Nothing here
ran or quantized a model.

    PYTHONPATH=src python3 examples/quantization_audit.py
"""

from agent_eval import QuantizedProbe, audit_quantization, quantization_markdown


def build(spec, ref_ms=100.0, quant_ms=50.0):
    rows = []
    i = 0
    for slice_name, both_pass, ref_only, quant_only, both_fail in spec:
        for count, ref, quant in (
                (both_pass, True, True), (ref_only, True, False),
                (quant_only, False, True), (both_fail, False, False)):
            for _ in range(count):
                rows.append(QuantizedProbe(
                    f"i{i}", slice_name, ref, quant, ref_ms, quant_ms,
                    True))
                i += 1
    return rows


steady = [("arithmetic", 270, 6, 6, 18), ("code", 270, 6, 6, 18)]
slice_collapse = [("arithmetic", 65, 30, 0, 5),
                  ("code", 200, 0, 0, 0),
                  ("chat", 95, 0, 5, 0)]

for name, rows, quant_ms, ref_bytes, quant_bytes in (
        ("int8-steady", build(steady), 50.0, 16_000, 8_000),
        ("int4-slice-collapse", build(slice_collapse, quant_ms=33.0),
         33.0, 16_000, 4_000),
        ("int8-no-benefit", build(steady, quant_ms=100.0),
         100.0, 16_000, 15_000)):
    print(quantization_markdown(audit_quantization(
        "fp16-reference", name, rows,
        reference_bytes=ref_bytes, quantized_bytes=quant_bytes)))
