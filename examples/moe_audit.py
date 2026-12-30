"""Mixture of experts routing audit on constructed telemetry.

Four routers over eight experts: a balanced one, a collapsed one,
one whose aggregate is perfectly uniform while every domain slice
goes to a single expert, and a balanced one measured on too few
tokens to prove anything. The counts are constructed; nothing here
ran a model or a router.

    PYTHONPATH=src python3 examples/moe_audit.py
"""

from agent_eval import (
    RoutingWindow,
    audit_moe_routing,
    tokens_needed_for_share_tolerance,
)


def window(counts, slice_name="all", dropped=0):
    return RoutingWindow(
        layer="layer-4", tokens=sum(counts) + dropped,
        assignments=tuple(counts), dropped=dropped, slice=slice_name)


balanced = [window([1020, 980, 1010, 990, 1005, 995, 1015, 985])]
collapsed = [window([5200, 900, 700, 450, 300, 200, 150, 100])]
slice_collapsed = []
for expert in range(8):
    counts = [0] * 8
    counts[expert] = 2000
    slice_collapsed.append(window(counts, slice_name=f"domain-{expert}"))
thin = [window([55, 45, 52, 48, 50, 50, 51, 49])]
dropping = [window([1000] * 8, dropped=400)]

for name, rows in (("balanced", balanced),
                   ("collapsed", collapsed),
                   ("slice-collapsed", slice_collapsed),
                   ("thin evidence", thin),
                   ("dropping at capacity", dropping)):
    summary = audit_moe_routing(name, rows)
    layer = summary.layers[0]
    print(f"{name:<22} {summary.verdict:<12} "
          f"effective experts {layer.effective_experts:.2f} of 8, "
          f"share ratios {layer.min_ratio:.2f} to "
          f"{layer.max_ratio:.2f}, dropped rate "
          f"{summary.dropped_rate:.4f}")
    for reason in summary.reasons[:2]:
        print(f"    {reason}")

print()
print("tokens to measure one uniform share of 8 experts within a "
      f"25 percent band: {tokens_needed_for_share_tolerance(8)}")
