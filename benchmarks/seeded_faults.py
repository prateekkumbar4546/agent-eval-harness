"""Run the seeded-fault benchmark and write benchmarks/results.json.

    PYTHONPATH=src python3 benchmarks/seeded_faults.py
"""

import json
from pathlib import Path

from agent_eval import run_seeded_faults


def main() -> None:
    result = run_seeded_faults()
    out = Path(__file__).parent / "results.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"seeded faults: {result['caught']}/{result['total']} caught")
    if result["missed"]:
        print("missed:", result["missed"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
