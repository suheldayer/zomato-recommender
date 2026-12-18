"""Compare two eval results files (eval.md §7.2).

    python -m tests.eval.compare results/BASELINE.json results/CANDIDATE.json

Shows each summary metric side by side and flags drops bigger than run-to-run noise
(3 points on rates, 0.2 on 1–5 means). Exit code 1 if a hard metric dropped below 100%
or a quality metric dropped by more than the noise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

NOISE_RATE = 0.03
NOISE_MEAN = 0.2
LOWER_IS_BETTER = ("O1_", "O2_", "O3_", "O4_", "O5_")
HARD_PREFIXES = ("H", "E_")


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare(base: dict, new: dict) -> tuple[list[str], bool]:
    lines, ok = [], True
    b, n = base["summary"], new["summary"]
    for label in ("model", "effort", "max_candidates", "prompt_version", "dataset_version"):
        if base["config"].get(label) != new["config"].get(label):
            lines.append(
                f"config {label}: {base['config'].get(label)} -> {new['config'].get(label)}"
            )
    lines.append(f"{'metric':34} {'base':>10} {'new':>10}  note")
    for key in sorted(set(b) | set(n)):
        x, y = b.get(key), n.get(key)
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)) or key == "runs":
            continue
        if isinstance(x, bool) or isinstance(y, bool):
            continue
        note = ""
        if key.startswith(HARD_PREFIXES) and y < 1.0:
            note, ok = "HARD METRIC BELOW 100%", False
        elif not key.startswith(LOWER_IS_BETTER):
            noise = NOISE_MEAN if "mean" in key else NOISE_RATE
            if y < x - noise:
                note, ok = "worse (beyond noise)", False
            elif y > x + noise:
                note = "better"
        elif y > x * 1.1 and y - x > 0:
            note = "higher"
        elif y < x * 0.9:
            note = "lower"
        lines.append(f"{key:34} {x:>10} {y:>10}  {note}")
    lines.append(f"\npassed: {b.get('passed')} -> {n.get('passed')}")
    return lines, ok


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    lines, ok = compare(load(argv[0]), load(argv[1]))
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
