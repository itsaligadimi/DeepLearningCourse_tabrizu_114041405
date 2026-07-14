"""
Manual XO dataset generator (stdlib only).

Uses the drawing window (`xo_draw_app.py`) to collect samples and save them to CSV:
    p0,p1,...,p(N*N-1),label

This file is standalone and can be run directly.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence

# Allow running this file from any working directory (so imports like `tools...` work)
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.xo_draw_app import run_draw_app


def _ensure_header(path: str, n_features: int) -> None:
    """
    Ensure the CSV exists and has the expected header. If it doesn't exist, create it.
    """
    header = [f"p{i}" for i in range(n_features)] + ["label"]
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
        return

    # If file exists but is empty, write header
    if os.path.getsize(path) == 0:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
        return


def append_row(path: str, flat: Sequence[int], label: str) -> None:
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([int(v) for v in flat] + [label])


def count_rows(path: str) -> int:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0
    with open(path, "r", newline="") as f:
        # subtract header
        return max(0, sum(1 for _ in f) - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual XO dataset generator (draw -> append to CSV).")
    parser.add_argument(
        "--out",
        type=str,
        default="data/xo/data/manual_full.csv",
        help="Output CSV file path.",
    )
    parser.add_argument("--grid-size", type=int, default=10, help="Grid size N (NxN).")
    parser.add_argument("--label", type=str, default="", help="Default label prefilled in the window.")
    parser.add_argument("--count", type=int, default=0, help="How many samples to collect (0 = until cancelled).")
    args = parser.parse_args()

    n_features = args.grid_size * args.grid_size
    _ensure_header(args.out, n_features=n_features)

    print(f"Output: {args.out}")
    print("Draw a sample and press Submit to append it to the CSV.")
    print("Close the window / press Esc to stop.\n")

    collected = 0
    while True:
        if args.count and collected >= args.count:
            break

        try:
            sub = run_draw_app(
                grid_size=args.grid_size,
                label=args.label,
                show_label=True,
                require_label=True,
                title=f"Manual dataset generator ({args.grid_size}x{args.grid_size}) — collected {count_rows(args.out)}",
            )
        except KeyboardInterrupt:
            break

        # Listener behavior: on submit, append to CSV
        append_row(args.out, sub.flat, sub.label)
        collected += 1
        print(f"Saved sample #{collected} (label={sub.label!r}). Total rows now: {count_rows(args.out)}")

    print("\nDone.")


if __name__ == "__main__":
    main()


