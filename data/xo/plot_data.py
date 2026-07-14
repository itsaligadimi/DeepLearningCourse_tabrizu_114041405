"""
XO dataset demo plotting (matplotlib).

Creates exactly TWO output files:
- one image with 50 random samples from the automatic dataset
- one image with 50 random samples from the manual dataset

Each output image contains all 50 samples in a grid of 5x10.
"""

from __future__ import annotations

import csv
import os
import random
from typing import List, Sequence, Tuple


def _read_xo_csv(path: str) -> Tuple[List[List[int]], List[str]]:
    """
    Read a CSV in the format: p0..pN,label (N = grid_size*grid_size - 1).
    Returns (data, labels) where each row is a flat list of ints.
    """
    data: List[List[int]] = []
    labels: List[str] = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return data, labels

        p_cols = [c for c in reader.fieldnames if c and c.startswith("p")]
        # ensure p0..pN ordering
        p_cols.sort(key=lambda s: int(s[1:]) if s[1:].isdigit() else 10**9)

        if "label" not in (reader.fieldnames or []):
            raise ValueError(f"Missing 'label' column in {path}")

        for row in reader:
            x = [int(row[c]) for c in p_cols]
            y = str(row["label"])
            data.append(x)
            labels.append(y)
    return data, labels


def _grid_size_from_flat(flat_len: int) -> int:
    n = int(flat_len ** 0.5)
    if n * n != flat_len:
        raise ValueError(f"Flat length {flat_len} is not a perfect square")
    return n


def _plot_50_grid(
    samples: Sequence[Tuple[List[int], str]],
    *,
    title: str,
    out_path: str,
    cols: int = 10,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError(
            "matplotlib is required for plotting. Install it then re-run.\n"
            "Example: `python -m pip install matplotlib`"
        ) from e

    if not samples:
        raise ValueError("No samples to plot.")

    n = _grid_size_from_flat(len(samples[0][0]))
    rows = (len(samples) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.6))
    if rows == 1:
        axes = [axes]  # type: ignore[assignment]

    for i in range(rows * cols):
        ax = axes[i // cols][i % cols] if rows > 1 else axes[i % cols]  # type: ignore[index]
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)

        if i >= len(samples):
            ax.axis("off")
            continue

        flat, label = samples[i]
        # convert {-1, 1} -> {0, 1} if needed (keeps normal 0/1 unchanged)
        pix = [0 if int(v) <= 0 else 1 for v in flat]
        grid = [pix[r * n : (r + 1) * n] for r in range(n)]

        ax.imshow(grid, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(str(label), fontsize=10)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    # ---- Simple demo config (edit these constants if you want) ----
    SEED = 1
    N_SAMPLES = 50
    AUTOMATIC_CSV = "data/xo/data/automatic_full.csv"
    MANUAL_CSV = "data/xo/data/manual_full.csv"
    OUT_DIR = "data/xo/demo"
    OUT_AUTOMATIC = os.path.join(OUT_DIR, "automatic_50.png")
    OUT_MANUAL = os.path.join(OUT_DIR, "manual_50.png")
    COLS = 10  # 10 columns => 5 rows for 50 samples
    # --------------------------------------------------------------

    random.seed(SEED)

    auto_x, auto_y = _read_xo_csv(AUTOMATIC_CSV)
    man_x, man_y = _read_xo_csv(MANUAL_CSV)

    if not auto_x:
        raise SystemExit(f"No samples found in automatic dataset: {AUTOMATIC_CSV}")
    if not man_x:
        raise SystemExit(f"No samples found in manual dataset: {MANUAL_CSV}")

    n_auto = min(N_SAMPLES, len(auto_x))
    n_man = min(N_SAMPLES, len(man_x))

    auto_idxs = random.sample(range(len(auto_x)), n_auto)
    man_idxs = random.sample(range(len(man_x)), n_man)

    auto_samples = [(auto_x[i], auto_y[i]) for i in auto_idxs]
    man_samples = [(man_x[i], man_y[i]) for i in man_idxs]

    # Exactly two output files:
    _plot_50_grid(
        auto_samples,
        title=f"Automatic dataset — {n_auto} random samples",
        out_path=OUT_AUTOMATIC,
        cols=COLS,
    )
    _plot_50_grid(
        man_samples,
        title=f"Manual dataset — {n_man} random samples",
        out_path=OUT_MANUAL,
        cols=COLS,
    )

    print("Saved demo images:")
    print(f"- {OUT_AUTOMATIC}")
    print(f"- {OUT_MANUAL}")