import os
from typing import List, Sequence, Tuple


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