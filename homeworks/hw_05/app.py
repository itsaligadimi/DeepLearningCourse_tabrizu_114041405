from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

# Allow running this file from any working directory (so imports like `tools...` work)
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.nn.nn import InputLayer, Layer, Network
from tools.nn.activation_functions import sigmoid
from tools.xo_draw_app import draw_live_sample
from tools.plot import _plot_50_grid


Matrix = List[List[float]]  # 1xN in this homework
Dataset = Tuple[List[Matrix], List[Matrix]]


def _sorted_p_cols(fieldnames: Sequence[str]) -> List[str]:
    p_cols = [c for c in fieldnames if c and c.startswith("p")]
    p_cols.sort(key=lambda s: int(s[1:]) if s[1:].isdigit() else 10**9)
    return p_cols


def _one_hot_label(label: str) -> Matrix:
    lbl = label.strip().lower()
    if lbl in {"x", "1", "true"}:
        return [[1.0, 0.0]]
    if lbl in {"o", "0", "false"}:
        return [[0.0, 1.0]]
    raise ValueError(f"Unknown label: {label!r} (expected 'x' or 'o')")


def load_xo_csv(path: str) -> tuple[Dataset, int, str]:
    """
    Load XO CSV in the format: p0..pN,label (usually N=99 for 10x10).

    Returns:
      (inputs, targets), n_features, encoding

    encoding:
      - "bipolar" if the CSV contains negative values (typically -1/1)
      - "binary" otherwise (0/1)
    """
    inputs: List[Matrix] = []
    targets: List[Matrix] = []
    min_v: float | None = None

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV / missing header: {path}")
        if "label" not in reader.fieldnames:
            raise ValueError(f"Missing 'label' column in {path}")

        p_cols = _sorted_p_cols(reader.fieldnames)
        if not p_cols:
            raise ValueError(f"No p0..pN feature columns found in {path}")

        for row in reader:
            x = [float(row[c]) for c in p_cols]
            y = _one_hot_label(str(row["label"]))
            inputs.append([x])   # 1xN matrix
            targets.append(y)    # 1x2 matrix
            if x:
                cur_min = min(x)
                min_v = cur_min if min_v is None else min(min_v, cur_min)

    encoding = "bipolar" if (min_v is not None and min_v < 0) else "binary"
    return (inputs, targets), len(inputs[0][0]), encoding


def split_dataset(
    inputs: List[Matrix],
    targets: List[Matrix],
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[Dataset, Dataset, Dataset]:
    if len(inputs) != len(targets):
        raise ValueError("inputs and targets must have same length")
    if not (0 < train_ratio < 1) or not (0 < val_ratio < 1) or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be in (0,1) and sum to < 1")

    idxs = list(range(len(inputs)))
    rng = random.Random(seed)
    rng.shuffle(idxs)

    n = len(idxs)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    def _take(id_list: List[int]) -> Dataset:
        return ([inputs[i] for i in id_list], [targets[i] for i in id_list])

    train = _take(idxs[:train_end])
    val = _take(idxs[train_end:val_end])
    test = _take(idxs[val_end:])
    return train, val, test


def predict_label(net: Network, sample: Matrix) -> tuple[str, List[float]]:
    out = net.forward(sample)
    probs = [float(out[0][0]), float(out[0][1])]
    pred_idx = 0 if probs[0] >= probs[1] else 1
    return ("x" if pred_idx == 0 else "o"), probs


def main() -> None:
    parser = argparse.ArgumentParser(description="HW05 — Train an NN to classify XO (10x10) and optionally test via drawing app.")
    parser.add_argument("--data", type=str, default="data/xo/data/manual_full.csv", help="Path to XO CSV (p0..p99,label).")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--hidden", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", action="store_true", help="Show training/validation plots after training.")
    parser.add_argument("--live", action="store_true", help="After training, open a window to draw an input and predict.")
    args = parser.parse_args()

    (inputs, targets), n_features, encoding = load_xo_csv(args.data)
    print(f"Loaded {len(inputs)} samples from {args.data} (n_features={n_features}, encoding={encoding})")

    train, val, test = split_dataset(inputs, targets, seed=args.seed)
    print(f"Split -> train={len(train[0])} | val={len(val[0])} | test={len(test[0])}")

   # plot 50 samples
    plot_sample = [(train[0][i][0], str(train[1][i][0])) for i in range(50)]
    _plot_50_grid(
        plot_sample,
        title="testing",
        out_path="plot.png",
        cols=10
    )
    
    # build the network
    net = Network(
        [
            InputLayer(n_features),
            Layer(n_features, args.hidden, sigmoid()),
            Layer(args.hidden, 2, sigmoid()),
        ],
        learning_rate=args.lr,
        epochs=args.epochs,
        is_categorical=True
    )
    net.train(train, val, test)

    if args.plot:
        net.plot_history()

    if args.live:
        grid_size = int(n_features**0.5)
        if grid_size * grid_size != n_features:
            raise SystemExit(f"--live requires square features; got n_features={n_features}")

        print("\nLive mode: draw an X or O, submit, and I'll predict. Close window / Esc to stop.")
        while True:
            try:
                flat = draw_live_sample(grid_size=grid_size)
            except Exception as ex:
                print("Live mode cancelled.")
                print(ex)
                break

            # Match dataset encoding if needed
            if encoding == "binary":
                flat = [1 if int(v) > 0 else 0 for v in flat]

            pred, probs = predict_label(net, [list(map(float, flat))])
            print(f"pred={pred!r} probs=[x:{probs[0]:.3f}, o:{probs[1]:.3f}]")


if __name__ == "__main__":
    try:
        main()
    except:
        print("ERROR")