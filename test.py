import argparse
import csv
import random
from typing import List, Tuple


def load_xo_csv(path: str) -> Tuple[List[List[int]], List[int]]:
    """
    Load XO CSV with columns p0..p99,label using only the standard library.
    Returns: (data, labels) where data is List[List[int]] and labels is List[int].
    """
    data: List[List[int]] = []
    labels: List[int] = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            x = [int(row[f"p{i}"]) for i in range(100)]
            y = int(row["label"])
            data.append(x)
            labels.append(y)
    return data, labels


def unflatten_10x10(flat: List[int]) -> List[List[int]]:
    if len(flat) != 100:
        raise ValueError(f"Expected 100 values, got {len(flat)}")
    return [flat[i * 10 : (i + 1) * 10] for i in range(10)]


def print_ascii(grid: List[List[int]], label: int) -> None:
    print(f"\nLabel: {'X' if label == 1 else 'O'} ({label})")
    for row in grid:
        print(" ".join("█" if v == 1 else "·" for v in row))


def show_tk(samples: List[Tuple[List[int], int]], cell_px: int = 10, cols: int = 10) -> None:
    """
    Graphically show samples using Tkinter (stdlib).
    """
    import tkinter as tk

    root = tk.Tk()
    root.title(f"XO dataset viewer — {len(samples)} random samples")

    outer = tk.Frame(root)
    outer.pack(fill="both", expand=True)

    canvas = tk.Canvas(outer, highlightthickness=0)
    vscroll = tk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vscroll.set)

    vscroll.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    inner = tk.Frame(canvas)
    inner_id = canvas.create_window((0, 0), window=inner, anchor="nw")

    def on_configure(_event=None):
        canvas.configure(scrollregion=canvas.bbox("all"))
        canvas.itemconfigure(inner_id, width=canvas.winfo_width())

    inner.bind("<Configure>", on_configure)
    canvas.bind("<Configure>", on_configure)

    def draw_sample(parent, flat: List[int], label: int):
        frame = tk.Frame(parent, padx=6, pady=6)
        lbl = tk.Label(frame, text=("X" if label == 1 else "O"), font=("Arial", 12, "bold"))
        lbl.pack()

        grid = unflatten_10x10(flat)
        w = 10 * cell_px
        h = 10 * cell_px
        c = tk.Canvas(frame, width=w, height=h, bg="white", highlightthickness=1)
        c.pack()

        for r in range(10):
            y0 = r * cell_px
            y1 = y0 + cell_px
            for col in range(10):
                x0 = col * cell_px
                x1 = x0 + cell_px
                fill = "black" if grid[r][col] == 1 else "white"
                outline = "black" if grid[r][col] == 1 else "#d0d0d0"
                c.create_rectangle(x0, y0, x1, y1, fill=fill, outline=outline)

        return frame

    for i, (flat, label) in enumerate(samples):
        r = i // cols
        c = i % cols
        widget = draw_sample(inner, flat, label)
        widget.grid(row=r, column=c, sticky="n")

    root.bind("<Escape>", lambda _e: root.destroy())
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XO dataset viewer (stdlib only).")
    parser.add_argument("--data", type=str, default="data/xo/data/full.csv", help="Path to XO CSV (p0..p99,label).")
    parser.add_argument("--n", type=int, default=50, help="Number of random samples to show.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (optional).")
    parser.add_argument("--cell", type=int, default=10, help="Cell size in pixels for GUI.")
    parser.add_argument("--cols", type=int, default=10, help="How many samples per row in GUI.")
    parser.add_argument("--no-gui", action="store_true", help="Print ASCII samples to terminal instead of GUI.")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    data, labels = load_xo_csv(args.data)
    if not data:
        raise SystemExit("No samples found in the dataset.")

    n = min(args.n, len(data))
    idxs = random.sample(range(len(data)), n)
    chosen = [(data[i], labels[i]) for i in idxs]

    if args.no_gui:
        for flat, y in chosen:
            print_ascii(unflatten_10x10(flat), y)
    else:
        try:
            show_tk(chosen, cell_px=args.cell, cols=args.cols)
        except Exception as e:
            print(f"GUI failed ({e}). Falling back to terminal output.\n")
            for flat, y in chosen:
                print_ascii(unflatten_10x10(flat), y)

