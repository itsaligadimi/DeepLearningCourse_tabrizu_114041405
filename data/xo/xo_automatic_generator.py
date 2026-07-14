import argparse
import csv
import os
import random
from typing import List, Optional, Sequence, Tuple, Union

def make_x() -> List[List[int]]:
    grid: List[List[int]] = [[-1 for _ in range(10)] for _ in range(10)]
    for i in range(10):
        grid[i][i] = 1
        grid[i][9 - i] = 1
    return grid

def make_o() -> List[List[int]]:
    grid: List[List[int]] = [[-1 for _ in range(10)] for _ in range(10)]
    for i in range(10):
        if i in (0, 9):
            for j in range(1, 9):
                grid[i][j] = 1
        else:
            grid[i][0] = 1
            grid[i][9] = 1
            if i in (1, 8):
                grid[i][1] = 1
                grid[i][8] = 1
    return grid

def add_noise(grid: List[List[int]], amount: float = 0.1) -> List[List[int]]:
    noisy = [row[:] for row in grid]
    for r in range(10):
        for c in range(10):
            if random.random() < amount:
                noisy[r][c] *= -1
    return noisy

def shift(grid: List[List[int]], dx: int = 0, dy: int = 0) -> List[List[int]]:
    # Circular shift (like numpy.roll). Positive dx shifts "down", positive dy shifts "right".
    out = [[-1 for _ in range(10)] for _ in range(10)]
    for r in range(10):
        for c in range(10):
            src_r = (r - dx) % 10
            src_c = (c - dy) % 10
            out[r][c] = grid[src_r][src_c]
    return out

def flatten(grid: List[List[int]]) -> List[int]:
    return [grid[r][c] for r in range(10) for c in range(10)]


def unflatten(flat: Sequence[int]) -> List[List[int]]:
    if len(flat) != 100:
        raise ValueError(f"Expected 100 values (10x10), got {len(flat)}")
    return [list(flat[i * 10 : (i + 1) * 10]) for i in range(10)]


def generate_data(n_samples: int = 50) -> Tuple[List[List[int]], List[int]]:
    data: List[List[int]] = []
    labels: List[int] = []
    noise_opts = [0.0, 0.05, 0.1, 0.15, 0.2]
    shift_opts = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0), (-1, -1), (1, 1)]

    for _ in range(n_samples):
        pattern = make_x()
        noise = random.choice(noise_opts)
        pattern = add_noise(pattern, noise)
        dx, dy = random.choice(shift_opts)
        pattern = shift(pattern, dx, dy)
        data.append(flatten(pattern))
        labels.append(1)

    for _ in range(n_samples):
        pattern = make_o()
        noise = random.choice(noise_opts)
        pattern = add_noise(pattern, noise)
        dx, dy = random.choice(shift_opts)
        pattern = shift(pattern, dx, dy)
        data.append(flatten(pattern))
        labels.append(0)

    return data, labels

def show_pattern(grid, label):
    print(f"\n{label}:")
    for row in grid:
        print(' '.join(['█' if p == 1 else '·' for p in row]))

def _print_flat_sample(flat: Sequence[int]) -> None:
    """
    Print a drawn sample both as a 10x10 preview and as a flattened vector.
    Encoding matches the XO dataset: 1 for "on", -1 for "off".
    """
    flat = [int(v) for v in flat]
    if len(flat) != 100:
        raise ValueError(f"Expected 100 values (10x10), got {len(flat)}")
    grid = unflatten(flat)
    show_pattern(grid, "DRAWN SAMPLE (1=on, -1=off)")
    print("\nFlattened (length=100):")
    print(flat)
    print("\nCSV row (p0..p99):")
    print(",".join(str(int(v)) for v in flat))


def draw_live_sample(
    grid_size: int = 10,
    on_value: int = 1,
    off_value: int = -1,
    *,
    title: str = "XO Live Input (10x10) — Left draw, Right erase",
    cell_px: int = 28,
    return_flat: bool = True,
) -> Union[List[int], Tuple[List[List[int]], List[int]]]:
    """
    Open a small window for the user to draw an X or O on a grid.

    Controls:
    - Left click / drag: draw (set cell to on_value)
    - Right click / drag (or Shift+Left): erase (set cell to off_value)
    - Enter: submit
    - Esc: cancel (raises KeyboardInterrupt)

    Returns:
      - if return_flat=True: np.ndarray shape (grid_size*grid_size,)
      - else: (grid2d, flat)
    """
    try:
        import tkinter as tk
        from tkinter import messagebox
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Tkinter is required for live drawing. On some Python installs, "
            "you may need to install/enable Tk support."
        ) from e

    if grid_size <= 0:
        raise ValueError("grid_size must be > 0")
    if grid_size != 10:
        # Your dataset + HW models are hard-coded to 100 weights right now.
        raise ValueError("This project expects grid_size=10 to match the 100-feature XO dataset.")

    grid: List[List[int]] = [[off_value for _ in range(grid_size)] for _ in range(grid_size)]

    root = tk.Tk()
    root.title(title)
    root.resizable(False, False)

    submitted = {"ok": False}

    canvas_w = grid_size * cell_px
    canvas_h = grid_size * cell_px

    frame = tk.Frame(root, padx=8, pady=8)
    frame.pack()

    canvas = tk.Canvas(frame, width=canvas_w, height=canvas_h, bg="white", highlightthickness=1)
    canvas.grid(row=0, column=0, columnspan=4)

    hint = tk.Label(
        frame,
        text="Left drag: draw | Right drag (or Shift+Left): erase | Enter: submit | Clear: reset",
        anchor="w",
    )
    hint.grid(row=1, column=0, columnspan=4, pady=(6, 4), sticky="we")

    def redraw() -> None:
        canvas.delete("all")
        # cells
        for r in range(grid_size):
            y0 = r * cell_px
            y1 = y0 + cell_px
            for c in range(grid_size):
                x0 = c * cell_px
                x1 = x0 + cell_px
                if grid[r][c] == on_value:
                    canvas.create_rectangle(x0, y0, x1, y1, fill="black", outline="black")
                else:
                    canvas.create_rectangle(x0, y0, x1, y1, fill="white", outline="#d0d0d0")
        # grid lines on top (crisper)
        for i in range(grid_size + 1):
            x = i * cell_px
            y = i * cell_px
            canvas.create_line(x, 0, x, canvas_h, fill="#b0b0b0")
            canvas.create_line(0, y, canvas_w, y, fill="#b0b0b0")

    def _cell_from_event(event) -> Optional[Tuple[int, int]]:
        c = int(event.x // cell_px)
        r = int(event.y // cell_px)
        if 0 <= r < grid_size and 0 <= c < grid_size:
            return r, c
        return None

    def _paint(event, value: int) -> None:
        rc = _cell_from_event(event)
        if not rc:
            return
        r, c = rc
        if grid[r][c] != value:
            grid[r][c] = value
            redraw()

    def on_left(event) -> None:
        # Shift+Left acts as erase (useful on mac trackpads)
        if getattr(event, "state", 0) & 0x0001:
            _paint(event, off_value)
        else:
            _paint(event, on_value)

    def on_right(event) -> None:
        _paint(event, off_value)

    def on_clear() -> None:
        for r in range(grid_size):
            for c in range(grid_size):
                grid[r][c] = off_value
        redraw()

    def on_submit() -> None:
        # Basic guard: prevent empty submissions by default
        if all(v == off_value for row in grid for v in row):
            if not messagebox.askyesno("Empty drawing", "You drew nothing. Submit anyway?"):
                return
        submitted["ok"] = True
        root.quit()

    def on_cancel(event=None) -> None:  # noqa: ANN001
        submitted["ok"] = False
        root.quit()

    btn_clear = tk.Button(frame, text="Clear", width=10, command=on_clear)
    btn_clear.grid(row=2, column=0, pady=(4, 0), sticky="w")
    btn_submit = tk.Button(frame, text="Submit (Enter)", width=14, command=on_submit)
    btn_submit.grid(row=2, column=1, pady=(4, 0))
    btn_print = tk.Button(
        frame,
        text="Print to terminal",
        width=16,
        command=lambda: _print_flat_sample(flatten(grid)),
    )
    btn_print.grid(row=2, column=2, pady=(4, 0))
    btn_exit = tk.Button(frame, text="Cancel (Esc)", width=12, command=on_cancel)
    btn_exit.grid(row=2, column=3, pady=(4, 0), sticky="e")

    canvas.bind("<Button-1>", on_left)
    canvas.bind("<B1-Motion>", on_left)
    # Right click can be Button-2 or Button-3 depending on platform
    canvas.bind("<Button-2>", on_right)
    canvas.bind("<B2-Motion>", on_right)
    canvas.bind("<Button-3>", on_right)
    canvas.bind("<B3-Motion>", on_right)

    root.bind("<Return>", lambda e: on_submit())  # noqa: ANN001
    root.bind("<Escape>", on_cancel)
    root.protocol("WM_DELETE_WINDOW", on_cancel)

    redraw()
    root.mainloop()
    root.destroy()

    if not submitted["ok"]:
        raise KeyboardInterrupt("Live drawing cancelled.")

    flat = flatten(grid)
    grid_copy = [row[:] for row in grid]
    flat_copy = flat[:]
    return flat_copy if return_flat else (grid_copy, flat_copy)


def _cmd_generate(n_samples: int, seed: int, out_dir: str) -> None:
    random.seed(seed)

    print("generating data...")
    data, labels = generate_data(n_samples=n_samples)

    for i in range(3):
        grid = unflatten(data[i])
        show_pattern(grid, "X" if labels[i] == 1 else "O")

    rows = [data[i] + [labels[i]] for i in range(len(data))]
    random.shuffle(rows)

    split_idx = int(0.8 * len(rows))
    train_rows = rows[:split_idx]
    test_rows = rows[split_idx:]

    header = [f"p{i}" for i in range(100)] + ["label"]

    os.makedirs(out_dir, exist_ok=True)

    def write_csv(path: str, out_rows: List[List[int]]) -> None:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(out_rows)

    write_csv(os.path.join(out_dir, "train.csv"), train_rows)
    write_csv(os.path.join(out_dir, "test.csv"), test_rows)
    write_csv(os.path.join(out_dir, "full.csv"), rows)

    print(f"\ntrain: {len(train_rows)} samples")
    print(f"test: {len(test_rows)} samples")
    print(f"saved to {out_dir}/")


def _cmd_draw() -> None:
    flat = draw_live_sample()
    _print_flat_sample(flat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XO generator + live drawing tool (10x10, -1/1).")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("draw", help="Open a window to draw an X/O and print the resulting 10x10 sample.")

    p_gen = sub.add_parser("generate", help="Generate synthetic XO data (train/test/full CSV).")
    p_gen.add_argument("--n-samples", type=int, default=100, help="Samples per class (X and O).")
    p_gen.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_gen.add_argument("--out-dir", type=str, default="data/xo/data", help="Output directory for CSV files.")

    args = parser.parse_args()

    # Default behavior: live draw (matches your request: "run by itself opens a small window")
    if args.cmd in (None, "draw"):
        _cmd_draw()
    elif args.cmd == "generate":
        _cmd_generate(n_samples=args.n_samples, seed=args.seed, out_dir=args.out_dir)
    else:
        parser.print_help()

