"""
Standalone Tkinter grid drawing app (stdlib only).

Moved into `tools/` (not `data/`) so it can be reused by multiple homeworks and
generators without being treated as part of the dataset package.

Requirements covered:
- Window app to draw letters on a grid (e.g. 10x10)
- Input for grid size
- Input for label
- Submit button submits the letter as a 1D flattened array to an attached listener
- If run directly: listens for submission and prints to terminal
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence


Flat = List[int]
OnSubmit = Callable[[Flat, str], None]


@dataclass(frozen=True)
class Submission:
    flat: Flat
    label: str


def _make_grid(n: int, off_value: int) -> List[List[int]]:
    return [[off_value for _ in range(n)] for _ in range(n)]


def flatten(grid: Sequence[Sequence[int]]) -> Flat:
    return [int(v) for row in grid for v in row]


def print_ascii(flat: Sequence[int], grid_size: int, label: str, *, on_value: int = 1) -> None:
    flat = [int(v) for v in flat]
    if len(flat) != grid_size * grid_size:
        raise ValueError("flat length doesn't match grid_size")

    print(f"\nLabel: {label}")
    for r in range(grid_size):
        row = flat[r * grid_size : (r + 1) * grid_size]
        print(" ".join("█" if v == on_value else "·" for v in row))

    print("\nFlattened:")
    print(flat)
    print("\nCSV row (p0..pN-1):")
    print(",".join(str(int(v)) for v in flat))


def run_draw_app(
    *,
    grid_size: int = 10,
    label: str = "",
    show_label: bool = True,
    require_label: bool = False,
    on_value: int = 1,
    off_value: int = -1,
    cell_px: int = 28,
    title: str = "XO Draw App — draw on grid",
    on_submit: Optional[OnSubmit] = None,
) -> Submission:
    """
    Open a window to draw on an N x N grid.

    Controls:
    - Left click / drag: draw (set cell to on_value)
    - Right click / drag (or Shift+Left): erase (set cell to off_value)
    - Submit: calls on_submit(flat, label) and closes
    - Esc / window close: cancels (raises KeyboardInterrupt)

    Returns a `Submission(flat, label)` for programmatic use.
    """
    try:
        import tkinter as tk
        from tkinter import messagebox
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Tkinter is required for the drawing window. On some Python installs, "
            "you may need to install/enable Tk support."
        ) from e

    if grid_size <= 0:
        raise ValueError("grid_size must be > 0")

    root = tk.Tk()
    root.title(title)
    root.resizable(False, False)

    grid = _make_grid(grid_size, off_value)
    submitted: dict = {"ok": False, "flat": None, "label": None}

    # --- top controls (grid size + optional label)
    top = tk.Frame(root, padx=8, pady=8)
    top.pack()

    tk.Label(top, text="Grid size (N):").grid(row=0, column=0, sticky="w")
    grid_var = tk.StringVar(value=str(grid_size))
    tk.Entry(top, textvariable=grid_var, width=6).grid(row=0, column=1, padx=(6, 12), sticky="w")

    label_var = tk.StringVar(value=label)
    if show_label:
        tk.Label(top, text="Label:").grid(row=0, column=2, sticky="w")
        tk.Entry(top, textvariable=label_var, width=10).grid(row=0, column=3, padx=(6, 0), sticky="w")

    # --- canvas
    canvas_frame = tk.Frame(root, padx=8, pady=0)
    canvas_frame.pack()

    canvas = tk.Canvas(
        canvas_frame,
        width=grid_size * cell_px,
        height=grid_size * cell_px,
        bg="white",
        highlightthickness=1,
    )
    canvas.pack()

    # --- bottom buttons
    bottom = tk.Frame(root, padx=8, pady=8)
    bottom.pack(fill="x")

    tk.Label(
        bottom,
        text="Left drag: draw | Right drag (or Shift+Left): erase",
        anchor="w",
    ).grid(row=0, column=0, columnspan=5, sticky="we", pady=(0, 6))

    def redraw() -> None:
        canvas.delete("all")
        n = len(grid)
        w = n * cell_px
        h = n * cell_px
        canvas.config(width=w, height=h)

        for r in range(n):
            y0 = r * cell_px
            y1 = y0 + cell_px
            for c in range(n):
                x0 = c * cell_px
                x1 = x0 + cell_px
                if grid[r][c] == on_value:
                    canvas.create_rectangle(x0, y0, x1, y1, fill="black", outline="black")
                else:
                    canvas.create_rectangle(x0, y0, x1, y1, fill="white", outline="#d0d0d0")

        for i in range(n + 1):
            x = i * cell_px
            y = i * cell_px
            canvas.create_line(x, 0, x, h, fill="#b0b0b0")
            canvas.create_line(0, y, w, y, fill="#b0b0b0")

    def _cell_from_event(event) -> Optional[tuple[int, int]]:
        n = len(grid)
        c = int(event.x // cell_px)
        r = int(event.y // cell_px)
        if 0 <= r < n and 0 <= c < n:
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
        if getattr(event, "state", 0) & 0x0001:  # Shift
            _paint(event, off_value)
        else:
            _paint(event, on_value)

    def on_right(event) -> None:
        _paint(event, off_value)

    def on_clear() -> None:
        n = len(grid)
        for r in range(n):
            for c in range(n):
                grid[r][c] = off_value
        redraw()

    def on_apply_grid_size() -> None:
        nonlocal grid
        try:
            n = int(grid_var.get().strip())
        except ValueError:
            messagebox.showerror("Invalid grid size", "Grid size must be an integer.")
            return
        if n <= 0 or n > 64:
            messagebox.showerror("Invalid grid size", "Grid size must be between 1 and 64.")
            return
        grid = _make_grid(n, off_value)
        redraw()

    def on_cancel(_event=None) -> None:  # noqa: ANN001
        submitted["ok"] = False
        root.quit()

    def on_submit_btn() -> None:
        cur_label = label_var.get().strip()
        if require_label and cur_label == "":
            messagebox.showerror("Missing label", "Please enter a label.")
            return
        if all(v == off_value for row in grid for v in row):
            if not messagebox.askyesno("Empty drawing", "You drew nothing. Submit anyway?"):
                return

        flat = flatten(grid)
        submitted["ok"] = True
        submitted["flat"] = flat
        submitted["label"] = cur_label

        if on_submit is not None:
            on_submit(flat, cur_label)

        root.quit()

    tk.Button(bottom, text="Apply size", width=10, command=on_apply_grid_size).grid(row=1, column=0, sticky="w")
    tk.Button(bottom, text="Clear", width=10, command=on_clear).grid(row=1, column=1, padx=(6, 0), sticky="w")
    tk.Button(bottom, text="Submit", width=10, command=on_submit_btn).grid(row=1, column=2, padx=(6, 0), sticky="w")
    tk.Button(bottom, text="Cancel (Esc)", width=12, command=on_cancel).grid(row=1, column=3, padx=(6, 0), sticky="w")

    canvas.bind("<Button-1>", on_left)
    canvas.bind("<B1-Motion>", on_left)
    canvas.bind("<Button-2>", on_right)
    canvas.bind("<B2-Motion>", on_right)
    canvas.bind("<Button-3>", on_right)
    canvas.bind("<B3-Motion>", on_right)

    root.bind("<Escape>", on_cancel)
    root.protocol("WM_DELETE_WINDOW", on_cancel)

    redraw()
    root.mainloop()
    root.destroy()

    if not submitted["ok"]:
        raise KeyboardInterrupt("Drawing cancelled.")

    return Submission(flat=submitted["flat"], label=submitted["label"])


def draw_live_sample(grid_size: int = 10) -> Flat:
    """
    Compatibility helper for homeworks: returns only the flat vector (no label).
    """
    sub = run_draw_app(
        grid_size=grid_size,
        title=f"Live input ({grid_size}x{grid_size})",
        label="",
        show_label=False,
        require_label=False,
    )
    return sub.flat


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw on an N×N grid (stdlib only).")
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--label", type=str, default="")
    args = parser.parse_args()

    def _listener(flat: Flat, lbl: str) -> None:
        print_ascii(flat, grid_size=int(len(flat) ** 0.5), label=lbl)

    submission = run_draw_app(grid_size=args.grid_size, label=args.label, on_submit=_listener)
    print(f"\nSubmitted label={submission.label!r}, n={int(len(submission.flat) ** 0.5)}, len={len(submission.flat)}")


