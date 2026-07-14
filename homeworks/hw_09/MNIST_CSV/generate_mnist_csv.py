"""CLI wrapper: download MNIST and generate CSV files."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HW09_DIR = ROOT / "homeworks" / "hw_09"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HW09_DIR) not in sys.path:
    sys.path.insert(0, str(HW09_DIR))

from mnist_data import ensure_mnist_csv

if __name__ == "__main__":
    ensure_mnist_csv(Path(__file__).resolve().parent)
