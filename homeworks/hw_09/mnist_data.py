"""Download and prepare MNIST CSV files for homework 09."""

from __future__ import annotations

import gzip
import shutil
import urllib.request
from pathlib import Path

# CVDF mirror of the official MNIST dataset (stdlib only, works on Colab).
MNIST_URLS = {
    "train-images-idx3-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest.name} ...")
    urllib.request.urlretrieve(url, dest)


def _gunzip(gz_path: Path, out_path: Path) -> None:
    with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def _convert(img_path: Path, label_path: Path, out_path: Path, n: int) -> None:
    with open(img_path, "rb") as f, open(label_path, "rb") as l, open(out_path, "w") as o:
        f.read(16)
        l.read(8)
        for _ in range(n):
            row = [str(ord(l.read(1)))]
            for _ in range(28 * 28):
                row.append(str(ord(f.read(1))))
            o.write(",".join(row) + "\n")


def ensure_mnist_csv(data_dir: Path | None = None) -> tuple[Path, Path]:
    """
    Ensure ``mnist_train.csv`` and ``mnist_test.csv`` exist in ``data_dir``.

    Downloads raw MNIST idx files on first run, then converts to CSV.
    """
    data_dir = data_dir or (Path(__file__).resolve().parent / "MNIST_CSV")
    train_csv = data_dir / "mnist_train.csv"
    test_csv = data_dir / "mnist_test.csv"

    if train_csv.exists() and test_csv.exists():
        return train_csv, test_csv

    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for gz_name, url in MNIST_URLS.items():
        gz_path = raw_dir / gz_name
        raw_path = raw_dir / gz_name.removesuffix(".gz")
        if not raw_path.exists():
            if not gz_path.exists():
                _download(url, gz_path)
            print(f"Extracting {gz_path.name} ...")
            _gunzip(gz_path, raw_path)

    if not train_csv.exists():
        print("Generating mnist_train.csv ...")
        _convert(
            raw_dir / "train-images-idx3-ubyte",
            raw_dir / "train-labels-idx1-ubyte",
            train_csv,
            60000,
        )

    if not test_csv.exists():
        print("Generating mnist_test.csv ...")
        _convert(
            raw_dir / "t10k-images-idx3-ubyte",
            raw_dir / "t10k-labels-idx1-ubyte",
            test_csv,
            10000,
        )

    print("MNIST CSV ready:", train_csv.name, test_csv.name)
    return train_csv, test_csv
