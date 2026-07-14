import csv
import sys
from pathlib import Path
from random import Random

# Allow running this file from any working directory (so imports like `tools...` work)
ROOT = Path(__file__).resolve().parents[2]
HW09_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HW09_DIR) not in sys.path:
    sys.path.insert(0, str(HW09_DIR))

import tools.nn.utils as ut
from tools.nn.nn import Network, InputLayer, FcLayer, Conv2DLayer, Flatten, MaxPoolLayer
from tools.nn.activation_functions import relu, softmax
from mnist_data import ensure_mnist_csv


def one_hot(label: int, num_classes: int = 10):
    target = [[0.0 for _ in range(num_classes)]]
    target[0][label] = 1.0
    return target


def row_to_sample(row):
    # Row format: label, pixel0, pixel1, ... pixel783
    label = int(row[0])
    pixels = [float(v) / 255.0 for v in row[1:]]
    image = [[[pixels[(r * 28) + c] for c in range(28)] for r in range(28)]]
    return image, one_hot(label)


def load_mnist_csv(path: Path, max_samples=None):
    inputs, targets = [], []
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            # Handle optional header rows.
            if not row[0].strip().isdigit():
                continue
            image, target = row_to_sample(row)
            inputs.append(image)
            targets.append(target)
            if max_samples is not None and len(inputs) >= max_samples:
                break
    return inputs, targets


def split_train_validation(data, validation_ratio=0.1, seed=42):
    inputs, targets = data
    indices = list(range(len(inputs)))
    Random(seed).shuffle(indices)
    val_size = int(len(indices) * validation_ratio)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_inputs = [inputs[i] for i in train_indices]
    train_targets = [targets[i] for i in train_indices]
    val_inputs = [inputs[i] for i in val_indices]
    val_targets = [targets[i] for i in val_indices]
    return (train_inputs, train_targets), (val_inputs, val_targets)


net = Network(
    [
        InputLayer(),
        Conv2DLayer(filter_count=16, kernel_size=(3, 3), stride=2, padding=1, in_channels=1),
        Conv2DLayer(filter_count=8, kernel_size=(3, 3), stride=2, padding=1, in_channels=16),
        MaxPoolLayer(kernel_size=(2, 2), stride=2),
        Flatten(),
        FcLayer(72, 64, functions=relu()),
        FcLayer(64, 10, functions=softmax()),
    ],
    learning_rate=0.001,
    epochs=20,
    is_categorical=True,
    enable_logging=False,
    optimizer="adam",
)

train_csv, test_csv = ensure_mnist_csv(ROOT / "homeworks" / "hw_09" / "MNIST_CSV")

# Start with smaller subsets for faster iteration; increase as needed.
full_train_data = load_mnist_csv(train_csv, max_samples=6000)
test_data = load_mnist_csv(test_csv, max_samples=1000)
train_data, validation_data = split_train_validation(full_train_data, validation_ratio=0.1, seed=42)

print("Train size:", len(train_data[0]), "Validation size:", len(validation_data[0]), "Test size:", len(test_data[0]))
print("Sample input shape:", ut.shape(train_data[0][0]), "Sample target shape:", ut.shape(train_data[1][0]))

net.train(train_data, validation_data, test_data)
