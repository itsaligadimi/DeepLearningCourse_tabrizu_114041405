import argparse
import sys
from pathlib import Path
import csv
import random

# Allow running this file from any working directory (so imports like `data.xo...` work)
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def make_weights(size):
    """
    Make weights for the Hebbian learning rule
    """
    return [0 for _ in range(size)]

class Hebb:
    """
    Hebbian learning rule implementation
    Labels: 0 for O, 1 for X
    """
    def __init__(self):
        self.weights = make_weights(100)
        self.bias = 0
        self.epochs = 50
        self.activation_threshold = 80000

    def hebb_train(self, input_data, target_data):
        for epoch in range(self.epochs):
            for i in range(len(input_data)):
                x = input_data[i]
                t = target_data[i]
                y_ni = self.run_forward(x)
                y = self.run_activation_function(y_ni)
                self.run_update_weights_and_bias(x, t)
                # print(f"{epoch:5d}, {x0:2d}, {x1:2d},    1, {y_ni:5.1f}, {y:5.1f}, {t:2d}, {dw0:5.1f}, {dw1:5.1f}, {db:4.1f}, {self.weights[0]:5.1f}, {self.weights[1]:5.1f}, {self.bias:4.1f}")
            
            print(f"Epoch {epoch + 1} completed")
                                                                    
    def run_forward(self, x):
        sum = 0
        for i in range(len(x)):
            sum += x[i] * self.weights[i]
        return sum
        
    def run_activation_function(self, y):
        return y

    def run_update_weights_and_bias(self, x, y):
        for i in range(len(x)):
            self.weights[i] = self.weights[i] + y * x[i]
        self.bias = self.bias + y

    def run_test(self, X_test, y_test):
        true_positives = 0
        false_positives = 0
        true_negatives = 0
        false_negatives = 0
        min_x = int(1e9)
        max_o = 0
        correct = 0
        for i in range(len(X_test)):
            x = X_test[i]
            t = y_test[i]
            y_ni = self.run_forward(x)
            y = self.run_activation_function(y_ni)
            output = 1 if y > self.activation_threshold else 0
            print(f"Score: {y_ni} | Pred: {'X' if y > 32000 else 'O'} | Target: {'X' if t == 1 else 'O'}")
            if output == t:
                correct += 1
                if output == 1:
                    true_positives += 1
                    min_x = min(min_x, y_ni)
                else:
                    true_negatives += 1
                    max_o = max(max_o, y_ni)
            else:
                if output == 1:
                    false_positives += 1
                    max_o = max(max_o, y_ni)
                else:
                    false_negatives += 1
                    min_x = min(min_x, y_ni)
        print(f"Accuracy: {correct / len(X_test)}")
        print(f"True Positives: {true_positives}")
        print(f"False Positives: {false_positives}")
        print(f"True Negatives: {true_negatives}")
        print(f"False Negatives: {false_negatives}")
        print(f"Min X: {min_x}")
        print(f"Max O: {max_o}")

def train_test_split(data, labels, test_size=0.2, random_state=42):
    """
    Split data into train and test sets
    """
    train_size = int(len(data) * (1 - test_size))
    train_data = data[:train_size]
    train_labels = labels[:train_size]

    test_data = data[train_size:]
    test_labels = labels[train_size:]
    return train_data, train_labels, test_data, test_labels


def load_xo_csv(path: str):
    """
    Load XO CSV with columns p0..p99,label using only the standard library.
    Returns: (data, labels) where data is List[List[int]] and labels is List[int].
    """
    data = []
    labels = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            x = [int(row[f"p{i}"]) for i in range(100)]
            y = 0 if row["label"] == "o" else 1
            data.append(x)
            labels.append(y)
    return data, labels

def shuffle_data(data, labels):
    """
    Shuffle data and labels
    """
    shuffled_data = []
    shuffled_labels = []
    while(len(data) > 0):
        index = random.randint(0, len(data) - 1)
        shuffled_data.append(data[index])
        shuffled_labels.append(labels[index])
        data.pop(index)
        labels.pop(index)
    return shuffled_data, shuffled_labels

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hebb XO (with optional live drawing).")
    parser.add_argument("--data", type=str, default="data/xo/data/manual_full.csv", help="Path to XO CSV (p0..p99,label).")
    parser.add_argument("--live", action="store_true", default=True, help="After training, open a window to draw an input and score it.")
    args = parser.parse_args()

    # load data
    data, labels = load_xo_csv(args.data)
    data, labels = shuffle_data(data, labels)
    print(labels)

    # split data into train and test
    X_train, y_train, X_test, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)
    print((len(X_train), 100), (len(X_test), 100), (len(y_train),), (len(y_test),))

    hebb = Hebb()
    hebb.hebb_train(X_train, y_train)

    # test the hebb
    hebb.run_test(X_test, y_test)

    if args.live:
        from tools.xo_draw_app import draw_live_sample

        print("\nLive mode: draw an X or O. Close/cancel the window to exit.\n")
        while True:
            try:
                x = draw_live_sample()
            except KeyboardInterrupt:
                print("Live mode exited.")
                break
            y_ni = hebb.run_forward(x)
            # simple interpretation (Hebb here outputs a raw score)
            pred = 1 if y_ni >= hebb.activation_threshold else 0
            print(f"Score: {y_ni} | Pred: {'X' if pred == 1 else 'O'}")
