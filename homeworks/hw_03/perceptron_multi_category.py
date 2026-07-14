import argparse
import sys
from pathlib import Path
import csv
import matplotlib.pyplot as plt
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

class Perceptron:
    def __init__(self):
        self.weights = [make_weights(100), make_weights(100)]
        self.bias = [0, 0]
        self.learning_rate = 0.01
        self.epochs = 50
        self.activation_threshold = 100
        self.accuracy_history = []

    def perceptron_train(self, input_data, target_data):
        for epoch in range(self.epochs):
            correct = 0
            for i in range(len(input_data)):
                y_ni = self.run_forward(input_data[i])
                y = self.run_activation_function(y_ni)
                print(y_ni)
                if y == target_data[i]:
                    correct += 1
                else:
                    self.run_update_weights_and_bias(input_data[i], target_data[i])
            self.accuracy_history.append(correct / len(input_data))
            print(f"Epoch {epoch + 1} completed with accuracy {correct / len(input_data)}")

            # check for stop conditions
            # if epoch >= 5:
            #     tacc = self.accuracy_history[epoch - 5]
            #     no_increase = False
            #     for i in range(epoch - 5, epoch):
            #         if self.accuracy_history[i] > tacc:
            #             no_increase = True
            #             break
            #     if not no_increase:
            #         print(f"Early stop: no increase in accuracy over last 5 epochs at epoch {epoch + 1}")
            #         break


                                                                    
    def run_forward(self, X):
        sum = [0 for _ in range(len(self.weights))]
        for j in range(len(sum)):
            for i in range(len(X)):
                sum[j] += X[i] * self.weights[j][i]
            sum[j] += self.bias[j]
        return sum

    def run_activation_function(self, y):
        out = []
        for i in range(len(y)):
            if y[i] > self.activation_threshold:
                out.append(1)
            elif y[i] > -self.activation_threshold:
                out.append(0)
            else:
                out.append(-1)
        return out

    def run_update_weights_and_bias(self, X, target):
        for j in range(len(target)):
            for i in range(len(X)):
                self.weights[j][i] = self.weights[j][i] + self.learning_rate * target[j] * X[i]
            self.bias[j] = self.bias[j] + self.learning_rate * target[j]
    
    def run_test(self, X_test, y_test):
        correct = 0
        for i in range(len(X_test)):
            x = X_test[i]
            t = y_test[i]
            y_ni = self.run_forward(x)
            y = self.run_activation_function(y_ni)
            if y == t:
                correct += 1
        print(f"Accuracy: {correct / len(X_test)}")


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
            y = [0, 1] if row["label"] == "o" else [1, 0]
            data.append(x)
            labels.append(y)
    return data, labels

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perceptron XO (with optional live drawing).")
    parser.add_argument("--data", type=str, default="data/xo/data/manual_full.csv", help="Path to XO CSV (p0..p99,label).")
    parser.add_argument("--live", action="store_true", help="After training, open a window to draw an input and predict.")
    args = parser.parse_args()

    # load data
    data, labels = load_xo_csv(args.data)

    # split data into train and test
    X_train, y_train, X_test, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)
    print((len(X_train), 100), (len(X_test), 100), (len(y_train),), (len(y_test),))

    perceptron = Perceptron()
    perceptron.perceptron_train(X_train, y_train)

    # test the perceptron
    perceptron.run_test(X_test, y_test)

    if args.live:
        from tools.xo_draw_app import draw_live_sample

        print("\nLive mode: draw an X or O. Close/cancel the window to exit.\n")
        while True:
            try:
                x = draw_live_sample()
            except KeyboardInterrupt:
                print("Live mode exited.")
                break
            y_ni = perceptron.run_forward(x)
            y = perceptron.run_activation_function(y_ni)
            print(f"Prediction: {'X' if y == 1 else 'O'} (y_ni={y_ni})")