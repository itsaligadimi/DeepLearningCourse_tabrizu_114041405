import pandas as pd
import numpy as np
import random
import sys
from pathlib import Path
import matplotlib.pyplot as plt

# Allow running this file from any working directory (so imports like `tools...` work)
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.nn.utils import random_matrix
from tools.nn.nn import Network, InputLayer, Layer
from tools.nn.activation_functions import sigmoid, linear

def load_excel_columns_as_samples(path: str):
    """
    Load an .xlsx where rows are features/classes and columns are samples,
    returning a list of 1xN matrices (each sample = [[...]]) and (rows, cols).
    """
    df = pd.read_csv(path)
    # Ensure numeric values; coerce non-numeric to NaN then fill with 0.0
    num_rows, num_cols = df.shape
    inputs = []
    targets = []
    for j in range(num_rows):
        input_values = df.iloc[j, 0:2].astype(float).tolist()
        inputs.append([input_values])

        target_values = df.iloc[j, -1:].astype(float).tolist()
        targets.append([target_values])
    return np.array(inputs), np.array(targets)

def shuffle_samples(inputs, targets):
    """
    Shuffle inputs and targets in the same (random) order.
    """
    combined = list(zip(inputs, targets))
    random.shuffle(combined)
    shuffled_inputs, shuffled_targets = zip(*combined)
    return list(shuffled_inputs), list(shuffled_targets)

def main():
    # Load data
    inputs, targets = load_excel_columns_as_samples("homeworks/hw_08/random_samples.csv")

    # Shuffle samples
    inputs_samples, targets_samples = shuffle_samples(inputs, targets)

    # NET 1
    # net = Network([
    #     InputLayer(2),
    #     Layer(2, 5, sigmoid()),
    #     Layer(5, 5, sigmoid()),
    #     Layer(5, 1, linear())
    # ], learning_rate=0.01, epochs=500)

    # NET 2
    net = Network([
        InputLayer(2),
        Layer(2, 5, sigmoid()),
        Layer(5, 1, linear())
    ], learning_rate=0.01, epochs=1000)

    demo_output = net.forward(inputs_samples[0])
    print(f"Forward output for first sample: {demo_output}, expected: {targets_samples[0]}")

    # # Split data into 70% train, 15% validation, 15% test (by column/sample)
    total_samples = len(inputs_samples)
    train_end = int(total_samples * 0.7)
    val_end = train_end + int(total_samples * 0.15)

    train_inputs = inputs_samples[:train_end]
    train_targets = targets_samples[:train_end]

    val_inputs = inputs_samples[train_end:val_end]
    val_targets = targets_samples[train_end:val_end]

    test_inputs = inputs_samples[val_end:]
    test_targets = targets_samples[val_end:]

    net.train(
        (train_inputs, train_targets),
        (val_inputs, val_targets),
        (test_inputs, test_targets)
    )
    net.plot_history()

    expected_y = []
    predicted_y = []
    for i in range(len(inputs)):
        expected_y.append(targets[i][0][0])
        netout = net.forward(inputs[i])
        predicted_y.append(netout[0])
    
    plt.figure()
    plt.plot(expected_y, label='Expected')
    plt.plot(predicted_y, label='Predicted')
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()