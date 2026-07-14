from nn.utils import random_matrix
from nn.perceptron import Network, InputLayer, Layer
from nn.activation_functions import sigmoid
import pandas as pd
import random

def load_excel_columns_as_samples(path: str):
    """
    Load an .xlsx where rows are features/classes and columns are samples,
    returning a list of 1xN matrices (each sample = [[...]]) and (rows, cols).
    """
    df = pd.read_excel(path, header=None)
    # Ensure numeric values; coerce non-numeric to NaN then fill with 0.0
    df = df.apply(pd.to_numeric, errors='coerce').fillna(0.0)
    num_rows, num_cols = df.shape
    samples = []
    for j in range(num_cols):
        # Each sample is a column vector of length num_rows represented as a 1 x num_rows row
        column_values = df.iloc[:, j].astype(float).tolist()
        samples.append([column_values])
    return samples, (num_rows, num_cols)

def shuffle_samples(inputs, targets):
    """
    Shuffle inputs and targets in the same (random) order.
    """
    combined = list(zip(inputs, targets))
    random.shuffle(combined)
    shuffled_inputs, shuffled_targets = zip(*combined)
    return list(shuffled_inputs), list(shuffled_targets)

def main():
    inputs_samples, inputs_shape = load_excel_columns_as_samples("data/thyroid/thyroidInputs.xlsx")
    targets_samples, targets_shape = load_excel_columns_as_samples("data/thyroid/thyroidTargets.xlsx")

    print(f"Inputs sheet shape (rows x cols): {inputs_shape}")
    print(f"Targets sheet shape (rows x cols): {targets_shape}")

    # Shuffle samples
    inputs_samples, targets_samples = shuffle_samples(inputs_samples, targets_samples)

    if inputs_shape[0] != 21:
        print(f"Warning: expected 21 rows for inputs, got {inputs_shape[0]}")
    if targets_shape[0] != 3:
        print(f"Warning: expected 3 rows for targets, got {targets_shape[0]}")
    if inputs_shape[1] != targets_shape[1]:
        print(f"Warning: input/target sample counts differ: {inputs_shape[1]} vs {targets_shape[1]}")

    # Show first sample lengths to confirm wiring (1 x 21) and (1 x 3)
    print(f"First input sample length: {len(inputs_samples)}")
    print(f"First target sample length: {len(targets_samples)}")

    # Optional: quick forward pass demo on first sample
    net = Network([
        InputLayer(21),
        Layer(21, 16, sigmoid()),
        Layer(16, 3, sigmoid())
    ], learning_rate=0.1, epochs=100)

    demo_output = net.forward(inputs_samples[0])
    print(f"Forward output for first sample: {demo_output}")

    # Split data into 70% train, 15% validation, 15% test (by column/sample)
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
    # print(net)

    demo_output = net.forward(inputs_samples[0])
    print(f"Forward output for first sample: {demo_output}")

if __name__ == "__main__":
    main()