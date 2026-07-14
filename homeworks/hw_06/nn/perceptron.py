from nn.utils import shape_matrix, random_matrix, zero_matrix, one_matrix, identity_matrix, multiply_matrices, add_matrices, apply_function_to_matrix, subtract_matrices, elementwise_multiply_matrices, multiply_matrix_by_scalar, transpose_matrix, mean_squared_error
from nn.activation_functions import linear, sigmoid
import matplotlib.pyplot as plt


class Layer:
    def __init__(self, input_size, output_size, functions: tuple[callable, callable]):
        self.input_size = input_size
        self.output_size = output_size
        self.weights = random_matrix(input_size, output_size)
        self.bias = random_matrix(1, output_size)
        self.output = zero_matrix(1, output_size)
        self.activation_function, self.activation_function_derivative = functions

    def forward(self, input):
        self.output = multiply_matrices(input, self.weights)
        self.output = add_matrices(self.output, self.bias)
        self.output = apply_function_to_matrix(self.output, self.activation_function)
        return self.output

    def backward(self, error, layer_input, learning_rate: float):
        one = one_matrix(1, self.output_size)
        error = elementwise_multiply_matrices(error, elementwise_multiply_matrices(self.output, subtract_matrices(one, self.output)))
        transpose_layer_input = transpose_matrix(layer_input)
        delta_w = multiply_matrices(transpose_layer_input, error)
        delta_b = error
        self.weights = add_matrices(self.weights, multiply_matrix_by_scalar(delta_w, learning_rate))
        self.bias = add_matrices(self.bias, multiply_matrix_by_scalar(delta_b, learning_rate))

        # Calculate error for previous layer
        error = multiply_matrices(error, transpose_matrix(self.weights))

        return error

    def __str__(self):
        return f"Layer(\n\t\tbias={self.bias}, \n\t\tweights={self.weights}, \n\t\toutput={self.output}, \n\t\tactivation_function={self.activation_function}\n)"


class InputLayer(Layer):
    def __init__(self, input_size):
        super().__init__(input_size, input_size, linear())
        self.weights = identity_matrix(input_size, input_size)
        self.bias = zero_matrix(1, input_size)
        self.output = zero_matrix(1, input_size)


class Network:
    def __init__(self, layers: list[Layer], learning_rate: float = 0.01, epochs: int = 100):
        self.layers = layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.training_loss_history = []
        self.validation_loss_history = []

    def __str__(self):
        return f"Network({',\n\t'.join(str(layer) for layer in self.layers)})"

    def forward(self, input):
        for layer in self.layers:
            input = layer.forward(input)
        return input
    
    def backward(self, error, learning_rate: float):
        for i in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[i]
            if isinstance(layer, InputLayer):
                continue
            
            layer_input = self.layers[i - 1].output
            error = layer.backward(error, layer_input, learning_rate)
    
    def train(
        self, 
        training_data: tuple[list[list[float]], list[list[float]]], 
        validation_data: tuple[list[list[float]], list[list[float]]], 
        test_data: tuple[list[list[float]], list[list[float]]]
    ):
        for epoch in range(self.epochs):
            training_loss = 0
            validation_loss = 0

            training_input, training_target = training_data
            for i in range(len(training_input)):
                input = training_input[i]
                target = training_target[i]
                output = self.forward(input)
                error, mse = mean_squared_error(target, output)
                training_loss += mse
                self.backward(error, self.learning_rate)
            self.training_loss_history.append(training_loss / len(training_input))

            # Validation phase
            validation_input, validation_target = validation_data
            for i in range(len(validation_input)):
                input = validation_input[i]
                target = validation_target[i]
                output = self.forward(input)
                error, mse = mean_squared_error(target, output)
                validation_loss += mse
            self.validation_loss_history.append(validation_loss / len(validation_input))

            print(f"Epoch {epoch + 1}/{self.epochs} | "
                  f"train_mse={self.training_loss_history[-1]:.6f} | "
                  f"val_mse={self.validation_loss_history[-1]:.6f}")

            # Stop criteria
            if validation_loss < 0.01:
                print(f"Early stop: validation loss below threshold at epoch {epoch + 1}")
                break
            # if last 6 epochs don't have a decrease in validation loss, stop
            if len(self.validation_loss_history) >= 7 and all(
                self.validation_loss_history[-6 + i] >= self.validation_loss_history[-7 + i] for i in range(6)
            ):
                print(f"Early stop: no validation improvement over last 6 epochs at epoch {epoch + 1}")
                break

        # Test phase
        test_input, test_target = test_data
        test_mse_sum = 0
        correct_predictions = 0
        for i in range(len(test_input)):
            input = test_input[i]
            target = test_target[i]
            output = self.forward(input)
            rounded_output = [[round(output[0][i], 0) for i in range(len(output[0]))]]
            if target == rounded_output:
                correct_predictions += 1
            error, mse = mean_squared_error(target, output)
            test_mse_sum += mse
        print(f"test -> mse: {test_mse_sum / len(test_input)}")
        print(f"test -> accuracy: {correct_predictions / len(test_input)}")

        # Generate plot of loss history
        plt.plot(self.training_loss_history, label=f"Training Loss (epochs={len(self.training_loss_history)})")
        plt.plot(self.validation_loss_history, label=f"Validation Loss (epochs={len(self.validation_loss_history)})")
        plt.legend()
        plt.show()
