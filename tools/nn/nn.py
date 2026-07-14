from __future__ import annotations

from .utils import (
    add_matrices,
    apply_function_to_matrix,
    elementwise_multiply_matrices,
    identity_matrix,
    mean_squared_error,
    multiply_matrices,
    multiply_matrix_by_scalar,
    one_matrix,
    he_matrix,
    adam_update_matrix,
    softmax_cross_entropy_error,
    shape_matrix,
    subtract_matrices,
    transpose_matrix,
    zero_matrix,
    convolve,
    shape,
    max_pool,
    reshape,
    flat_2d,
    show_matrix,
    upsample,
    crop,
    copy_channel,
    rotate_matrix_180,
)
from .activation_functions import linear, sigmoid, relu
import matplotlib.pyplot as plt


class Layer:
    def __init__(self):
        self.enable_logging = False
        self.weights = None
        self.bias = None
        self.y = None
        self.output = None
        self.activation_function, self.activation_function_derivative = None, None
        self.optimizer = "sgd"
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8

    def init_optimizer_state(self):
        """Allocate Adam moment buffers when optimizer is adam. Override in weighted layers."""
        return

    def _update_param(self, param, grad, m_attr: str, v_attr: str, learning_rate: float, step: int):
        """Apply SGD or Adam using this project's ``param += lr * delta`` convention."""
        if self.optimizer == "adam":
            new_param, new_m, new_v = adam_update_matrix(
                param,
                grad,
                getattr(self, m_attr),
                getattr(self, v_attr),
                step,
                learning_rate,
                self.beta1,
                self.beta2,
                self.eps,
            )
            setattr(self, m_attr, new_m)
            setattr(self, v_attr, new_v)
            return new_param
        return add_matrices(param, multiply_matrix_by_scalar(grad, learning_rate))

    def forward(self, input):
        if self.enable_logging:
            print('-------->', self.__class__.__name__)
            print('layer input:', shape(input))
        return input

    def backward(self, error, layer_input, learning_rate: float, step: int = 1):
        if self.enable_logging:
            print('-------->', self.__class__.__name__)
            print('layer input:', shape(layer_input))
            print('weights:', shape(self.weights))
            print('output:', shape(self.output))
            print('error:', shape(error))
        return error

    def __str__(self):
        return f"Layer(\n\t\tbias={self.bias}, \n\t\tweights={self.weights}, \n\t\toutput={self.output}, \n\t\tactivation_function={self.activation_function}\n)"


class FcLayer(Layer):
    def __init__(self, input_size, output_size, functions: tuple[callable, callable]):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.weights = he_matrix(input_size, output_size, fan_in=input_size)
        self.bias = zero_matrix(1, output_size)
        self.y = zero_matrix(1, output_size)
        self.output = zero_matrix(1, output_size)
        self.activation_function, self.activation_function_derivative = functions

    def init_optimizer_state(self):
        if self.optimizer != "adam":
            return
        self.m_w = zero_matrix(self.input_size, self.output_size)
        self.v_w = zero_matrix(self.input_size, self.output_size)
        self.m_b = zero_matrix(1, self.output_size)
        self.v_b = zero_matrix(1, self.output_size)

    def forward(self, input):
        super().forward(input)
        self.y = add_matrices(multiply_matrices(input, self.weights), self.bias)
        if getattr(self.activation_function, "_is_softmax_vector", False):
            # Softmax is over the full logit row; keep logits in self.y unchanged.
            self.output = [self.activation_function(self.y[0])]
        else:
            self.output = apply_function_to_matrix(self.y, self.activation_function)
        return self.output

    def backward(self, error, layer_input, learning_rate: float, step: int = 1):
        super().backward(error, layer_input, learning_rate, step)
        if getattr(self.activation_function, "_is_softmax_vector", False):
            # Fused CE + softmax: upstream row is already δ for logits in this codebase's convention.
            pass
        else:
            error = elementwise_multiply_matrices(error, apply_function_to_matrix(self.y, self.activation_function_derivative))
        transpose_layer_input = transpose_matrix(layer_input)
        delta_w = multiply_matrices(transpose_layer_input, error)
        delta_b = error
        new_weights = self._update_param(self.weights, delta_w, "m_w", "v_w", learning_rate, step)
        new_bias = self._update_param(self.bias, delta_b, "m_b", "v_b", learning_rate, step)

        # Calculate error for previous layer
        error = multiply_matrices(error, transpose_matrix(self.weights))

        # update
        self.weights = new_weights
        self.bias = new_bias

        return error

    def __str__(self):
        return f"Layer(\n\t\tbias={self.bias}, \n\t\tweights={self.weights}, \n\t\toutput={self.output}, \n\t\tactivation_function={self.activation_function}\n)"


class InputLayer(Layer):
    def __init__(self):
        super().__init__()
    
    def forward(self, input):
        self.output = input
        return self.output


class Conv2DLayer(Layer):
    def __init__(
        self,
        filter_count: int,
        kernel_size: (int, int),
        stride: int,
        padding: int,
        in_channels: int = 1,
    ):
        super().__init__()
        self.filter_count = filter_count
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.in_channels = in_channels
        self.activation_function, self.activation_function_derivative = relu()

        # He fan_in = in_channels * kernel_h * kernel_w
        fan_in = in_channels * self.kernel_size[0] * self.kernel_size[1]
        self.weights = [
            he_matrix(self.kernel_size[0], self.kernel_size[1], fan_in=fan_in)
            for _ in range(self.filter_count)
        ]
        self.mask = None

    def init_optimizer_state(self):
        if self.optimizer != "adam":
            return
        kh, kw = self.kernel_size
        self.m_w = [zero_matrix(kh, kw) for _ in range(self.filter_count)]
        self.v_w = [zero_matrix(kh, kw) for _ in range(self.filter_count)]
    
    def __forward_relu(self, input):
        if type(input) == list:
            mask = []
            out = []
            for i in range(len(input)):
                o, m = self.__forward_relu(input[i])
                mask.append(m)
                out.append(o)
            return out, mask
        else:
            if input >= 0:
                return input , 1
            else:
                return 0, 0
    
    def __backward_relu(self, error):
        new_error = []
        for i in range(len(error)):
            new_error.append(elementwise_multiply_matrices(self.mask[i], error[i]))
        return new_error

    def forward(self, input):
        super().forward(input)
        self.y = convolve(input, self.weights, self.stride, self.padding)
        self.output, self.mask = self.__forward_relu(self.y)
        return self.output

    def backward(self, error, layer_input, learning_rate: float, step: int = 1):
        super().backward(error, layer_input, learning_rate, step)
        # update weights
        new_error = self.__backward_relu(error)

        # dilate/upsample, after this, stride will be 1
        dilated_error = []
        for i in range(len(new_error)):
            dilated_error.append(upsample(new_error[i], self.stride))
        
        # print('dilated_error', shape(dilated_error))
        # calculate weight gradient
        delta_w = convolve(layer_input, dilated_error, 1, self.padding)
        # print('delta_w', shape(delta_w))
        new_weights = []
        for i in range(len(self.weights)):
            if self.optimizer == "adam":
                updated, self.m_w[i], self.v_w[i] = adam_update_matrix(
                    self.weights[i],
                    delta_w[i],
                    self.m_w[i],
                    self.v_w[i],
                    step,
                    learning_rate,
                    self.beta1,
                    self.beta2,
                    self.eps,
                )
                new_weights.append(updated)
            else:
                new_weights.append(add_matrices(self.weights[i], multiply_matrix_by_scalar(delta_w[i], learning_rate)))

        # Input gradient: correlate error with 180°-rotated kernels (true conv backprop)
        rotated_weights = [rotate_matrix_180(w) for w in self.weights]
        delta_x = None
        for i in range(len(dilated_error)):
            conv_result = convolve(dilated_error[i:i+1], rotated_weights[i:i+1], 1, self.padding)
            if delta_x:
                delta_x[0] = add_matrices(delta_x[0], conv_result[0])
            else:
                delta_x = conv_result
        
        input_ch, input_h, input_w = shape(layer_input)
        # print(shape(delta_x))
        delta_x = crop(delta_x, (1, input_h, input_w))
        new_error = copy_channel(delta_x, input_ch)
        # print(shape(delta_x))

        # update
        self.weights = new_weights

        return new_error


class MaxPoolLayer(Layer):
    def __init__(self, kernel_size: (int, int), stride: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        # calculated
        self.mask = None

    def forward(self, input):
        super().forward(input)
        self.y, self.mask = max_pool(input, self.kernel_size, self.stride)
        self.output = self.y
        return self.output

    def backward(self, error, layer_input, learning_rate: float, step: int = 1):
        super().backward(error, layer_input, learning_rate, step)
        new_error_shape = shape(self.mask)
        ech, eh, ew = shape(error)
        kh, kw = self.kernel_size
        new_error = self.mask
        for i in range(ech):
            for j in range(eh):
                for k in range(ew):

                    for l in range(j * self.stride, (j * self.stride) + kh):
                        for m in range(k * self.stride, (k * self.stride) + kw):
                            new_error[i][l][m] = self.mask[i][l][m] * error[i][j][k]
        
        return new_error


class Flatten(Layer):
    def __init__(self):
        super().__init__()

    def forward(self, input):
        super().forward(input)
        self.y = flat_2d(input)
        self.output = self.y
        return self.output

    def backward(self, error, layer_input, learning_rate: float, step: int = 1):
        super().backward(error, layer_input, learning_rate, step)
        input_shape = shape(layer_input)
        error = reshape(error, input_shape)
        return error

class Network:
    def __init__(
        self,
        layers: list[Layer],
        learning_rate: float = 0.01,
        epochs: int = 100,
        is_categorical: bool = False,
        enable_logging: bool = False,
        optimizer: str = "sgd",
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        self.layers = layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.training_loss_history = []
        self.validation_loss_history = []
        self.training_accuracy_history = []
        self.validation_accuracy_history = []
        self.layer_weight_history = []
        self.is_categorical = is_categorical
        self.enable_logging = enable_logging
        self.optimizer = optimizer
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        for layer in layers:
            layer.enable_logging = enable_logging
            layer.optimizer = optimizer
            layer.beta1 = beta1
            layer.beta2 = beta2
            layer.eps = eps
            layer.init_optimizer_state()

    def __str__(self):
        return f"Network({',\n\t'.join(str(layer) for layer in self.layers)})"

    def forward(self, input):
        for layer in self.layers:
            input = layer.forward(input)
        return input
    
    def backward(self, error, learning_rate: float):
        self.t += 1
        for i in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[i]
            if isinstance(layer, InputLayer):
                continue
            
            layer_input = self.layers[i - 1].output
            error = layer.backward(error, layer_input, learning_rate, step=self.t)
    
    def train(self, training_data, validation_data, test_data):
        def _predicted_one_hot(output):
            # output is a 1xK probability row (softmax). Use argmax class prediction.
            k = len(output[0])
            pred_idx = 0
            best = output[0][0]
            for idx in range(1, k):
                if output[0][idx] > best:
                    best = output[0][idx]
                    pred_idx = idx
            pred = [[0.0 for _ in range(k)]]
            pred[0][pred_idx] = 1.0
            return pred
        
        best_loss = None
        epochs_without_improvement = 0
        min_delta = 1e-6
        patience = 10
        for epoch in range(self.epochs):
            training_loss = 0
            validation_loss = 0
            training_correct = 0
            validation_correct = 0
            training_input, training_target = training_data
            n_train = len(training_input)
            last_percent = -1
            bar_width = 100
            for i in range(n_train):
                input = training_input[i]
                target = training_target[i]
                output = self.forward(input)
                error, loss = softmax_cross_entropy_error(target, output)
                training_loss += loss
                self.backward(error, self.learning_rate)
                percent = int(((i + 1) / n_train) * 100)
                if percent != last_percent:
                    filled = "|" * percent
                    empty = "." * (bar_width - percent)
                    line = f'Epoch {epoch + 1}/{self.epochs}: [{filled}{empty}] {percent}%'
                    # \r = start of line, \033[K = clear rest of line, then reprint
                    print(f'\r\033[K{line}', end='', flush=True)
                    last_percent = percent
         
                if self.is_categorical and target == _predicted_one_hot(output):
                    training_correct += 1
            print()
            self.layer_weight_history.append(self.layers[1].weights)
            self.training_loss_history.append(training_loss)
            if self.is_categorical:
                self.training_accuracy_history.append(training_correct / len(training_input))

            # Validation phase
            validation_input, validation_target = validation_data
            for i in range(len(validation_input)):
                input = validation_input[i]
                target = validation_target[i]
                output = self.forward(input)
                _, loss = softmax_cross_entropy_error(target, output)
                validation_loss += loss
                if self.is_categorical and target == _predicted_one_hot(output):
                    validation_correct += 1
            self.validation_loss_history.append(validation_loss)
            if self.is_categorical:
                self.validation_accuracy_history.append(validation_correct / len(validation_input))
                print(f"Epoch {epoch + 1}/{self.epochs} | "
                  f"train_loss={self.training_loss_history[-1]:.6f} | "
                  f"val_loss={self.validation_loss_history[-1]:.6f} | "
                  f"train_acc={self.training_accuracy_history[-1]:.6f} | "
                  f"val_acc={self.validation_accuracy_history[-1]:.6f}")
            else:
                print(f"Epoch {epoch + 1}/{self.epochs} | "
                  f"train_loss={self.training_loss_history[-1]:.6f} | "
                  f"val_loss={self.validation_loss_history[-1]:.6f}")
            

            # Stop criteria
            # 1. SUCCESS STOP: Loss Threshold
            if training_loss < 0.0001:
                print(f"Goal reached at epoch {epoch}")
                break

            # 2. NO LEARNING / overfitting guard using validation loss patience
            if best_loss is None:
                best_loss = validation_loss
                epochs_without_improvement = 0
            elif validation_loss < (best_loss - min_delta):
                best_loss = validation_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            
            if epochs_without_improvement >= patience:
                print(f"Early stop: no validation improvement over last {patience} epochs at epoch {epoch + 1}")
                break
            

        # Test phase
        test_input, test_target = test_data
        test_error_sum = 0
        correct_predictions = 0
        for i in range(len(test_input)):
            input = test_input[i]
            target = test_target[i]
            output = self.forward(input)
            if self.is_categorical and target == _predicted_one_hot(output):
                correct_predictions += 1
            _, loss = softmax_cross_entropy_error(target, output)
            test_error_sum += loss
        print(f"test -> error: {test_error_sum}")
        if self.is_categorical:
            print(f"test -> accuracy: {correct_predictions / len(test_input)}")

    def plot_history(self) -> None:
        """
        Plot loss/accuracy histories (matplotlib).
        Kept separate so homeworks can choose whether to show plots.
        """
        # loss
        plt.figure()
        plt.plot(self.training_loss_history, label=f"Train loss (epochs={len(self.training_loss_history)})")
        plt.plot(self.validation_loss_history, label=f"Val loss (epochs={len(self.validation_loss_history)})")
        plt.title("Loss (error)")
        plt.xlabel("Epoch")
        plt.ylabel("error")
        plt.legend()

        # accuracy
        if self.is_categorical and self.training_accuracy_history and self.validation_accuracy_history:
            plt.figure()
            plt.plot(self.training_accuracy_history, label="Train acc")
            plt.plot(self.validation_accuracy_history, label="Val acc")
            plt.title("Accuracy (rounded outputs)")
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy")
            plt.legend()

        plt.show()
