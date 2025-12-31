data_X = [[0, 0], [0, 1], [1, 0], [1, 1]]
data_target = [[0], [0], [0], [1]]

class Adaline:
    def __init__(self):
        self.weights = [-0.5, 0.5]
        self.bias = 1
        self.learning_rate = 0.5
        self.epochs = 10

    def adaline_train(self):
        print(f"Epoch, X0, X1, Bias, YNI,  y,  t, ∆w0, ∆w1, ∆b, w0, w1,  b")
        for epoch in range(self.epochs):
            for i in range(len(data_X)):
                y_ni = self.run_forward(data_X[i])
                y = self.activation_function(y_ni)
                w = [0, 0]
                b = 0
                if y != data_target[i][0]:
                    w, b = self.update_weights(data_X[i], data_target[i][0], y)
                self.weights[0] = self.weights[0] + w[0]
                self.weights[1] = self.weights[1] + w[1]
                self.bias = self.bias + b
                print(f"{epoch:5d}, {data_X[i][0]:2d}, {data_X[i][1]:2d},    1, {y_ni:5.1f}, {y:5.1f}, {data_target[i][0]:2d}, {w[0]:5.1f}, {w[1]:5.1f}, {b:5.1f}, {self.weights[0]:5.1f}, {self.weights[1]:5.1f}, {self.bias:5.1f}")
                                                                    
    def run_forward(self, X):
        return X[0] * self.weights[0] + X[1] * self.weights[1] + self.bias

    def activation_function(self, y):
        return y

    def update_weights(self, X, target, y):
        w = [0, 0]
        w[0] = self.learning_rate * (target - y) * X[0]
        w[1] = self.learning_rate * (target - y) * X[1]
        b = self.learning_rate * (target - y)
        return w, b


if __name__ == "__main__":
    adaline = Adaline()
    adaline.adaline_train()

    # get user input and run the adaline
    while True:
        user_input = input("Enter first number: ")
        if user_input == "q":
            break
        user_input2 = input("Enter second number: ")
        if user_input2 == "q":
            break
        result = adaline.run_forward([int(user_input), int(user_input2)])
        print(f"Result: {result}")