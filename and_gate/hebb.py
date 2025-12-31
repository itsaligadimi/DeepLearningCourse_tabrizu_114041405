hebb_X = [[0, 0], [0, 1], [1, 0], [1, 1]]
hebb_target = [[-1], [-1], [-1], [1]]

class Hebb:
    def __init__(self):
        self.weights = [0, 0]
        self.bias = 0
        self.learning_rate = 0.1
        self.epochs = 20

    def hebb_train(self):
        print(f"Epoch, X0, X1, Bias, YNI,  y,  t, ∆w0, ∆w1, ∆b, w0, w1,  b")
        for epoch in range(self.epochs):
            for i in range(len(hebb_X)):
                x0, x1 = hebb_X[i]
                t = hebb_target[i][0]
                y_ni = self.run_forward([x0, x1])
                y = self.activation_function(y_ni)
                dw0 = self.learning_rate * t * x0
                dw1 = self.learning_rate * t * x1
                db = self.learning_rate * t
                # update weights using Hebbian rule
                self.update_weights([x0, x1], t)
                print(f"{epoch:5d}, {x0:2d}, {x1:2d},    1, {y_ni:5.1f}, {y:5.1f}, {t:2d}, {dw0:5.1f}, {dw1:5.1f}, {db:4.1f}, {self.weights[0]:5.1f}, {self.weights[1]:5.1f}, {self.bias:4.1f}")
                                                                    
    def run_forward(self, X):
        return X[0] * self.weights[0] + X[1] * self.weights[1] + self.bias
        
    def activation_function(self, y):
        return y

    def update_weights(self, X, target):
        self.weights[0] = self.weights[0] + target * X[0] * self.learning_rate
        self.weights[1] = self.weights[1] + target * X[1] * self.learning_rate
        self.bias = self.bias + target * self.learning_rate
        return self.weights, self.bias


if __name__ == "__main__":
    hebb = Hebb()
    hebb.hebb_train()

    # get user input and run the hebb
    while True:
        user_input = input("Enter first number: ")
        if user_input == "q":
            break
        user_input2 = input("Enter second number: ")
        if user_input2 == "q":
            break
        result = hebb.run_forward([int(user_input), int(user_input2)])
        print(f"Result: {result}")