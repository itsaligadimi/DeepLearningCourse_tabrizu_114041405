import math

def linear():
    """
    Linear activation function: f(x) = x
    Derivative: f'(x) = 1
    """
    def func(x):
        return x
    
    def derivative(x):
        return 1
    return func, derivative


def sigmoid():
    """
    Sigmoid activation function: f(x) = 1 / (1 + exp(-x))
    Derivative: f'(x) = f(x) * (1 - f(x))
    """
    def func(x):
        return 1 / (1 + math.exp(-x))
    def derivative(x):
        return func(x) * (1 - func(x))
    return func, derivative
