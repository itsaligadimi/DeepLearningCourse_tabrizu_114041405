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
        if x >= 0:
            z = math.exp(-x)
            return 1 / (1 + z)
        else:
            z = math.exp(x)
            return z / (1 + z)
    def derivative(x):
        return func(x) * (1 - func(x))
    return func, derivative

def softmax():
    """
    Softmax over one row of logits (vector of length K).

    The forward callable expects ``z`` as a list of floats (one row of pre-activations)
    and returns a list of probabilities of the same length. This is not an element-wise
    scalar map; ``FcLayer`` detects this via ``_is_softmax_vector`` and applies it to
    ``self.y[0]`` only.

    For training with cross-entropy, use ``softmax_cross_entropy_error`` in ``utils``,
    which returns a row matrix gradient consistent with the rest of this codebase
    (same role as ``target - output`` for MSE before the activation derivative).

    The derivative returned here is only a placeholder for API symmetry; softmax
    backward is handled in ``FcLayer.backward`` when combined with that loss.
    """
    def func(z_row):
        if not z_row:
            return []
        # Guard against non-finite logits so one bad value doesn't poison the row.
        safe_row = [t if math.isfinite(t) else 0.0 for t in z_row]
        m = max(safe_row)
        exps = [math.exp(t - m) for t in safe_row]
        s = sum(exps)
        if (not math.isfinite(s)) or s <= 0:
            n = len(z_row)
            return [1.0 / n] * n
        probs = [e / s for e in exps]
        # Final safety: if any probability is non-finite, return uniform.
        if any(not math.isfinite(p) for p in probs):
            n = len(z_row)
            return [1.0 / n] * n
        return probs

    func._is_softmax_vector = True

    def derivative(_x):
        return 1.0

    return func, derivative

def relu():
    """
    ReLU function
    """
    def func(x):
        return max(x, 0)
    def derivative(x):
        return 0 if x < 0 else 1
    return func, derivative