import random
from minigrad.value import Value

class Neuron:
    def __init__(self, n_inputs):
        self.weights = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.bias = Value(random.uniform(-1, 1))

    def __call__(self, inputs):
        weighted_sum = sum((w * x for w, x in zip(self.weights, inputs)), self.bias)
        out = weighted_sum.tanh()
        return out
    
    def parameters(self):
        return self.weights + [self.bias]