from minigrad.layer import Layer

class MLP:
    def __init__(self, n_inputs, n_outs):
        self.layers = []
        size = [n_inputs] + n_outs

        for i in range(len(size) - 1):
            layer = Layer(size[i], size[i + 1])
            self.layers.append(layer)

    def __call__(self, inputs):
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params