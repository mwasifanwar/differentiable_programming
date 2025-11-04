# models/nn.py
import numpy as np
from typing import List, Tuple, Optional, Callable
from ..core.tensor import Tensor
from ..core.operations import *

class Parameter(Tensor):
    def __init__(self, data):
        super().__init__(data, requires_grad=True)

class Linear:
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        self.in_features = in_features
        self.out_features = out_features
        
        scale = np.sqrt(1.0 / in_features)
        self.weight = Parameter(np.random.uniform(-scale, scale, (out_features, in_features)))
        
        if bias:
            self.bias = Parameter(np.random.uniform(-scale, scale, (out_features,)))
        else:
            self.bias = None

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        output = x @ self.weight.T
        if self.bias is not None:
            output = output + self.bias
        return output

    def parameters(self):
        if self.bias is not None:
            return [self.weight, self.bias]
        return [self.weight]

class ReLU:
    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        return Tensor(np.maximum(0, x.data), requires_grad=x.requires_grad)

    def parameters(self):
        return []

class Sigmoid:
    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        return 1 / (1 + (-x).exp())

    def parameters(self):
        return []

class Tanh:
    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        return (x.exp() - (-x).exp()) / (x.exp() + (-x).exp())

    def parameters(self):
        return []

class Sequential:
    def __init__(self, *layers):
        self.layers = layers

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

class MLP:
    def __init__(self, layers: List[int], activation: str = 'relu'):
        self.layers = []
        
        for i in range(len(layers) - 1):
            self.layers.append(Linear(layers[i], layers[i+1]))
            if i < len(layers) - 2:
                if activation == 'relu':
                    self.layers.append(ReLU())
                elif activation == 'sigmoid':
                    self.layers.append(Sigmoid())
                elif activation == 'tanh':
                    self.layers.append(Tanh())
        
        self.network = Sequential(*self.layers)

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)

    def parameters(self):
        return self.network.parameters()