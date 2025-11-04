# core/tensor.py
import numpy as np
from typing import Union, List, Tuple, Optional

class Tensor:
    def __init__(self, data, requires_grad=False, _children=(), _op=''):
        self.data = np.array(data, dtype=np.float32)
        self.requires_grad = requires_grad
        self.grad = None
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        
        if self.requires_grad:
            self.zero_grad()

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    def backward(self, gradient=None):
        if gradient is None:
            gradient = np.ones_like(self.data)
        
        self.grad = gradient
        
        topo = []
        visited = set()
        
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        
        build_topo(self)
        
        for v in reversed(topo):
            v._backward()

    def __add__(self, other):
        return _add(self, other)

    def __mul__(self, other):
        return _mul(self, other)

    def __pow__(self, other):
        return _pow(self, other)

    def __neg__(self):
        return _neg(self)

    def __sub__(self, other):
        return _sub(self, other)

    def __truediv__(self, other):
        return _div(self, other)

    def __radd__(self, other):
        return _add(other, self)

    def __rmul__(self, other):
        return _mul(other, self)

    def __rsub__(self, other):
        return _sub(other, self)

    def __rtruediv__(self, other):
        return _div(other, self)

    def __matmul__(self, other):
        return _matmul(self, other)

    def __getitem__(self, idx):
        return _slice(self, idx)

    def sum(self, axis=None, keepdims=False):
        return _sum(self, axis, keepdims)

    def mean(self, axis=None, keepdims=False):
        return _mean(self, axis, keepdims)

    def exp(self):
        return _exp(self)

    def log(self):
        return _log(self)

    def reshape(self, shape):
        return _reshape(self, shape)

    def transpose(self, axes=None):
        return _transpose(self, axes)

    def __repr__(self):
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"

    def numpy(self):
        return self.data.copy()

    def item(self):
        return self.data.item()