# core/operations.py
import numpy as np
from .autodiff import Function, Context

class Add(Function):
    @staticmethod
    def forward(ctx, a, b):
        if isinstance(a, (int, float)):
            a = np.array(a)
        if isinstance(b, (int, float)):
            b = np.array(b)
        return a + b

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, grad_output

def _add(a, b):
    if isinstance(a, (int, float)):
        a = Tensor([a])
    if isinstance(b, (int, float)):
        b = Tensor([b])
    return Add.apply(a, b)

class Mul(Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a.data, b.data)
        return a.data * b.data

    @staticmethod
    def backward(ctx, grad_output):
        a_data, b_data = ctx.saved_tensors
        return grad_output * b_data, grad_output * a_data

def _mul(a, b):
    if isinstance(a, (int, float)):
        a = Tensor([a])
    if isinstance(b, (int, float)):
        b = Tensor([b])
    return Mul.apply(a, b)

class Pow(Function):
    @staticmethod
    def forward(ctx, a, exponent):
        ctx.save_for_backward(a.data, exponent)
        return np.power(a.data, exponent)

    @staticmethod
    def backward(ctx, grad_output):
        a_data, exponent = ctx.saved_tensors
        return grad_output * exponent * np.power(a_data, exponent - 1), None

def _pow(a, exponent):
    return Pow.apply(a, exponent)

class Neg(Function):
    @staticmethod
    def forward(ctx, a):
        return -a.data

    @staticmethod
    def backward(ctx, grad_output):
        return -grad_output

def _neg(a):
    return Neg.apply(a)

class Sub(Function):
    @staticmethod
    def forward(ctx, a, b):
        if isinstance(a, (int, float)):
            a = np.array(a)
        if isinstance(b, (int, float)):
            b = np.array(b)
        return a - b

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, -grad_output

def _sub(a, b):
    if isinstance(a, (int, float)):
        a = Tensor([a])
    if isinstance(b, (int, float)):
        b = Tensor([b])
    return Sub.apply(a, b)

class Div(Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a.data, b.data)
        return a.data / b.data

    @staticmethod
    def backward(ctx, grad_output):
        a_data, b_data = ctx.saved_tensors
        return grad_output / b_data, -grad_output * a_data / (b_data ** 2)

def _div(a, b):
    if isinstance(a, (int, float)):
        a = Tensor([a])
    if isinstance(b, (int, float)):
        b = Tensor([b])
    return Div.apply(a, b)

class MatMul(Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a.data, b.data)
        return np.matmul(a.data, b.data)

    @staticmethod
    def backward(ctx, grad_output):
        a_data, b_data = ctx.saved_tensors
        return np.matmul(grad_output, b_data.T), np.matmul(a_data.T, grad_output)

def _matmul(a, b):
    return MatMul.apply(a, b)

class Sum(Function):
    @staticmethod
    def forward(ctx, a, axis, keepdims):
        ctx.save_for_backward(a.data, axis, keepdims)
        return np.sum(a.data, axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(ctx, grad_output):
        a_data, axis, keepdims = ctx.saved_tensors
        if axis is not None and not keepdims:
            grad_output = np.expand_dims(grad_output, axis=axis)
        return np.ones_like(a_data) * grad_output

def _sum(a, axis=None, keepdims=False):
    return Sum.apply(a, axis, keepdims)

class Mean(Function):
    @staticmethod
    def forward(ctx, a, axis, keepdims):
        ctx.save_for_backward(a.data, axis, keepdims)
        return np.mean(a.data, axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(ctx, grad_output):
        a_data, axis, keepdims = ctx.saved_tensors
        if axis is None:
            div = np.prod(a_data.shape)
        else:
            div = np.prod([a_data.shape[i] for i in axis]) if isinstance(axis, tuple) else a_data.shape[axis]
        
        if not keepdims and axis is not None:
            grad_output = np.expand_dims(grad_output, axis=axis)
        
        return np.ones_like(a_data) * grad_output / div

def _mean(a, axis=None, keepdims=False):
    return Mean.apply(a, axis, keepdims)

class Exp(Function):
    @staticmethod
    def forward(ctx, a):
        ctx.save_for_backward(a.data)
        return np.exp(a.data)

    @staticmethod
    def backward(ctx, grad_output):
        a_data, = ctx.saved_tensors
        return grad_output * np.exp(a_data)

def _exp(a):
    return Exp.apply(a)

class Log(Function):
    @staticmethod
    def forward(ctx, a):
        ctx.save_for_backward(a.data)
        return np.log(a.data)

    @staticmethod
    def backward(ctx, grad_output):
        a_data, = ctx.saved_tensors
        return grad_output / a_data

def _log(a):
    return Log.apply(a)

class Reshape(Function):
    @staticmethod
    def forward(ctx, a, shape):
        ctx.save_for_backward(a.shape)
        return a.data.reshape(shape)

    @staticmethod
    def backward(ctx, grad_output):
        old_shape, = ctx.saved_tensors
        return grad_output.reshape(old_shape)

def _reshape(a, shape):
    return Reshape.apply(a, shape)

class Transpose(Function):
    @staticmethod
    def forward(ctx, a, axes):
        ctx.save_for_backward(axes)
        return np.transpose(a.data, axes)

    @staticmethod
    def backward(ctx, grad_output):
        axes, = ctx.saved_tensors
        if axes is None:
            return grad_output.T
        inv_axes = np.argsort(axes)
        return np.transpose(grad_output, inv_axes)

def _transpose(a, axes=None):
    return Transpose.apply(a, axes)

class Slice(Function):
    @staticmethod
    def forward(ctx, a, idx):
        ctx.save_for_backward(a.shape, idx)
        return a.data[idx]

    @staticmethod
    def backward(ctx, grad_output):
        old_shape, idx = ctx.saved_tensors
        grad_input = np.zeros(old_shape)
        grad_input[idx] = grad_output
        return grad_input

def _slice(a, idx):
    return Slice.apply(a, idx)