# core/autodiff.py
import numpy as np
from typing import List, Callable

class Function:
    @staticmethod
    def forward(ctx, *args, **kwargs):
        raise NotImplementedError

    @staticmethod
    def backward(ctx, grad_output):
        raise NotImplementedError

    @classmethod
    def apply(cls, *args, **kwargs):
        ctx = Context()
        output = cls.forward(ctx, *args, **kwargs)
        
        if isinstance(output, tuple):
            outputs = [Tensor(x, requires_grad=any(arg.requires_grad for arg in args if hasattr(arg, 'requires_grad'))) for x in output]
        else:
            outputs = Tensor(output, requires_grad=any(arg.requires_grad for arg in args if hasattr(arg, 'requires_grad')))
        
        if outputs.requires_grad:
            def _backward():
                grad_outputs = outputs.grad
                if not isinstance(grad_outputs, np.ndarray):
                    grad_outputs = np.array(grad_outputs)
                
                if isinstance(output, tuple):
                    grads = cls.backward(ctx, [grad_outputs[i] for i in range(len(output))])
                else:
                    grads = cls.backward(ctx, grad_outputs)
                
                if not isinstance(grads, tuple):
                    grads = (grads,)
                
                for i, arg in enumerate(args):
                    if hasattr(arg, 'requires_grad') and arg.requires_grad:
                        if grads[i] is not None:
                            if arg.grad is None:
                                arg.grad = np.zeros_like(arg.data)
                            arg.grad += grads[i]
            
            outputs._backward = _backward
            outputs._prev = set(arg for arg in args if hasattr(arg, 'requires_grad'))
        
        return outputs

class Context:
    def __init__(self):
        self.saved_tensors = []

    def save_for_backward(self, *args):
        self.saved_tensors = args

def backward(tensor, gradient=None):
    tensor.backward(gradient)