# core/__init__.py
from .tensor import Tensor
from .autodiff import Function, backward
from .operations import *

__all__ = ['Tensor', 'Function', 'backward']