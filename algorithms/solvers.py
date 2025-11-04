# algorithms/solvers.py
import numpy as np
from typing import Callable, Tuple, Optional
from ..core.tensor import Tensor

class GradientDescent:
    def __init__(self, f: Callable, x0: Tensor, lr: float = 0.01, max_iter: int = 1000, tol: float = 1e-6):
        self.f = f
        self.x = x0
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.history = []

    def solve(self) -> Tensor:
        for i in range(self.max_iter):
            self.x.requires_grad = True
            y = self.f(self.x)
            y.backward()
            
            grad = self.x.grad
            update = self.lr * grad
            
            if np.linalg.norm(update) < self.tol:
                break
                
            self.x.data -= update
            self.x.zero_grad()
            
            self.history.append(self.x.data.copy())
            
        return self.x

class NewtonMethod:
    def __init__(self, f: Callable, x0: Tensor, max_iter: int = 100, tol: float = 1e-6):
        self.f = f
        self.x = x0
        self.max_iter = max_iter
        self.tol = tol
        self.history = []

    def solve(self) -> Tensor:
        for i in range(self.max_iter):
            self.x.requires_grad = True
            y = self.f(self.x)
            y.backward()
            
            grad = self.x.grad
            
            hessian = self._compute_hessian()
            
            try:
                step = np.linalg.solve(hessian, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hessian, grad, rcond=None)[0]
            
            if np.linalg.norm(step) < self.tol:
                break
                
            self.x.data -= step
            self.x.zero_grad()
            
            self.history.append(self.x.data.copy())
            
        return self.x

    def _compute_hessian(self) -> np.ndarray:
        n = self.x.data.size
        hessian = np.zeros((n, n))
        
        for i in range(n):
            self.x.requires_grad = True
            y = self.f(self.x)
            y.backward()
            
            grad_i = self.x.grad.flatten()
            hessian[i, :] = grad_i
            
            self.x.zero_grad()
            
        return (hessian + hessian.T) / 2

class ConjugateGradient:
    def __init__(self, A: np.ndarray, b: np.ndarray, x0: Optional[Tensor] = None, max_iter: int = None, tol: float = 1e-6):
        self.A = A
        self.b = b
        self.x = x0 if x0 is not None else Tensor(np.zeros_like(b))
        self.max_iter = max_iter if max_iter is not None else len(b)
        self.tol = tol
        self.history = []

    def solve(self) -> Tensor:
        x = self.x.data.flatten()
        b = self.b.flatten()
        r = b - self.A @ x
        p = r.copy()
        rs_old = r @ r
        
        for i in range(self.max_iter):
            Ap = self.A @ p
            alpha = rs_old / (p @ Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = r @ r
            
            if np.sqrt(rs_new) < self.tol:
                break
                
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
            
            self.history.append(x.copy())
        
        self.x.data = x.reshape(self.x.shape)
        return self.x