# examples/simple_optimization.py
import numpy as np
from ..core.tensor import Tensor
from ..algorithms.optimizers import SGD, Adam
from ..algorithms.solvers import GradientDescent, NewtonMethod

def quadratic_optimization():
    print("Quadratic Function Optimization")
    
    def f(x):
        return x[0]**2 + x[1]**2 + 2*x[0] + 4*x[1] + 1
    
    x0 = Tensor([10.0, -5.0], requires_grad=True)
    
    gd_solver = GradientDescent(f, x0, lr=0.1, max_iter=100)
    x_opt_gd = gd_solver.solve()
    
    print(f"Gradient Descent: x = {x_opt_gd.data}, f(x) = {f(x_opt_gd).data}")
    
    nm_solver = NewtonMethod(f, x0, max_iter=10)
    x_opt_nm = nm_solver.solve()
    
    print(f"Newton Method: x = {x_opt_nm.data}, f(x) = {f(x_opt_nm).data}")

def rosenbrock_optimization():
    print("\nRosenbrock Function Optimization")
    
    def rosenbrock(x):
        return 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2
    
    x0 = Tensor([0.0, 0.0], requires_grad=True)
    
    gd_solver = GradientDescent(rosenbrock, x0, lr=0.001, max_iter=1000)
    x_opt_gd = gd_solver.solve()
    
    print(f"Gradient Descent: x = {x_opt_gd.data}, f(x) = {rosenbrock(x_opt_gd).data}")
    
    x0_newton = Tensor([-1.0, 1.0], requires_grad=True)
    nm_solver = NewtonMethod(rosenbrock, x0_newton, max_iter=50)
    x_opt_nm = nm_solver.solve()
    
    print(f"Newton Method: x = {x_opt_nm.data}, f(x) = {rosenbrock(x_opt_nm).data}")

if __name__ == "__main__":
    quadratic_optimization()
    rosenbrock_optimization()