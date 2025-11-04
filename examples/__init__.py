# examples/__init__.py
from .simple_optimization import quadratic_optimization, rosenbrock_optimization
from .neural_network import linear_regression, mnist_classification
from .pendulum_control import pendulum_swingup, cartpole_balance

__all__ = ['quadratic_optimization', 'rosenbrock_optimization', 
           'linear_regression', 'mnist_classification',
           'pendulum_swingup', 'cartpole_balance']