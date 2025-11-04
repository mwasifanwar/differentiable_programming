# main.py
import argparse
from examples.simple_optimization import quadratic_optimization, rosenbrock_optimization
from examples.neural_network import linear_regression, mnist_classification
from examples.pendulum_control import pendulum_swingup, cartpole_balance

def main():
    parser = argparse.ArgumentParser(description="Differentiable Programming Framework")
    parser.add_argument('--example', choices=['quadratic', 'rosenbrock', 'linear', 'mnist', 'pendulum', 'cartpole', 'all'], 
                       default='all', help='Example to run')
    
    args = parser.parse_args()
    
    examples = {
        'quadratic': quadratic_optimization,
        'rosenbrock': rosenbrock_optimization,
        'linear': linear_regression,
        'mnist': mnist_classification,
        'pendulum': pendulum_swingup,
        'cartpole': cartpole_balance
    }
    
    if args.example == 'all':
        for name, func in examples.items():
            print(f"\n{'='*50}")
            print(f"Running {name} example...")
            print('='*50)
            func()
    else:
        examples[args.example]()

if __name__ == "__main__":
    main()