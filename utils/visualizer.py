# utils/visualizer.py
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Optional
from graphviz import Digraph

class GraphVisualizer:
    def __init__(self):
        self.graph = Digraph(format='png', graph_attr={'rankdir': 'TB'})

    def trace(self, node, visited=None):
        if visited is None:
            visited = set()
        if node in visited:
            return
        visited.add(node)
        
        self.graph.node(str(id(node)), label=f'{node._op} | shape {node.shape}', shape='record')
        
        for child in node._prev:
            self.graph.edge(str(id(child)), str(id(node)))
            self.trace(child, visited)

    def draw(self, tensor, filename='computational_graph'):
        self.trace(tensor)
        return self.graph.render(filename, cleanup=True)

class TrainingMonitor:
    def __init__(self):
        self.loss_history = []
        self.param_history = []
        self.grad_history = []

    def record(self, loss, parameters=None, gradients=None):
        self.loss_history.append(loss)
        if parameters is not None:
            self.param_history.append([p.data.copy() for p in parameters])
        if gradients is not None:
            self.grad_history.append([p.grad.copy() for p in parameters if p.grad is not None])

    def plot_loss(self, window: int = 100):
        if len(self.loss_history) == 0:
            return
            
        plt.figure(figsize=(10, 6))
        
        if len(self.loss_history) > window:
            smoothed = np.convolve(self.loss_history, np.ones(window)/window, mode='valid')
            plt.plot(smoothed, label=f'Smoothed (window={window})')
            plt.plot(self.loss_history, alpha=0.3, label='Raw')
        else:
            plt.plot(self.loss_history, label='Loss')
            
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.legend()
        plt.grid(True)
        plt.show()

    def plot_gradients(self):
        if len(self.grad_history) == 0:
            return
            
        plt.figure(figsize=(10, 6))
        
        for i in range(len(self.grad_history[0])):
            grad_norms = [np.linalg.norm(epoch[i]) for epoch in self.grad_history]
            plt.plot(grad_norms, label=f'Param {i}')
            
        plt.xlabel('Iteration')
        plt.ylabel('Gradient Norm')
        plt.title('Gradient Norms')
        plt.legend()
        plt.grid(True)
        plt.show()

    def plot_parameters(self):
        if len(self.param_history) == 0:
            return
            
        plt.figure(figsize=(10, 6))
        
        for i in range(len(self.param_history[0])):
            param_norms = [np.linalg.norm(epoch[i]) for epoch in self.param_history]
            plt.plot(param_norms, label=f'Param {i}')
            
        plt.xlabel('Iteration')
        plt.ylabel('Parameter Norm')
        plt.title('Parameter Norms')
        plt.legend()
        plt.grid(True)
        plt.show()