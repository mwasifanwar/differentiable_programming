# models/dynamics.py
import numpy as np
from typing import Tuple
from ..core.tensor import Tensor

class Pendulum:
    def __init__(self, mass: float = 1.0, length: float = 1.0, gravity: float = 9.81, damping: float = 0.1):
        self.mass = mass
        self.length = length
        self.gravity = gravity
        self.damping = damping

    def dynamics(self, state: Tensor, control: Tensor) -> Tensor:
        theta, theta_dot = state.data
        u = control.data.item()
        
        theta_dot_dot = (u - self.mass * self.gravity * self.length * np.sin(theta) - 
                        self.damping * theta_dot) / (self.mass * self.length ** 2)
        
        return Tensor([theta_dot, theta_dot_dot])

    def step(self, state: Tensor, control: Tensor, dt: float = 0.01) -> Tensor:
        k1 = self.dynamics(state, control)
        k2 = self.dynamics(state + k1 * dt/2, control)
        k3 = self.dynamics(state + k2 * dt/2, control)
        k4 = self.dynamics(state + k3 * dt, control)
        
        new_state = state + (k1 + 2*k2 + 2*k3 + k4) * dt / 6
        return new_state

class CartPole:
    def __init__(self, cart_mass: float = 1.0, pole_mass: float = 0.1, pole_length: float = 1.0, 
                 gravity: float = 9.81):
        self.cart_mass = cart_mass
        self.pole_mass = pole_mass
        self.pole_length = pole_length
        self.gravity = gravity
        self.total_mass = cart_mass + pole_mass

    def dynamics(self, state: Tensor, control: Tensor) -> Tensor:
        x, x_dot, theta, theta_dot = state.data
        u = control.data.item()
        
        costheta = np.cos(theta)
        sintheta = np.sin(theta)
        
        temp = (u + self.pole_mass * self.pole_length * theta_dot ** 2 * sintheta) / self.total_mass
        theta_dot_dot = (self.gravity * sintheta - costheta * temp) / \
                       (self.pole_length * (4/3 - self.pole_mass * costheta ** 2 / self.total_mass))
        x_dot_dot = temp - self.pole_mass * self.pole_length * theta_dot_dot * costheta / self.total_mass
        
        return Tensor([x_dot, x_dot_dot, theta_dot, theta_dot_dot])

    def step(self, state: Tensor, control: Tensor, dt: float = 0.01) -> Tensor:
        k1 = self.dynamics(state, control)
        k2 = self.dynamics(state + k1 * dt/2, control)
        k3 = self.dynamics(state + k2 * dt/2, control)
        k4 = self.dynamics(state + k3 * dt, control)
        
        new_state = state + (k1 + 2*k2 + 2*k3 + k4) * dt / 6
        return new_state

class DroneDynamics:
    def __init__(self, mass: float = 1.0, inertia: np.ndarray = None, gravity: float = 9.81):
        self.mass = mass
        self.gravity = gravity
        self.inertia = inertia if inertia is not None else np.diag([0.1, 0.1, 0.2])
        self.inv_inertia = np.linalg.inv(self.inertia)

    def dynamics(self, state: Tensor, control: Tensor) -> Tensor:
        pos = state.data[0:3]
        vel = state.data[3:6]
        quat = state.data[6:10]
        omega = state.data[10:13]
        
        u1, u2, u3, u4 = control.data
        
        R = self._quat_to_rot(quat)
        
        acceleration = np.array([0, 0, -self.gravity]) + R @ np.array([0, 0, u1]) / self.mass
        omega_dot = self.inv_inertia @ (np.array([u2, u3, u4]) - np.cross(omega, self.inertia @ omega))
        quat_dot = 0.5 * self._quat_mult(quat, np.concatenate([[0], omega]))
        
        return Tensor(np.concatenate([vel, acceleration, quat_dot, omega_dot]))

    def step(self, state: Tensor, control: Tensor, dt: float = 0.01) -> Tensor:
        k1 = self.dynamics(state, control)
        k2 = self.dynamics(state + k1 * dt/2, control)
        k3 = self.dynamics(state + k2 * dt/2, control)
        k4 = self.dynamics(state + k3 * dt, control)
        
        new_state = state + (k1 + 2*k2 + 2*k3 + k4) * dt / 6
        new_state.data[6:10] = self._normalize_quat(new_state.data[6:10])
        return new_state

    def _quat_to_rot(self, quat: np.ndarray) -> np.ndarray:
        qw, qx, qy, qz = quat
        return np.array([
            [1-2*(qy**2+qz**2), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)],
            [2*(qx*qy+qw*qz), 1-2*(qx**2+qz**2), 2*(qy*qz-qw*qx)],
            [2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx**2+qy**2)]
        ])

    def _quat_mult(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])

    def _normalize_quat(self, quat: np.ndarray) -> np.ndarray:
        return quat / np.linalg.norm(quat)