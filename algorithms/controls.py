# algorithms/controls.py
import numpy as np
from typing import Tuple, Optional
from ..core.tensor import Tensor

class PIDController:
    def __init__(self, kp: float = 1.0, ki: float = 0.0, kd: float = 0.0, dt: float = 0.01):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.integral = 0.0
        self.previous_error = 0.0

    def compute(self, setpoint: float, current_value: float) -> float:
        error = setpoint - current_value
        self.integral += error * self.dt
        derivative = (error - self.previous_error) / self.dt
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.previous_error = error
        return output

    def reset(self):
        self.integral = 0.0
        self.previous_error = 0.0

class LQRController:
    def __init__(self, A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray):
        self.A = A
        self.B = B
        self.Q = Q
        self.R = R
        self.K = None
        self._compute_gain()

    def _compute_gain(self):
        P = self._solve_riccati()
        self.K = np.linalg.inv(self.R + self.B.T @ P @ self.B) @ self.B.T @ P @ self.A

    def _solve_riccati(self, max_iter: int = 1000, tol: float = 1e-6) -> np.ndarray:
        P = self.Q.copy()
        for i in range(max_iter):
            P_new = self.Q + self.A.T @ P @ self.A - self.A.T @ P @ self.B @ \
                   np.linalg.inv(self.R + self.B.T @ P @ self.B) @ self.B.T @ P @ self.A
            if np.max(np.abs(P_new - P)) < tol:
                break
            P = P_new
        return P

    def compute(self, x: np.ndarray) -> np.ndarray:
        if self.K is None:
            self._compute_gain()
        return -self.K @ x

    def update_system(self, A: np.ndarray, B: np.ndarray):
        self.A = A
        self.B = B
        self._compute_gain()