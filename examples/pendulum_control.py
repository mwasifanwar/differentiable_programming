# examples/pendulum_control.py
import numpy as np
import matplotlib.pyplot as plt
from ..core.tensor import Tensor
from ..models.dynamics import Pendulum, CartPole
from ..algorithms.controls import PIDController, LQRController

def pendulum_swingup():
    print("Pendulum Swing-up Control")
    
    pendulum = Pendulum()
    controller = PIDController(kp=10.0, ki=0.1, kd=1.0)
    
    state = Tensor([0.1, 0.0])
    target_angle = np.pi
    
    states = [state.data.copy()]
    controls = []
    time = [0.0]
    
    dt = 0.01
    total_time = 10.0
    
    for t in np.arange(0, total_time, dt):
        error = target_angle - state.data[0]
        control = controller.compute(0, error)
        control = np.clip(control, -5, 5)
        
        control_tensor = Tensor([control])
        state = pendulum.step(state, control_tensor, dt)
        
        states.append(state.data.copy())
        controls.append(control)
        time.append(t + dt)
    
    states = np.array(states)
    controls = np.array(controls)
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(time, states[:, 0])
    plt.axhline(y=target_angle, color='r', linestyle='--', label='Target')
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (rad)')
    plt.title('Pendulum Angle')
    plt.legend()
    
    plt.subplot(2, 2, 2)
    plt.plot(time, states[:, 1])
    plt.xlabel('Time (s)')
    plt.ylabel('Angular Velocity (rad/s)')
    plt.title('Pendulum Angular Velocity')
    
    plt.subplot(2, 2, 3)
    plt.plot(time[:-1], controls)
    plt.xlabel('Time (s)')
    plt.ylabel('Control Torque')
    plt.title('Control Input')
    
    plt.subplot(2, 2, 4)
    plt.plot(states[:, 0], states[:, 1])
    plt.xlabel('Angle (rad)')
    plt.ylabel('Angular Velocity (rad/s)')
    plt.title('Phase Portrait')
    
    plt.tight_layout()
    plt.show()

def cartpole_balance():
    print("\nCartPole Balancing Control")
    
    cartpole = CartPole()
    
    A = np.array([
        [0, 1, 0, 0],
        [0, 0, -1.5, 0],
        [0, 0, 0, 1],
        [0, 0, 15, 0]
    ])
    
    B = np.array([[0], [1], [0], [-1]])
    Q = np.diag([1, 1, 10, 1])
    R = np.array([[1]])
    
    controller = LQRController(A, B, Q, R)
    
    state = Tensor([0.0, 0.0, 0.1, 0.0])
    target_state = np.array([0.0, 0.0, 0.0, 0.0])
    
    states = [state.data.copy()]
    controls = []
    time = [0.0]
    
    dt = 0.02
    total_time = 5.0
    
    for t in np.arange(0, total_time, dt):
        state_error = state.data - target_state
        control = controller.compute(state_error)
        control = np.clip(control, -20, 20)
        
        control_tensor = Tensor([control[0]])
        state = cartpole.step(state, control_tensor, dt)
        
        states.append(state.data.copy())
        controls.append(control[0])
        time.append(t + dt)
    
    states = np.array(states)
    controls = np.array(controls)
    
    plt.figure(figsize=(12, 10))
    
    plt.subplot(3, 2, 1)
    plt.plot(time, states[:, 0])
    plt.xlabel('Time (s)')
    plt.ylabel('Position (m)')
    plt.title('Cart Position')
    
    plt.subplot(3, 2, 2)
    plt.plot(time, states[:, 1])
    plt.xlabel('Time (s)')
    plt.ylabel('Velocity (m/s)')
    plt.title('Cart Velocity')
    
    plt.subplot(3, 2, 3)
    plt.plot(time, states[:, 2])
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (rad)')
    plt.title('Pole Angle')
    
    plt.subplot(3, 2, 4)
    plt.plot(time, states[:, 3])
    plt.xlabel('Time (s)')
    plt.ylabel('Angular Velocity (rad/s)')
    plt.title('Pole Angular Velocity')
    
    plt.subplot(3, 2, 5)
    plt.plot(time[:-1], controls)
    plt.xlabel('Time (s)')
    plt.ylabel('Control Force')
    plt.title('Control Input')
    
    plt.subplot(3, 2, 6)
    plt.plot(states[:, 2], states[:, 3])
    plt.xlabel('Angle (rad)')
    plt.ylabel('Angular Velocity (rad/s)')
    plt.title('Pole Phase Portrait')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    pendulum_swingup()
    cartpole_balance()