import matplotlib.pyplot as plt
import numpy as np

# A simple PID controller implementation
class PID:
    def __init__(self, Kp, Ki, Kd, setpoint=0):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self._prev_error = 0
        self._integral = 0

    def calculate(self, current_value, dt):
        # find sum of absolute values of current_value
        error = np.sum(np.abs(current_value))
        self._integral += error * dt
        derivative = (error - self._prev_error) / dt
        output = (self.Kp * error) + (self.Ki * self._integral) + (self.Kd * derivative)
        self._prev_error = error
        return output

# State-Space model of the plant
class StateSpacePlant:
    def __init__(self, A, B, initial_state=None):
        self.A = np.array(A)
        self.B = np.array(B)
        if initial_state is None:
            self.state = np.zeros(self.A.shape[0])
        else:
            self.state = np.array(initial_state)

    def update(self, control_signal):
        # control_signal should be [0, 0, pid_output]
        self.state = np.dot(self.A, self.state) + np.dot(self.B, control_signal)
        return self.state

def main():
    # Simulation settings
    steps = 100
    initial_state = np.array([1.0, -1.0, 0.0])
    
    # Transitions as specified
    A = [
        [0.7, 0.0, 0.0],
        [0.0, 0.9, 0.0],
        [0.5, 0.5, 0.0]
    ]
    B = [
        [0.0, 0.0, 0.2],
        [0.0, 0.0, 0.2],
        [0.0, 0.0, 0.2]
    ]
    
    # Initialize PID - control the system to reach the zero setpoint for x3
    # Note: setpoint is a scalar (target tracking x3)
    pid = PID(Kp=0.0001, Ki=0.000005, Kd=0.0)
    sys = StateSpacePlant(A, B, initial_state=initial_state)
    
    # History data
    history = []
    times = list(range(steps))
    
    # Run simulation
    for _ in range(steps):
        current_state = sys.state
        # We use x3 (index 2) as the feedback for the PID
        pid_output = pid.calculate(current_state, dt=1.0) # dt=1.0 for discrete step
        
        control_vector = np.array([0.0, 0.0, pid_output])
        sys.update(control_vector)
        
        history.append(current_state.copy())
        
    history = np.array(history)
    
    # Plotting
    plt.style.use('bmh')
    plt.figure(figsize=(12, 8))
    
    colors = ['#3498DB', '#9B59B6', '#2ECC71']
    labels = ['State $x_1$ (Decay 0.7)', 'State $x_2$ (Decay 0.9)', 'State $x_3$ (Output)']
    
    for i in range(3):
        plt.plot(times, history[:, i], label=labels[i], color=colors[i], linewidth=2)
    
    plt.axhline(y=0, color='#E74C3C', linestyle='--', label='Target Setpoint', alpha=0.7)
    
    plt.title('Multi-State Discrete Control Simulation (PID on $x_3$)', fontsize=15, fontweight='bold')
    plt.xlabel('Simulation Steps', fontsize=12)
    plt.ylabel('State Value', fontsize=12)
    plt.legend(frameon=True, shadow=True)
    plt.grid(True, alpha=0.3)
    
    print(f"Simulation completed for {steps} steps.")
    print(f"Final States - x1: {history[-1,0]:.3f}, x2: {history[-1,1]:.3f}, x3: {history[-1,2]:.3f}")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    try:
        main()
    except ImportError:
        print("Dependencies missing. Please run: pip install matplotlib numpy")
