Python 3.13.1 (v3.13.1:06714517797, Dec  3 2024, 14:00:22) [Clang 15.0.0 (clang-1500.3.9.4)] on darwin
Type "help", "copyright", "credits" or "license()" for more information.
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter
import os # To handle directories and filenames

# Define the equations of motion for the double pendulum
def derivs(state, t, L1, L2, m1, m2, g):
    θ1, θ2, p1, p2 = state # Unpack the state vector
    delta = θ2 - θ1

    # Calculate the denominator for the accelerations
    den1 = (m1 + m2) * L1 - m2 * L1 * np.cos(delta) ** 2
    den2 = (L2 / L1) * den1

    # Angular accelerations
    θ1_ddot = (m2 * L2 * p2**2 * np.sin(delta) * np.cos(delta)
              + m2 * g * np.sin(θ2) * np.cos(delta)
              + m2 * L2 * p2**2 * np.sin(delta)
              - (m1 + m2) * g * np.sin(θ1)) / den1

    θ2_ddot = (-m2 * L1 * p1**2 * np.sin(delta) * np.cos(delta)
              + (m1 + m2) * g * np.sin(θ1) * np.cos(delta)
              - (m1 + m2) * L1 * p1**2 * np.sin(delta)
              - (m1 + m2) * g * np.sin(θ2)) / den2

    # Momentum equations (angular momenta)
    dp1_dt = -m1 * L1 * g * np.sin(θ1) - m2 * L1 * g * np.sin(θ1)
    dp2_dt = -m2 * L2 * g * np.sin(θ2)

    return [p1, p2, θ1_ddot, θ2_ddot]

# NEW FUNCTION: Calculate the total energy of the double pendulum system
def calculate_energy(state, L1, L2, m1, m2, g):
    """Calculate the total energy of the double pendulum system."""
    θ1, θ2, p1, p2 = state
    
    # Calculate potential energy (reference at highest point)
    V = -(m1+m2)*L1*g*np.cos(θ1) - m2*L2*g*np.cos(θ2)
    
    # Calculate kinetic energy
    T = 0.5*m1*(L1*p1)**2 + 0.5*m2*((L1*p1)**2 + (L2*p2)**2 +
        2*L1*L2*p1*p2*np.cos(θ1-θ2))
    
    return T + V

# NEW FUNCTION: Determine the energy regime
def determine_energy_regime(energy, m, g, L):
    """Determine the energy regime based on total energy."""
    threshold1 = 2 * m * g * L
    threshold2 = 5 * m * g * L
    
    if energy < threshold1:
        # At this energy level, it is energetically impossible for either pendulum to flip
        return "Regular oscillation (E < 2mgl)"
    elif energy < threshold2:
        # This range marks the transition from integrable to non-integrable dynamics
        return "Intermittent chaos (2mgl < E < 5mgl)"
    else:
        # Beyond this threshold, essentially every initial condition leads to chaos
        return "Full chaos (E > 5mgl)"

# Utility function to create a new filename with an incrementing number and input parameters
def get_next_filename(L1, L2, m1, m2, g, base_dir="output", base_name="double_pendulum", extension=".gif"):
    os.makedirs(base_dir, exist_ok=True)
    i = 1
    while True:
        # Format the filename to include the parameters L1, L2, m1, m2, and g
        filename = (f"{base_name}_L1_{L1:.2f}_L2_{L2:.2f}_m1_{m1:.2f}_m2_{m2:.2f}_g_{g:.2f}_{i:03d}{extension}")
        full_path = os.path.join(base_dir, filename)
        if not os.path.exists(full_path):
            return full_path
        i += 1

# Function to create the animation - MODIFIED to include energy analysis
def create_animation(L1, L2, m1, m2, g, t_max=10, dt=0.05):
    θ1_0 = np.pi / 2 # Initial angle of pendulum 1
    θ2_0 = np.pi / 2 # Initial angle of pendulum 2
    p1_0 = 0 # Initial angular momentum of pendulum 1
    p2_0 = 0 # Initial angular momentum of pendulum 2
    state0 = [θ1_0, θ2_0, p1_0, p2_0] # Initial state

    # Time vector for simulation
    t = np.arange(0, t_max, dt)

    # Solve the system of ODEs using odeint
    solution = odeint(derivs, state0, t, args=(L1, L2, m1, m2, g))
    
    # Calculate energy at each time step
    energy = np.zeros_like(t)
    for i in range(len(t)):
        energy[i] = calculate_energy(solution[i], L1, L2, m1, m2, g)
    
    # Calculate energy regime thresholds
    m_total = m1 + m2
    L_total = L1 + L2
    threshold1 = 2 * m_total * g * L_total
    threshold2 = 5 * m_total * g * L_total

    # Create a figure with subplots for pendulum animation and energy
    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 2)
    
    # Pendulum animation subplot
    ax1 = fig.add_subplot(gs[:, 0])
    ax1.set_xlim(-1.5 * (L1 + L2), 1.5 * (L1 + L2))
    ax1.set_ylim(-1.5 * (L1 + L2), 1.5 * (L1 + L2))
    ax1.set_aspect('equal') # Ensures that the axes are square
    
    # Initialize the lines for the pendulums and their paths
    line1, = ax1.plot([], [], 'o-', lw=2, markersize=10, label='Pendulum 1')
    line2, = ax1.plot([], [], 'o-', lw=2, markersize=10, label='Pendulum 2')
    path1, = ax1.plot([], [], 'r-', lw=1, label='Path of Pendulum 1')
    path2, = ax1.plot([], [], 'b-', lw=1, label='Path of Pendulum 2')
    ax1.legend()
    
    # Energy plot subplot
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_ylabel('Energy (J)')
    ax2.set_xlabel('Time (s)')
    ax2.set_xlim(0, t_max)
    ax2.set_ylim(min(energy)*0.9, max(energy)*1.1)
    ax2.axhline(y=threshold1, color='g', linestyle='--', label='2mgl')
    ax2.axhline(y=threshold2, color='r', linestyle='--', label='5mgl')
    
    # Add colored regions for energy regimes
    ax2.fill_between([0, t_max], 0, threshold1, color='green', alpha=0.2)
    ax2.fill_between([0, t_max], threshold1, threshold2, color='yellow', alpha=0.2)
    ax2.fill_between([0, t_max], threshold2, max(energy)*1.1, color='red', alpha=0.2)
    energy_line, = ax2.plot([], [], 'k-', lw=2)
    ax2.legend()
    
    # Information panel for energy regime
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis('off')
    
    # Add energy regime text display
    regime_text = ax3.text(0.1, 0.7, '', fontsize=12)
    energy_text = ax3.text(0.1, 0.5, '', fontsize=12)
    
    # Add regime explanations
    ax3.text(0.1, 0.3, "E < 2mgl: Energetically impossible for pendulum to flip", fontsize=10, color='green')
    ax3.text(0.1, 0.2, "2mgl < E < 5mgl: Transition to non-integrable dynamics", fontsize=10, color='orange')
    ax3.text(0.1, 0.1, "E > 5mgl: Essentially every initial condition leads to chaos", fontsize=10, color='red')

    # Function to update the animation
    def update(frame):
        θ1, θ2 = solution[frame, 0], solution[frame, 1]
        
        # Calculate the positions of the pendulums
        x1 = L1 * np.sin(θ1)
        y1 = -L1 * np.cos(θ1)
        x2 = x1 + L2 * np.sin(θ2)
        y2 = y1 - L2 * np.cos(θ2)

        # Update the lines for the pendulums
        line1.set_data([0, x1], [0, y1])
        line2.set_data([x1, x2], [y1, y2])

        # Update the paths of the pendulums
        path1.set_data(L1 * np.sin(solution[:frame, 0]), -L1 * np.cos(solution[:frame, 0]))
        path2.set_data(L2 * np.sin(solution[:frame, 1]) + L1 * np.sin(solution[:frame, 0]),
                      -L2 * np.cos(solution[:frame, 1]) - L1 * np.cos(solution[:frame, 0]))
        
        # Update energy plot
        energy_line.set_data(t[:frame], energy[:frame])
        
        # Update energy regime text
        current_energy = energy[frame]
        regime = determine_energy_regime(current_energy, m_total, g, L_total)
        regime_text.set_text(f'Energy Regime: {regime}')
        energy_text.set_text(f'Energy: {current_energy:.2f} J')
        
        return line1, line2, path1, path2, energy_line, regime_text, energy_text

    # Create the animation
    ani = animation.FuncAnimation(fig, update, frames=len(t), interval=dt*1000, blit=True)

    # Save with the parameters included in the filename
    gif_path = get_next_filename(L1, L2, m1, m2, g)
    writer = PillowWriter(fps=30)
    ani.save(gif_path, writer=writer)
    print(f"✅ Animation saved as '{gif_path}'")
    
    # Create separate energy analysis plot
    plt.figure(figsize=(10, 6))
    plt.plot(t, energy, 'k-', lw=2, label='Total Energy')
    plt.axhline(y=threshold1, color='g', linestyle='--', 
                label='2mgl: Regular oscillation boundary')
    plt.axhline(y=threshold2, color='r', linestyle='--', 
                label='5mgl: Full chaos threshold')
... 
...     # Add colored regions with explanations
...     plt.fill_between(t, 0, threshold1, color='green', alpha=0.2,
...                     label='Regular: It is energetically impossible for either pendulum to flip')
...     plt.fill_between(t, threshold1, threshold2, color='yellow', alpha=0.2,
...                     label='Intermittent: Transition to non-integrable dynamics, chaos emerges')
...     plt.fill_between(t, threshold2, max(energy)*1.1, color='red', alpha=0.2,
...                     label='Full chaos: Essentially every initial condition leads to chaos')
... 
...     plt.title('Energy Regimes of Double Pendulum System')
...     plt.xlabel('Time (s)')
...     plt.ylabel('Energy (J)')
...     plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2)
...     plt.tight_layout()
...     energy_plot_path = get_next_filename(L1, L2, m1, m2, g, extension=".png")
...     plt.savefig(energy_plot_path)
...     print(f"✅ Energy analysis saved as '{energy_plot_path}'")
... 
...     # Show the plot with the animation
...     plt.show()
... 
... # Input for pendulum parameters
... def get_user_input():
...     L1 = float(input("Enter the length of the first rod (L1) in meters: "))
...     L2 = float(input("Enter the length of the second rod (L2) in meters: "))
...     m1 = float(input("Enter the mass of the first pendulum (m1) in kg: "))
...     m2 = float(input("Enter the mass of the second pendulum (m2) in kg: "))
...     g = float(input("Enter the gravitational acceleration (g) in m/s^2: "))
...     return L1, L2, m1, m2, g
... 
... # Main function to start the animation
... if __name__ == "__main__":
...     # Get user input for pendulum parameters
...     L1, L2, m1, m2, g = get_user_input()
...     # Create and save the animation
...     create_animation(L1, L2, m1, m2, g)
