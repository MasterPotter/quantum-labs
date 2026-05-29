import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import simpson
from scipy.optimize import curve_fit
from matplotlib.animation import FuncAnimation, PillowWriter

print("--- PART 1: Finding the Eigenspectrum of QHO ---")

# ---------------------------------------------------------
# Constants given in prompt
# ---------------------------------------------------------
hbar = 0.6582  # eV*fs
hbar2_2m = 0.0381  # eV*nm^2
hbar_omega = 0.050  # eV
m_omega2 = 0.0328  # eV/nm^2
k_spring = m_omega2  # k = m*omega^2
omega = hbar_omega / hbar  # fs^-1
N = 1500  # Grid Points
x, dx = np.linspace(-10, 10, N, retstep=True)

# ---------------------------------------------------------
# Build and Solve the Hamiltonian
# ---------------------------------------------------------
V = 0.5 * m_omega2 * x ** 2
t_factor = hbar2_2m / (dx ** 2)

d = 2 * t_factor + V
e = -t_factor * np.ones(N - 1)

# Find eigenvalues (w) and eigenvectors (v)
w, v = eigh_tridiagonal(d, e)

# Normalize eigenvectors
wavefunctions = np.zeros_like(v)
for i in range(v.shape[1]):
    norm = np.sqrt(simpson(v[:, i] ** 2, x=x))
    wavefunctions[:, i] = v[:, i] / norm
    # Force phase consistency (positive max peak)
    if wavefunctions[np.argmax(np.abs(wavefunctions[:, i])), i] < 0:
        wavefunctions[:, i] *= -1

energies = w

# ---------------------------------------------------------
# Activity 1 Deliverables
# ---------------------------------------------------------

# 1. Plot the first 5 probability distributions
fig, axes = plt.subplots(5, 1, figsize=(8, 10), sharex=True)
for n in range(5):
    axes[n].plot(x, wavefunctions[:, n] ** 2, color=f'C{n}')
    axes[n].set_ylabel(f"$|\phi_{n}|^2$")
    axes[n].grid(alpha=0.3)
axes[0].set_title("First 5 QHO Probability Distributions")
axes[-1].set_xlabel("Position x (nm)")
plt.tight_layout()
plt.show()

# 2. Plot the 60th eigenfunction probability vs Classical
n_target = 60
E_60 = energies[n_target]
A_class = np.sqrt(2 * E_60 / k_spring)

# Calculate classical probability, avoiding division by zero at turning points
valid_x = (x > -A_class + 0.01) & (x < A_class - 0.01)
P_class = np.zeros_like(x)
P_class[valid_x] = 1.0 / (np.pi * np.sqrt(A_class ** 2 - x[valid_x] ** 2))

plt.figure(figsize=(10, 5))
plt.plot(x, wavefunctions[:, n_target] ** 2, label=f"Quantum n={n_target}", alpha=0.8)
plt.plot(x[valid_x], P_class[valid_x], 'r--', label="Classical Probability", lw=2)
plt.title(f"60th Eigenstate Probability vs Classical Distribution")
plt.xlabel("Position x (nm)")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# 3. Table of the first 15 quantum states
print(f"{'n':^5} | {'Calc Energy (eV)':^18} | {'Exact Energy (eV)':^18} | {'% Error':^10}")
print("-" * 60)
for n in range(15):
    E_exact = (n + 0.5) * hbar_omega
    E_calc = energies[n]
    err = abs((E_calc - E_exact) / E_exact) * 100
    print(f"{n:^5} | {E_calc:^18.5f} | {E_exact:^18.5f} | {err:^10.5f}%")

print("\n--- PART 2 & 3: Time Evolution of QHO ---")

# ---------------------------------------------------------
# Define the Initial Wavefunction
# ---------------------------------------------------------
x0, sigma, k0 = 2.0, 0.45, 1.8
norm_factor = 1.0 / (2 * np.pi * sigma ** 2) ** 0.25
psi_0 = norm_factor * np.exp(-(x - x0) ** 2 / (4 * sigma ** 2)) * np.exp(1j * k0 * x)

# ---------------------------------------------------------
# Decompose into Eigenbasis (Calculate c_n)
# ---------------------------------------------------------
# 80 states is more than enough to achieve ~1.0 probability sum
num_states_used = 80
c_vals = np.zeros(num_states_used, dtype=complex)

for n in range(num_states_used):
    # Simpson's rule for complex overlap integral
    integrand = np.conjugate(wavefunctions[:, n]) * psi_0
    c_vals[n] = simpson(integrand, x=x)

# Check sum of probabilities
prob_sum = np.sum(np.abs(c_vals) ** 2)
print(f"Sum of |c_n|^2 using {num_states_used} states: {prob_sum:.6f}")

# Reconstruct wavefunction
psi_reconstructed = np.zeros_like(x, dtype=complex)
for n in range(num_states_used):
    psi_reconstructed += c_vals[n] * wavefunctions[:, n]

# Plot original vs reconstructed
plt.figure(figsize=(8, 5))
plt.plot(x, np.abs(psi_0) ** 2, 'k-', lw=3, label="Original $|\psi(x,0)|^2$")
plt.plot(x, np.abs(psi_reconstructed) ** 2, 'r--', lw=2, label="Reconstructed")
plt.title(f"Wavepacket Reconstruction (Using {num_states_used} Eigenfunctions)")
plt.xlabel("Position x (nm)")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ---------------------------------------------------------
# Time Evolution Animation & Expectation Values
# ---------------------------------------------------------
print("Generating Animation... (This may take a minute)")

T_osc = 2 * np.pi / omega
t_max = 4 * T_osc
num_frames = 300
t_vals = np.linspace(0, t_max, num_frames)

psi_frames = []
probability_frames = []
x_expectation_vals = []

for t in t_vals:
    psi_t = np.zeros_like(x, dtype=complex)

    # Calculate psi(x,t)
    for n in range(num_states_used):
        phase_factor = np.exp(-1j * energies[n] * t / hbar)
        psi_t += c_vals[n] * wavefunctions[:, n] * phase_factor

    psi_frames.append(psi_t)

    # Probability density
    prob_density = np.abs(psi_t) ** 2
    probability_frames.append(prob_density)

    # Calculate Expectation value <x>
    x_exp = simpson(x * prob_density, x=x)
    x_expectation_vals.append(x_exp)

psi_frames = np.array(psi_frames)
probability_frames = np.array(probability_frames)
x_expectation_vals = np.array(x_expectation_vals)

# Animation Setup
fig, ax = plt.subplots(figsize=(8, 5))
line, = ax.plot(x, probability_frames[0], lw=2, color='blue')
ax.set_xlabel("x (nm)")
ax.set_ylabel(r"$|\psi(x,t)|^2$")
ax.set_title("Time Evolution of Probability Density")
ax.set_xlim(-5, 5)  # Narrowed view for better visibility
ax.set_ylim(0, 1.1 * np.max(probability_frames))

time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, verticalalignment="top")


def update(frame):
    line.set_ydata(probability_frames[frame])
    time_text.set_text(f"t = {t_vals[frame]:.2f} fs")
    return line, time_text


anim = FuncAnimation(fig, update, frames=num_frames, interval=40, blit=True)

# Save as GIF using PillowWriter (Guaranteed to work without FFMpeg)
anim.save("sho_time_evolution.gif", writer=PillowWriter(fps=20))
plt.show()
print("Animation saved as 'sho_time_evolution.gif'")

print("\n--- PART 4: Expectation Value Fit ---")


# ---------------------------------------------------------
# Fitting Expectation Value
# ---------------------------------------------------------
def sinusoid(t, A, w_fit, phi, C):
    return A * np.cos(w_fit * t + phi) + C


A_guess = (np.max(x_expectation_vals) - np.min(x_expectation_vals)) / 2
C_guess = np.mean(x_expectation_vals)
omega_guess = omega
phi_guess = 0

initial_guess = [A_guess, omega_guess, phi_guess, C_guess]

params, covariance = curve_fit(
    sinusoid,
    t_vals,
    x_expectation_vals,
    p0=initial_guess
)

A_fit, omega_fit, phi_fit, C_fit = params

print(f"Fitted amplitude A = {A_fit:.4f} nm")
print(f"Fitted angular frequency omega = {omega_fit:.4f} fs^-1")
print(f"Fitted phase phi = {phi_fit:.4f} rad")
print(f"Fitted offset C = {C_fit:.4f} nm")
print("\nExpected omega =", omega)
print("Percent error =", abs((omega_fit - omega) / omega) * 100, "%")
t_fine = np.linspace(t_vals.min(), t_vals.max(), 1000)
fit_curve = sinusoid(t_fine, A_fit, omega_fit, phi_fit, C_fit)
plt.figure(figsize=(8, 5))
plt.plot(t_vals, x_expectation_vals, 'o', label="Data (Simulation)")
plt.plot(t_fine, fit_curve, 'r-', label="Fit")
plt.xlabel("time (fs)")
plt.ylabel(r"$\langle x \rangle (t)$ (nm)")
plt.title("Sinusoidal Fit to Expectation Value $\langle x \\rangle (t)$")
plt.legend()
plt.grid(True)
plt.show()