import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import simpson
from scipy.optimize import curve_fit
def solve_finite_well(m, hbar, a, V0, x_max, N):
    x, dx = np.linspace(-x_max, x_max, N, retstep=True)
    V = np.where(np.abs(x) <= a, 0.0, V0)
    t = hbar ** 2 / (2 * m * dx ** 2)
    d = 2 * t + V
    e = -t * np.ones(N - 1)
    w, v = eigh_tridiagonal(d, e)
    bound_mask = w < V0
    energies = w[bound_mask]
    wavefunctions = v[:, bound_mask]
    for i in range(wavefunctions.shape[1]):
        norm = np.sqrt(simpson(wavefunctions[:, i] ** 2, x=x))
        wavefunctions[:, i] /= norm
        if wavefunctions[np.argmax(np.abs(wavefunctions[:, i])), i] < 0:
            wavefunctions[:, i] *= -1
    return x, energies, wavefunctions

print("part 1")

m_e = 511000.0
hbar = 1240 / (2 * np.pi)
V0 = 5.0
a = 1.5 / 2.0
x_max = 5.0
N = 100
prev_E = np.zeros(3)
while True:
    x, E, psi = solve_finite_well(m_e, hbar, a, V0, x_max, N)
    if len(E) >= 3 and np.all(prev_E > 0):
        diff = np.max(np.abs(E[:3] - prev_E[:3]))
        if diff < 0.001:
            print(f"converged at {N} grid points. (max energy shift for n=1,2,3 is {diff:.5f} eV)")
            break
    prev_E = np.pad(E, (0, max(0, 3 - len(E))))[:3]
    N *= 2

print(f"{'n':^5} | {'energy (eV)':^15} | {'probability':^25}")
for n in range(len(E)):
    inside_mask = np.abs(x) <= a
    prob_inside = simpson(psi[inside_mask, n] ** 2, x=x[inside_mask])
    print(f"{n + 1:^5} | {E[n]:^15.4f} | {prob_inside:^25.4%}")
plt.figure(figsize=(10, 6))
for n in range(len(E)):
    plt.plot(x, psi[:, n] ** 2, label=f"n={n + 1} (E={E[n]:.2f} eV)")
plt.axvline(-a, color='k', linestyle='--', alpha=0.5, label='Well Boundaries')
plt.axvline(a, color='k', linestyle='--', alpha=0.5)
plt.title(r"Part 1: Probability Densities $|\phi_n(x)|^2$ of Bound States")
plt.xlabel("Position x (nm)")
plt.ylabel("Probability Density (1/nm)")
plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1))
plt.tight_layout()
plt.show()

def power_law(x_data, A, B):
    return A * x_data ** B
print("part 2")
plt.figure(figsize=(10, 6))
multipliers = [1, 2, 3]
for mult in multipliers:
    _, E_var, _ = solve_finite_well(m_e, hbar, a, V0 * mult, x_max, N)
    n_vals = np.arange(1, len(E_var) + 1)
    popt, _ = curve_fit(power_law, n_vals, E_var, p0=(0.1, 2.0))
    A_fit, B_fit = popt
    print(f"Fit E=A*n^B for {mult}*V0: B = {B_fit:.3f}")
    plt.plot(n_vals, E_var, 'o', label=f'Data ({mult}$V_0$)')
    n_smooth = np.linspace(1, max(n_vals), 50)
    plt.plot(n_smooth, power_law(n_smooth, *popt), '--',
             label=f'fit $B={B_fit:.2f}$')
plt.title("Part 2: Eigenenergy vs Quantum Number (E vs n)")
plt.xlabel("Quantum Number (n)")
plt.ylabel("Energy (eV)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
width_range = np.linspace(1.0, 10.0, 20)
E_ground = []
E_excited = []
for w in width_range:
    _, E_w, _ = solve_finite_well(m_e, hbar, w / 2.0, V0, x_max + 5.0, N)
    E_ground.append(E_w[0])
    E_excited.append(E_w[1] if len(E_w) > 1 else np.nan)
popt_g, _ = curve_fit(power_law, width_range, E_ground, p0=(1.0, -2.0))
valid_mask = ~np.isnan(E_excited)
popt_e, _ = curve_fit(power_law, width_range[valid_mask], np.array(E_excited)[valid_mask], p0=(5.0, -2.0))

print(f"fit E=A*(2a)^B for ground state: B = {popt_g[1]:.3f}")
print(f"fit E=A*(2a)^B for 1st excited state: B = {popt_e[1]:.3f}")

plt.figure(figsize=(10, 6))
plt.plot(width_range, E_ground, 'o', label='Ground State (n=1)')
plt.plot(width_range, power_law(width_range, *popt_g), '--', label=f'Fit $B={popt_g[1]:.2f}$')
plt.plot(width_range, E_excited, 's', label='1st Excited State (n=2)')
plt.plot(width_range, power_law(width_range, *popt_e), '--', label=f'Fit $B={popt_e[1]:.2f}$')
plt.title("Part 2: Energy vs Well Width (E vs 2a)")
plt.xlabel("Well Width 2a (nm)")
plt.ylabel("Energy (eV)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
Eg = 1.74
m_e_bare = 511000.0
m_e_eff = 0.13 * m_e_bare
m_h_eff = 0.45 * m_e_bare
V0_e = 4.0
V0_h = 4.0
hbar_3 = 197.326
hc = 1239.84
L_range = np.arange(1.0, 10.5, 0.5)
wavelengths = []
for L in L_range:
    a_dot = L / 2.0
    _, E_e_arr, _ = solve_finite_well(m_e_eff, hbar_3, a_dot, V0_e, x_max=L + 5, N=N)
    E_e1 = E_e_arr[0]
    _, E_h_arr, _ = solve_finite_well(m_h_eff, hbar_3, a_dot, V0_h, x_max=L + 5, N=N)
    E_h1 = E_h_arr[0]
    E_photon = Eg + E_e1 + E_h1
    wl = hc / E_photon
    wavelengths.append(wl)
wavelengths = np.array(wavelengths)
L_550 = np.interp(550.0, wavelengths, L_range)
print(f"quantum dot width for 550 nm (Green) emission: {L_550:.2f} nm")
plt.figure(figsize=(10, 6))
plt.scatter(L_range, wavelengths, c=wavelengths, cmap='jet', s=100, edgecolor='k', zorder=3)
plt.plot(L_range, wavelengths, 'k--', alpha=0.5, zorder=2)
plt.axhspan(400, 700, color='gray', alpha=0.1, label='Visible Spectrum (400-700nm)', zorder=1)
plt.axhline(550, color='green', linestyle=':', label=f'550 nm (Green) at L={L_550:.2f} nm')
plt.axvline(L_550, color='green', linestyle=':')
plt.title("Part 3: Emitted Photon Wavelength vs Quantum Dot Size")
plt.xlabel("Quantum Dot Width L (nm)")
plt.ylabel(r"Emitted Wavelength $\lambda$ (nm)")
plt.ylim(350, 750)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()