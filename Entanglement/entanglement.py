import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
from qutip import basis, tensor, ket2dm, ptrace, entropy_vn

zero = basis(2, 0)
one = basis(2, 1)
np.set_printoptions(precision=4, suppress=True)


def zero_state(N):
    return tensor([zero] * N)


def ghz_state(N):
    state_0 = tensor([zero] * N)
    state_1 = tensor([one] * N)
    return (state_0 + state_1).unit()


def w_state(N):
    states = []
    for i in range(N):
        qubits = [zero] * N
        qubits[i] = one
        states.append(tensor(qubits))
    return sum(states).unit()


def vn_entropy_subset(rho, keep):
    return entropy_vn(ptrace(rho, keep), base=2)


def entropy_map_2body(rho, N):
    M = np.zeros((N, N))
    for i in range(N):
        M[i, i] = vn_entropy_subset(rho, [i])
    for i in range(N):
        for j in range(N):
            if i != j:
                M[i, j] = vn_entropy_subset(rho, [i, j])
    return M


def avg_entropy_for_k(rho, N, k):
    entropies = []
    for keep in combinations(range(N), k):
        entropies.append(vn_entropy_subset(rho, list(keep)))
    return np.mean(entropies)


def remove_one_qubit(rho, N):
    keep_indices = list(range(1, N))
    return ptrace(rho, keep_indices)


N_values = range(3, 9)
state_types = ["Product", "GHZ", "W"]
fig1, axs = plt.subplots(len(N_values), 3, figsize=(10, 12))
fig1.suptitle("Activity 5: Entanglement Heatmaps", fontsize=14)

for row_idx, N in enumerate(N_values):
    states = [
        zero_state(N),
        ghz_state(N),
        w_state(N)
    ]
    for col_idx, psi in enumerate(states):
        name = state_types[col_idx]
        rho = ket2dm(psi)
        M = entropy_map_2body(rho, N)
        ax = axs[row_idx, col_idx]
        im = ax.imshow(M, interpolation="nearest", vmin=0, vmax=1.2, cmap='viridis')
        ax.set_title(f"{name} (N={N})", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        if col_idx == 0:
            ax.set_ylabel(f"N={N}", fontsize=10, rotation=0, labelpad=15)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout(rect=[0, 0.03, 1, 0.97])

N_sys = 8
k_values = range(1, N_sys)

ghz_means = []
w_means = []

rho_ghz8 = ket2dm(ghz_state(N_sys))
rho_w8 = ket2dm(w_state(N_sys))

for k in k_values:
    ghz_means.append(avg_entropy_for_k(rho_ghz8, N_sys, k))
    w_means.append(avg_entropy_for_k(rho_w8, N_sys, k))

fig2 = plt.figure(figsize=(7, 5))
plt.plot(k_values, ghz_means, '-o', label='GHZ State', linewidth=2)
plt.plot(k_values, w_means, '-s', label='W State', linewidth=2)

plt.xlabel('Subsystem size (k)')
plt.ylabel('Average Entropy S(rho_k)')
plt.title(f'Activity 6: Entanglement Scaling (N={N_sys})')
plt.legend()
plt.grid(True)
plt.tight_layout()

N_robust = [5, 6, 7, 8]
fig3, axs3 = plt.subplots(len(N_robust), 2, figsize=(8, 10))
fig3.suptitle("Activity 7: Reduced Density Matrices", fontsize=14)

for row_idx, N in enumerate(N_robust):
    psi_ghz = ghz_state(N)
    rho_ghz_full = ket2dm(psi_ghz)
    rho_ghz_reduced = remove_one_qubit(rho_ghz_full, N)

    psi_w = w_state(N)
    rho_w_full = ket2dm(psi_w)
    rho_w_reduced = remove_one_qubit(rho_w_full, N)

    ax_g = axs3[row_idx, 0]
    im_g = ax_g.imshow(np.abs(rho_ghz_reduced.full()), cmap='magma', interpolation='nearest')
    ax_g.set_title(f"GHZ Reduced (N={N}->{N - 1})")
    ax_g.axis('off')

    ax_w = axs3[row_idx, 1]
    im_w = ax_w.imshow(np.abs(rho_w_reduced.full()), cmap='magma', interpolation='nearest')
    ax_w.set_title(f"W Reduced (N={N}->{N - 1})")
    ax_w.axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.97])

plt.show()