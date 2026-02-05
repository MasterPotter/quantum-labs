import numpy as np
import matplotlib.pyplot as plt
import random

from qutip import (
    expect, basis, sigmax, sigmay, sigmaz,
    sesolve, Options)

# ============================================================
# 1. Parameters & Setup
# ============================================================

seed = 31
random.seed(seed)
np.random.seed(seed)

Omega0 = 2 * np.pi * 10e3  # 2π × 10 kHz
sigma_us = 10  # 10 microseconds
sigma = sigma_us * 1e-6  # seconds

sigma_jitter_us = sigma_us * 0.005
sigma_jitter = sigma_jitter_us * 1e-6
Omega0_jitter = Omega0 * 0.001

t0 = 5 * sigma  # center of pulse
t_start = 0.0
t_end = 10 * sigma  # window length
steps = 50  # steps per pulse
tlist_single = np.linspace(t_start, t_end, steps)

args_nominal = {"Omega0": Omega0, "sigma": sigma, "t0": t0}

Sx = 0.5 * sigmax()
Sy = 0.5 * sigmay()
Sz = 0.5 * sigmaz()

e_ops = [2 * Sx, 2 * Sy, 2 * Sz]
# ============================================================
# 2. Helper Functions
# ============================================================

def Omega(t, args):
    Omega0 = args["Omega0"]
    sigma = args["sigma"]
    t0 = args["t0"]
    return Omega0 * np.exp(-(t - t0) ** 2 / (2 * sigma ** 2))


def draw_jittered_args(args_nom, sig_jit, omg_jit):
    new_sigma = np.random.normal(args_nom["sigma"], sig_jit)
    new_omega = np.random.normal(args_nom["Omega0"], omg_jit)

    args_new = args_nom.copy()
    args_new["sigma"] = new_sigma
    args_new["Omega0"] = new_omega
    return args_new


def getBlochVector(state):
    bx = expect(sigmax(), state)
    by = expect(sigmay(), state)
    bz = expect(sigmaz(), state)
    return np.array([bx, by, bz])


def trace_distance(vec1, vec2):
    diff = vec1 - vec2
    dist = np.linalg.norm(diff)
    return 0.5 * dist


def concat_data(result, times_all, states_all, expect_all):
    times_k = np.array(result.times)

    if times_all is None:
        times_all = times_k
        states_all = list(result.states)
        expect_all = [np.array(e) for e in result.expect]
    else:
        t_offset = times_all[-1]
        new_times = times_k[1:] + t_offset
        times_all = np.concatenate([times_all, new_times])
        states_all.extend(result.states[1:])
        for j in range(len(expect_all)):
            expect_all[j] = np.concatenate(
                [expect_all[j], np.array(result.expect[j][1:])]
            )
    return times_all, states_all, expect_all


# ============================================================
# 3. Main Loop (Activity 6 & 7)
# ============================================================

psi0 = (basis(2, 0) + basis(2, 1)).unit()
psi_ideal = psi0
psi_noisy = psi0

NumPulse = 50  # 50 Pulses
basislist = ["x", "y", "z"]

pulseNum = []
trace_dist_history = []

times_all_ideal, times_all_noisy = None, None
states_all_ideal, states_all_noisy = [], []
expect_all_ideal, expect_all_noisy = None, None

opts = Options(store_states=True)

for k in range(NumPulse):
    pulseNum.append(k + 1)
    axis = random.choice(basislist)
    if axis == "x":
        H_axis = Sx
    elif axis == "y":
        H_axis = Sy
    else:
        H_axis = Sz

    H = [[H_axis, Omega]]
    res_ideal = sesolve(H, psi_ideal, tlist_single, e_ops=e_ops, args=args_nominal, options=opts)
    args_jitter = draw_jittered_args(args_nominal, sigma_jitter, Omega0_jitter)
    res_noisy = sesolve(H, psi_noisy, tlist_single, e_ops=e_ops, args=args_jitter, options=opts)

    times_all_ideal, states_all_ideal, expect_all_ideal = concat_data(res_ideal, times_all_ideal, states_all_ideal,
                                                                      expect_all_ideal)
    times_all_noisy, states_all_noisy, expect_all_noisy = concat_data(res_noisy, times_all_noisy, states_all_noisy,
                                                                      expect_all_noisy)
    psi_ideal = res_ideal.states[-1]
    psi_noisy = res_noisy.states[-1]

    vec_ideal = getBlochVector(psi_ideal)
    vec_noisy = getBlochVector(psi_noisy)

    d = trace_distance(vec_ideal, vec_noisy)
    trace_dist_history.append(d)

# ============================================================
# 4. Plotting
# ============================================================

times_us = times_all_ideal * 1e6

sz_ideal = expect_all_ideal[2]
sz_noisy = expect_all_noisy[2]
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(times_us, sz_ideal, 'b-', linewidth=1.5, alpha=0.8, label='Ideal')
plt.plot(times_us, sz_noisy, 'r--', linewidth=1.5, alpha=0.8, label='Noisy')
plt.xlabel('Time (µs)')
plt.ylabel(r'$\langle \sigma_z \rangle$')
plt.title(f'Expectation Value Evolution\n({NumPulse} Pulses, Seed {seed})')
plt.legend()
plt.grid(True)
plt.subplot(1, 2, 2)
plt.plot(pulseNum, trace_dist_history, 'ko-', markersize=4)
plt.xlabel('Pulse Number')
plt.ylabel('Trace Distance (Max Error)')
plt.title('Accumulation of Error')
plt.grid(True)

plt.tight_layout()
plt.show()