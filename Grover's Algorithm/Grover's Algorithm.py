# ================================================================
# Grover 3-SAT Experiment with Multi-Processing
# ================================================================

import os
import time
import random
import itertools
from pathlib import Path
from functools import partial
from multiprocessing import Pool, cpu_count

import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------
# USER PARAMETERS
# ------------------------------------------------
NUM_VARS = 9  # <-- for testing lower this number - NEVER go above 9
TRIALS_PER_M = 20  # <-- change this to speed code up, but lower statistical relevance
MAX_RETRIES = 10  # <-- change this to speed code up, but increase change of false negatives

M_MIN = 1
M_MAX = 80  # clauses swept (inclusive)
# For testing lower this number to speed code up

WORKERS = None  # None => cpu_count() - 1;  always leave one core to run your OS

# ------------------------------------------------
# Thread-capping (helps across Mac/Windows/Linux laptops)
# Prevents oversubscription when using multiprocessing.
# ------------------------------------------------
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# ------------------------------------------------
# Qiskit imports
# ------------------------------------------------
from qiskit_algorithms import AmplificationProblem, Grover
from qiskit.primitives import StatevectorSampler
from qiskit.circuit.library.phase_oracle import PhaseOracleGate

# BooleanExpression import path can vary across qiskit versions
from qiskit.synthesis.boolean.boolean_expression import BooleanExpression
# ------------------------------------------------
# Paths (robust to VS Code working directory)
# ------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CNF_DIR = BASE_DIR / "cnf"
CNF_DIR.mkdir(exist_ok=True)
PLOTS_DIR = BASE_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)
OUTPUT_PATH = BASE_DIR / "grovers_output.txt"


# ================================================================
#     Drop in your PreCalc () code here 
# ================================================================
def PreCalc(k: int, num_vars: int):
    literals = list(range(-num_vars, 0)) + list(range(1, num_vars + 1))
    clauses = []

    for combo in itertools.combinations(literals, k):
        # Exclude repeated variables (same absolute index)
        if len({abs(x) for x in combo}) == k:
            clauses.append(combo)

    return clauses


# ================================================================
#    Drop in your generate_dimacs_cnf () code here
# ================================================================
def generate_dimacs_cnf(m: int, all_possible, num_vars: int, file_path: Path):
    chosen = random.sample(all_possible, m)

    with open(file_path, "w") as f:
        f.write(f"p cnf {num_vars} {m}\n")
        for clause in chosen:
            line = " ".join(str(lit) for lit in clause)
            f.write(line + " 0\n")


# ================================================================
#    Drop in your find_sat () code here
# ================================================================
def find_sat(cnf_path: Path, numSols: int, num_vars: int):
    bexpr = BooleanExpression.from_dimacs_file(str(cnf_path))
    oracle_gate = PhaseOracleGate(bexpr.expression)

    try:
        depth = oracle_gate.definition.depth()
    except Exception:
        depth = oracle_gate.decompose().depth()

    problem = AmplificationProblem(oracle_gate)
    sampler = StatevectorSampler()

    iterations = Grover.optimal_num_iterations(
        num_solutions=numSols,
        num_qubits=num_vars,
    )
    grover = Grover(iterations=iterations, sampler=sampler)

    t0 = time.time()
    result = grover.amplify(problem)
    t1 = time.time()

    return result.oracle_evaluation, (t1 - t0) * 1e3, depth


# ================================================================
#    Drop in your find_success_prob () code here
# ================================================================
def find_success_prob(m: int, full_set, num_vars: int, trials: int, max_retries: int):
    successful = 0
    time_data = []
    oracle_depth = []

    pid = os.getpid()

    for trial in range(trials):
        cnf_path = CNF_DIR / f"tempCNF_m{m}_pid{pid}_t{trial}.cnf"

        generate_dimacs_cnf(m, full_set, num_vars, cnf_path)

        state = False
        retries = 1

        while (state is False) and (retries <= max_retries):
            state, t_ms, depth = find_sat(cnf_path, retries, num_vars=num_vars)
            retries += 1

        if state:
            successful += 1

        time_data.append(t_ms)
        oracle_depth.append(depth)

        try:
            cnf_path.unlink(missing_ok=True)
        except Exception:
            pass

    prob = successful / trials

    print(f"m = {m}  |  SAT fraction = {prob:.3f}", flush=True)
    return prob, m, successful, trials, time_data, oracle_depth


# ================================================================
# ================================================================
#    DON'T CHANGE ANYTHING ELSE PAST HERE
# ================================================================
# ================================================================

def choose_worker_count(requested=None) -> int:
    total = cpu_count()
    if requested is None:
        return max(1, total - 1)
    return max(1, min(int(requested), total))


# ================================================================
# Run experiment (parallel)
# ================================================================
def run_experiment_parallel(m_values, num_vars: int, trials: int, max_retries: int, processes=None):
    prob = []
    m_list = []
    success_counts = []
    trial_counts = []
    run_times = []
    oracle_depth = []

    clauses = PreCalc(3, num_vars=num_vars)

    worker_fn = partial(
        find_success_prob,
        full_set=clauses,
        num_vars=num_vars,
        trials=trials,
        max_retries=max_retries,
    )

    workers = choose_worker_count(processes)
    print(f"{cpu_count()} cores detected; using {workers} worker processes")

    with Pool(processes=workers) as p:
        outs = p.imap(worker_fn, m_values)
        for _p, _m, _k, _T, _times, _depths in outs:
            prob.append(_p)
            m_list.append(_m)
            success_counts.append(_k)
            trial_counts.append(_T)
            run_times.append(_times)
            oracle_depth.append(_depths)

    return m_list, prob, success_counts, trial_counts, run_times, oracle_depth


# ================================================================
# Plot helpers 
# ================================================================
def _stderr(xs):
    xs = np.array(xs, dtype=float)
    if len(xs) <= 1:
        return 0.0
    return xs.std(ddof=1) / np.sqrt(len(xs))


def make_prob_plot(m_vals, prob, trials: int, save_path: Path | None = None):
    errs = np.sqrt(np.array(prob) * (1 - np.array(prob)) / trials)

    plt.figure()
    plt.errorbar(
        m_vals, prob, yerr=errs,
        fmt="o", capsize=2, elinewidth=1, markersize=5
    )
    plt.title("Clauses vs. Probability of Finding a Solution")
    plt.xlabel("Number of Clauses (m)")
    plt.ylabel("P(success)")
    plt.ylim(-0.05, 1.05)
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


def make_time_plot(m_vals, run_times, save_path: Path | None = None):
    avgs = [float(np.mean(times)) for times in run_times]
    errs = [_stderr(times) for times in run_times]

    plt.figure()
    plt.errorbar(
        m_vals, avgs, yerr=errs,
        fmt="o", capsize=2, elinewidth=1, markersize=5
    )
    plt.title("Clauses vs. Oracle Run Time")
    plt.xlabel("Number of Clauses (m)")
    plt.ylabel("Run Time (ms)")
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


def make_gate_depth_plot(m_vals, oracle_depth, save_path: Path | None = None):
    avgs = [float(np.mean(depths)) for depths in oracle_depth]
    errs = [_stderr(depths) for depths in oracle_depth]

    plt.figure()
    plt.errorbar(
        m_vals, avgs, yerr=errs,
        fmt="o", capsize=2, elinewidth=1, markersize=5
    )
    plt.title("Clauses vs. Oracle Gate Depth")
    plt.xlabel("Number of Clauses (m)")
    plt.ylabel("Oracle Depth")
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


# ================================================================
# Logistic overlay helper 
# ================================================================
def overlay_logistic_sigmoid_on_prob_plot(
        m_vals,
        prob,
        success_counts,
        trials: int,
        save_path: Path | None = None,
        show: bool = True,
):
    from sklearn.linear_model import LogisticRegression

    m_vals = np.asarray(list(m_vals), dtype=float)
    prob = np.asarray(list(prob), dtype=float)
    k = np.asarray(list(success_counts), dtype=int)

    k = np.clip(k, 0, trials)

    X = np.repeat(m_vals, 2).reshape(-1, 1)
    y = np.tile(np.array([1, 0], dtype=int), len(m_vals))
    w = np.ravel(np.column_stack([k, trials - k])).astype(float)

    keep = w > 0
    X, y, w = X[keep], y[keep], w[keep]

    model = LogisticRegression(solver="lbfgs", C=1e6, max_iter=10000)
    model.fit(X, y, sample_weight=w)

    a = float(model.coef_[0, 0])
    b = float(model.intercept_[0])
    cutoff = float("nan") if abs(a) < 1e-12 else (-b / a)

    x_grid = np.linspace(float(np.min(m_vals)), float(np.max(m_vals)), 400).reshape(-1, 1)
    p_fit = model.predict_proba(x_grid)[:, 1]

    prob_err = np.sqrt(prob * (1 - prob) / trials)

    plt.figure()
    plt.errorbar(
        m_vals, prob, yerr=prob_err,
        fmt="o", capsize=2, elinewidth=1, markersize=5,
        label=f"Measured (± Standard Error, trials={trials})",
    )
    plt.plot(x_grid.ravel(), p_fit, linewidth=2, label="Logistic fit")

    if np.isfinite(cutoff):
        plt.axvline(cutoff, linestyle="--", linewidth=1.5, label=f"0.5 cutoff ≈ {cutoff:.2f}")

    plt.title("Clauses vs. P(success) with Logistic Sigmoid Fit")
    plt.xlabel("Number of Clauses (m)")
    plt.ylabel("P(success)")
    plt.ylim(-0.05, 1.05)
    plt.legend()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()

    return cutoff, model


if __name__ == "__main__":
    import multiprocessing as mp

    mp.set_start_method("spawn", force=True)

    start = time.time()

    m_values = range(M_MIN, M_MAX + 1)

    m_list, prob, success_counts, trial_counts, run_times, oracle_depths = run_experiment_parallel(
        m_values=m_values,
        num_vars=NUM_VARS,
        trials=TRIALS_PER_M,
        max_retries=MAX_RETRIES,
        processes=WORKERS,
    )

    end = time.time()
    print("\nTotal Run Time:", (end - start) / 60, "Min")

    with open(OUTPUT_PATH, "w") as f:
        f.write(f"NUM_VARS={NUM_VARS}\n")
        f.write(f"TRIALS_PER_M={TRIALS_PER_M}\n")
        f.write(f"MAX_RETRIES={MAX_RETRIES}\n")
        f.write(str(m_list) + "\n")
        f.write(str(prob) + "\n")
        f.write(str(success_counts) + "\n")
        f.write(str(run_times) + "\n")
        f.write(str(oracle_depths) + "\n")

    make_prob_plot(m_list, prob, trials=TRIALS_PER_M, save_path=PLOTS_DIR / "prob_plot.png")

    try:
        cutoff, _model = overlay_logistic_sigmoid_on_prob_plot(
            m_list,
            prob,
            success_counts,
            trials=TRIALS_PER_M,
            save_path=PLOTS_DIR / "prob_plot_sigmoid.png",
            show=True,
        )
        print(f"Estimated phase transition (p=0.5) at clauses m ≈ {cutoff:.2f}")
    except ModuleNotFoundError:
        print("scikit-learn not installed; skipping logistic sigmoid overlay. "
              "Install with: python -m pip install scikit-learn")

    make_time_plot(m_list, run_times, save_path=PLOTS_DIR / "time_plot.png")
    make_gate_depth_plot(m_list, oracle_depths, save_path=PLOTS_DIR / "depth_plot.png")