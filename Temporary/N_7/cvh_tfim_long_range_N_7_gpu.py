# GPU-accelerated version of Temporary/N_7/cvh_tfim_long_range_N_7.py
# Target hardware: NVIDIA RTX 4000 Ada (20 GB VRAM) + Intel i9-14900K (24 physical cores)
#
# Architecture:
#   (1) Hamiltonian diagonalization & propagator construction V = exp(-i H tau) run
#       on GPU in exact float64 / complex128.
#   (2) Reservoir time evolution (washout, X_train, X_test) runs in parallel on GPU
#       batched across (h_val, seed) pairs. Supports mixed precision:
#         - USE_FP32_EVOLUTION = True  -> complex64/float32 evolution (~30-50x faster on RTX 4000 Ada)
#         - USE_FP32_EVOLUTION = False -> full complex128/float64 evolution
#   (3) LinearRegression training and evaluation run on CPU in float64 using scikit-learn
#       (parallelized across physical CPU cores via joblib threads).
#
# Usage:
#   python Temporary/N_7/cvh_tfim_long_range_N_7_gpu.py                 # Default alpha_list = [1.0] (FP32 evol)
#   python Temporary/N_7/cvh_tfim_long_range_N_7_gpu.py --alpha 1 2     # Specific alpha value(s)
#   python Temporary/N_7/cvh_tfim_long_range_N_7_gpu.py --fp64          # Full FP64 evolution
#   python Temporary/N_7/cvh_tfim_long_range_N_7_gpu.py --verify        # Compare FP32 vs FP64 accuracy

import argparse
import os
import sys
import time
import resource
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression

# Allow running either from workspace root (QRC/) or from Temporary/N_7/
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from Models import (
    get_Pauli_X,
    get_Pauli_Y,
    get_Pauli_Z,
    get_XX,
    get_YY,
    get_ZZ,
    J_matrix_alpha,
    FullyConnected_TFIM,
)

# Avoid nested BLAS oversubscription when running sklearn across threads
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    from contextlib import nullcontext as threadpool_limits


# ---- 0. Default Compute Configuration ----
USE_FP32_EVOLUTION = True  # True: complex64 GPU evolution + float64 eigh/sklearn; False: full FP64
DEFAULT_PHYSICAL_CPUS = 22  # Optimal for i9-14900K (24 physical cores; avoids HT contention)


# ---- 1. Global data generation (Linear Memory 10 and NARMA 10) ----
n = 10  # delay
washout, train, test = 1000, 2000, 2000
total_steps = washout + train + test + n + 100
rng_data = np.random.default_rng(seed=42)
s_raw = rng_data.uniform(0.0, 0.2, total_steps)
y_raw = np.zeros(total_steps)

for i in range(n, total_steps):
    y_raw[i] = (
        0.1
        + 1.5 * s_raw[i - n] * s_raw[i - 1]
        + 0.05 * y_raw[i - 1] * np.sum(y_raw[i - n : i])
        + 0.3 * y_raw[i - 1]
    )

s = s_raw[100:] / 0.2
y_NARMA = y_raw[100:]
total_steps = total_steps - 100
y_LinMem = np.zeros(total_steps)
for i in range(n, total_steps):
    y_LinMem[i] = s[i - n]

s_washout_np = s[:washout]
s_train_np = s[washout : washout + train]
s_test_np = s[washout + train : washout + train + test]

y_train_NARMA = y_NARMA[washout : washout + train]
y_test_NARMA = y_NARMA[washout + train : washout + train + test]
y_train_LinMem = y_LinMem[washout : washout + train]
y_test_LinMem = y_LinMem[washout + train : washout + train + test]
Y_train_both = np.column_stack([y_train_LinMem, y_train_NARMA])

# ---- 2. Parameters & Readout Observables ----
N, J, tau = 7, 1, 10
DEFAULT_ALPHAS = [1.0]
dims = 2**N
sub_dim = 2 ** (N - 1)


def build_interleaved_obs_matrix(num_sites):
    """
    Constructs a real (2 * dims^2, n_obs) matrix so that for any contiguous
    complex rho_batch of shape (B, dims, dims):
        view_as_real(rho_batch).view(B, 2*dims^2) @ obs_interleaved
    computes exact Re(Tr(O_m @ rho)) = Re(o_m.conj().flatten() @ rho.flatten())
    in a single contiguous GEMM.
    """
    x_ops = get_Pauli_X(num_sites)
    y_ops = get_Pauli_Y(num_sites)
    z_ops = get_Pauli_Z(num_sites)
    xx_ops = get_XX(num_sites, x_ops)
    yy_ops = get_YY(num_sites, y_ops)
    zz_ops = get_ZZ(num_sites, z_ops)

    raw_obs = x_ops + y_ops + z_ops + xx_ops + yy_ops + zz_ops
    obs_complex = np.array([o.conj().flatten() for o in raw_obs], dtype=np.complex128)
    n_obs = obs_complex.shape[0]
    dim_sq = obs_complex.shape[1]

    obs_interleaved = np.empty((2 * dim_sq, n_obs), dtype=np.float64)
    obs_interleaved[0::2, :] = obs_complex.real.T
    obs_interleaved[1::2, :] = -obs_complex.imag.T
    return obs_interleaved


def build_input_rho_sequence(s_seq, device, rdtype):
    """Precomputes 2x2 real input density matrices rho_s(s_k) on GPU."""
    # Compute sqrt in float64 first, then cast to rdtype for best rounding accuracy
    s_t64 = torch.tensor(s_seq, device=device, dtype=torch.float64)
    one_minus_s = 1.0 - s_t64
    off_diag = torch.sqrt(s_t64 * one_minus_s)

    rho_s_seq = torch.empty((len(s_seq), 2, 2), device=device, dtype=torch.float64)
    rho_s_seq[:, 0, 0] = s_t64
    rho_s_seq[:, 0, 1] = off_diag
    rho_s_seq[:, 1, 0] = off_diag
    rho_s_seq[:, 1, 1] = one_minus_s
    return rho_s_seq.to(rdtype).contiguous()


def precompute_interaction_hamiltonians(num_sites, J_val, alpha_val, seed_values):
    """
    Since H(J_ij, h) = H_int(J_ij) + h * H_Z and J_ij depends only on `seed`
    (not `h_val`), build H_int once per seed and the constant diagonal of H_Z once.
    """
    states = np.arange(1 << num_sites, dtype=np.int32)
    h_z_diag = np.zeros(1 << num_sites, dtype=np.float64)
    for pos in range(num_sites):
        h_z_diag += 1 - 2 * ((states >> pos) & 1)

    H_int_all = np.empty((len(seed_values), 1 << num_sites, 1 << num_sites), dtype=np.float64)
    for idx, seed in enumerate(seed_values):
        local_rng = np.random.default_rng(seed)
        J_ij = J_matrix_alpha(num_sites, -J_val / 2, J_val / 2, alpha_val, local_rng, use_kac=False)
        H_int_all[idx] = FullyConnected_TFIM(num_sites, J_ij, 0.0).toarray()

    return H_int_all, h_z_diag


def select_batch_size(total_tasks, n_obs, device, use_fp32, max_batch_size=1024, safety_factor=0.60):
    """Dynamically selects a safe GPU batch size based on free VRAM (e.g., 20 GB RTX 4000 Ada)."""
    if device.type != "cuda":
        return min(64, total_tasks)

    free_vram, total_vram = torch.cuda.mem_get_info(device)
    usable_vram = free_vram * safety_factor

    # Memory per (h, seed) task:
    # - Phase A (FP64 eigh + V construction): ~6 complex128-equivalent matrices
    # - Phase B (evolution + features): ~6 complex matrices (8B fp32 / 16B fp64) + features
    bytes_eigh_peak = 6 * dims * dims * 16
    if use_fp32:
        bytes_evol_peak = 6 * dims * dims * 8 + (train + test) * n_obs * 4
    else:
        bytes_evol_peak = 6 * dims * dims * 16 + (train + test) * n_obs * 8
    bytes_per_task = max(bytes_eigh_peak, bytes_evol_peak)

    est_batch = max(1, int(usable_vram // bytes_per_task))
    batch_size = min(est_batch, max_batch_size, total_tasks)

    precision_tag = "FP32 (complex64) evol + FP64 eigh/sklearn" if use_fp32 else "Full FP64 (complex128)"
    print(
        f"[GPU] {torch.cuda.get_device_name(device)} | Mode: {precision_tag}\n"
        f"      Free VRAM: {free_vram / (1024**3):.2f} / {total_vram / (1024**3):.2f} GB | "
        f"Batch size: {batch_size} (~{batch_size * bytes_per_task / (1024**3):.2f} GB peak)"
    )
    return batch_size


# ---- 3. Batched GPU Feature Extraction (X_train, X_test) ----
@torch.no_grad()
def extract_features_batch_gpu(
    H_int_gpu,
    h_z_diag_gpu,
    diag_idx_gpu,
    obs_interleaved_gpu,
    rho_s_washout,
    rho_s_train,
    rho_s_test,
    h_batch_vals,
    seed_batch_indices,
    tau_val,
    device,
    use_fp32=True,
):
    """
    For a batch of B pairs of (h_val, seed), diagonalizes H in FP64, evolves rho
    in `complex64` (if use_fp32=True) or `complex128` (if use_fp32=False), and
    returns float64 CPU numpy arrays of shapes:
        X_train_np: (B, train, n_obs)
        X_test_np:  (B, test, n_obs)
    """
    B = len(h_batch_vals)
    n_obs = obs_interleaved_gpu.shape[1]
    rdtype = torch.float32 if use_fp32 else torch.float64
    cdtype = torch.complex64 if use_fp32 else torch.complex128

    # 3.1 Assemble batch of Hamiltonians H = H_int(seed) + h * diag(H_Z) in exact FP64
    seed_idx_t = torch.tensor(seed_batch_indices, device=device, dtype=torch.long)
    h_t = torch.tensor(h_batch_vals, device=device, dtype=torch.float64)

    H_batch = H_int_gpu.index_select(0, seed_idx_t).clone()
    H_batch[:, diag_idx_gpu, diag_idx_gpu] += h_t.unsqueeze(1) * h_z_diag_gpu.unsqueeze(0)

    # 3.2 Batched eigendecomposition & propagator V = exp(-i H tau) in exact FP64/complex128
    E_batch, U_batch = torch.linalg.eigh(H_batch)
    del H_batch

    exp_phase = torch.exp((-1j * tau_val) * E_batch)  # (B, dims) complex128
    U_complex = U_batch.to(torch.complex128)
    del E_batch, U_batch

    V_batch_64 = torch.bmm(U_complex * exp_phase.unsqueeze(1), U_complex.transpose(1, 2))
    del U_complex, exp_phase

    # Cast propagator to evolution precision (complex64 or complex128)
    V_batch = V_batch_64.to(cdtype).contiguous()
    del V_batch_64
    V_dag_batch = V_batch.mH.contiguous()

    # 3.3 Pre-allocate working buffers (zero allocations inside time loops)
    rho_batch = torch.full((B, dims, dims), 1.0 / dims, device=device, dtype=cdtype)
    rho_reduced = torch.empty((B, sub_dim, sub_dim), device=device, dtype=cdtype)
    rho_in = torch.empty((B, dims, dims), device=device, dtype=cdtype)
    rho_in_5d = rho_in.view(B, 2, sub_dim, 2, sub_dim)
    rho_tmp = torch.empty((B, dims, dims), device=device, dtype=cdtype)
    rho_batch_real_flat = torch.view_as_real(rho_batch).view(B, 2 * dims * dims)

    def step_inplace(rho_s_t):
        # Partial trace over spin 1: Tr_1(rho) = rho_00 + rho_11
        torch.add(
            rho_batch[:, :sub_dim, :sub_dim],
            rho_batch[:, sub_dim:, sub_dim:],
            out=rho_reduced,
        )
        # Kronecker product: rho_in = rho_s(s_k) \otimes rho_reduced
        torch.mul(
            rho_s_t.view(1, 2, 1, 2, 1),
            rho_reduced.unsqueeze(1).unsqueeze(3),
            out=rho_in_5d,
        )
        # Unitary evolution: rho <- V @ rho_in @ V^H
        torch.bmm(V_batch, rho_in, out=rho_tmp)
        torch.bmm(rho_tmp, V_dag_batch, out=rho_batch)

    # 3.4 Washout phase
    for t in range(rho_s_washout.shape[0]):
        step_inplace(rho_s_washout[t])

    # 3.5 Training feature extraction (stored as (T, B, n_obs) for contiguous in-place GEMM)
    T_train = rho_s_train.shape[0]
    X_train_tbn = torch.empty((T_train, B, n_obs), device=device, dtype=rdtype)
    for t in range(T_train):
        step_inplace(rho_s_train[t])
        torch.mm(rho_batch_real_flat, obs_interleaved_gpu, out=X_train_tbn[t])

    # 3.6 Testing feature extraction
    T_test = rho_s_test.shape[0]
    X_test_tbn = torch.empty((T_test, B, n_obs), device=device, dtype=rdtype)
    for t in range(T_test):
        step_inplace(rho_s_test[t])
        torch.mm(rho_batch_real_flat, obs_interleaved_gpu, out=X_test_tbn[t])

    # Transpose to (B, T, n_obs), move to CPU, and ensure float64 for scikit-learn
    X_train_np = X_train_tbn.permute(1, 0, 2).contiguous().cpu().numpy().astype(np.float64, copy=False)
    X_test_np = X_test_tbn.permute(1, 0, 2).contiguous().cpu().numpy().astype(np.float64, copy=False)

    del V_batch, V_dag_batch, rho_batch, rho_reduced, rho_in, rho_in_5d, rho_tmp
    del X_train_tbn, X_test_tbn
    return X_train_np, X_test_np


# ---- 4. CPU scikit-learn Training & Capacity Evaluation ----
def fit_and_evaluate_single_cpu(X_train_i, X_test_i):
    """
    Trains and evaluates LinearRegression on CPU in float64 using scikit-learn.
    Fitting both targets [LinMem, NARMA] together performs a single SVD per
    realization and produces mathematically identical predictions to two
    separate LinearRegression fits.
    """
    with threadpool_limits(limits=1):
        model = LinearRegression()
        model.fit(X_train_i, Y_train_both)
        Y_pred = model.predict(X_test_i)

    y_pred_LinMem = Y_pred[:, 0]
    y_pred_NARMA = Y_pred[:, 1]

    cov_LinMem = np.cov(y_test_LinMem, y_pred_LinMem)
    cov_NARMA = np.cov(y_test_NARMA, y_pred_NARMA)

    c_lin = (cov_LinMem[0, 1] ** 2) / (cov_LinMem[0, 0] * cov_LinMem[1, 1])
    c_narma = (cov_NARMA[0, 1] ** 2) / (cov_NARMA[0, 0] * cov_NARMA[1, 1])
    return c_lin, c_narma


# ---- 5. Built-in FP32 vs FP64 Verification ----
def verify_fp32_vs_fp64(
    H_int_gpu,
    h_z_diag_gpu,
    diag_idx_gpu,
    obs_interleaved_np,
    device,
    n_cpus,
    test_h_values=(0.005, 0.05, 0.25, 1.0, 50.0),
    n_test_seeds=5,
):
    """Compares complex64 vs complex128 evolution against identical sklearn CPU fits."""
    print(
        f"\n=== Verifying FP32 (complex64) vs FP64 (complex128) across "
        f"{len(test_h_values)} h_values x {n_test_seeds} seeds ==="
    )
    h_batch = [float(h) for h in test_h_values for _ in range(n_test_seeds)]
    seed_batch = [s_idx for _ in test_h_values for s_idx in range(n_test_seeds)]

    outputs = {}
    for mode_name, use_fp32 in [("FP64", False), ("FP32", True)]:
        rdtype = torch.float32 if use_fp32 else torch.float64
        obs_gpu = torch.tensor(obs_interleaved_np, device=device, dtype=rdtype).contiguous()
        rw = build_input_rho_sequence(s_washout_np, device, rdtype)
        rtr = build_input_rho_sequence(s_train_np, device, rdtype)
        rte = build_input_rho_sequence(s_test_np, device, rdtype)

        t0 = time.time()
        X_tr, X_te = extract_features_batch_gpu(
            H_int_gpu=H_int_gpu,
            h_z_diag_gpu=h_z_diag_gpu,
            diag_idx_gpu=diag_idx_gpu,
            obs_interleaved_gpu=obs_gpu,
            rho_s_washout=rw,
            rho_s_train=rtr,
            rho_s_test=rte,
            h_batch_vals=h_batch,
            seed_batch_indices=seed_batch,
            tau_val=tau,
            device=device,
            use_fp32=use_fp32,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0

        scores = Parallel(n_jobs=n_cpus, prefer="threads")(
            delayed(fit_and_evaluate_single_cpu)(X_tr[i], X_te[i]) for i in range(len(h_batch))
        )
        scores_arr = np.array(scores).reshape(len(test_h_values), n_test_seeds, 2)
        outputs[mode_name] = (scores_arr, X_te, dt)
        del obs_gpu, rw, rtr, rte, X_tr
        if device.type == "cuda":
            torch.cuda.empty_cache()

    s64, x64, t64 = outputs["FP64"]
    s32, x32, t32 = outputs["FP32"]
    print(f"Batch GPU time ({len(h_batch)} runs): FP64 = {t64:.2f}s | FP32 = {t32:.2f}s (speedup: {t64 / max(t32, 1e-6):.1f}x)")
    print(f"{'h':>8s} | {'LinMem FP64':>11s} {'FP32':>9s} {'|diff|':>9s} | {'NARMA FP64':>10s} {'FP32':>9s} {'|diff|':>9s} | {'max|dX|':>9s}")
    print("-" * 92)
    for idx, h_val in enumerate(test_h_values):
        lm64, lm32 = s64[idx, :, 0].mean(), s32[idx, :, 0].mean()
        na64, na32 = s64[idx, :, 1].mean(), s32[idx, :, 1].mean()
        dx = np.max(np.abs(x64[idx * n_test_seeds : (idx + 1) * n_test_seeds] - x32[idx * n_test_seeds : (idx + 1) * n_test_seeds]))
        print(
            f"{h_val:8.4f} | {lm64:11.6f} {lm32:9.6f} {abs(lm64 - lm32):9.2e} | "
            f"{na64:10.6f} {na32:9.6f} {abs(na64 - na32):9.2e} | {dx:9.2e}"
        )
    print("=" * 92 + "\n")


# ---- 6. MAIN EXECUTION ----
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPU-accelerated C vs h scan with CPU scikit-learn readout.")
    parser.add_argument(
        "--alpha",
        type=float,
        nargs="+",
        default=DEFAULT_ALPHAS,
        help=f"Power-law decay exponent(s) alpha to run (default: {DEFAULT_ALPHAS}).",
    )
    parser.add_argument(
        "--fp64",
        action="store_true",
        help="Use full FP64 (complex128) GPU evolution instead of mixed-precision FP32 (complex64).",
    )
    parser.add_argument(
        "--n-cpus",
        type=int,
        default=None,
        help=f"Number of CPU threads for sklearn LinearRegression (default: SLURM_CPUS_PER_TASK or {DEFAULT_PHYSICAL_CPUS}).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run a quick FP32 vs FP64 accuracy & speedup verification and exit.",
    )
    args = parser.parse_args()

    alpha_list = args.alpha
    use_fp32 = USE_FP32_EVOLUTION and (not args.fp64)
    overall_start_time = time.time()

    # Keep IEEE FP32 precision (disable 10-bit TF32 truncation on Ada/Ampere Tensor Cores)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device for reservoir dynamics: {device}")

    h_values = np.logspace(-2, 2, 41) * 0.5
    n_realizations = 100
    seed_values = list(range(n_realizations))

    # Cap default CPU threads to physical cores (22 on i9-14900K) unless overridden
    if args.n_cpus is not None:
        n_cpus = max(1, args.n_cpus)
    elif os.environ.get("SLURM_CPUS_PER_TASK"):
        n_cpus = int(os.environ["SLURM_CPUS_PER_TASK"])
    else:
        n_cpus = min(DEFAULT_PHYSICAL_CPUS, os.cpu_count() or 1)

    print(
        f"Running alphas = {alpha_list}, N = {N} | "
        f"{len(h_values)} h_values x {n_realizations} seeds = {len(h_values) * n_realizations} runs per alpha | "
        f"CPU threads for sklearn: {n_cpus}"
    )

    # Precompute alpha-independent observables and input sequences once
    t0 = time.time()
    obs_interleaved_np = build_interleaved_obs_matrix(N)
    n_obs = obs_interleaved_np.shape[1]
    diag_idx_gpu = torch.arange(dims, device=device, dtype=torch.long)

    if args.verify:
        for alpha_val in alpha_list:
            print(f"\n--- Verification for alpha = {alpha_val} ---")
            H_int_all_np, h_z_diag_np = precompute_interaction_hamiltonians(N, J, alpha_val, seed_values)
            H_int_gpu = torch.tensor(H_int_all_np, device=device, dtype=torch.float64).contiguous()
            h_z_diag_gpu = torch.tensor(h_z_diag_np, device=device, dtype=torch.float64).contiguous()
            del H_int_all_np
            verify_fp32_vs_fp64(
                H_int_gpu=H_int_gpu,
                h_z_diag_gpu=h_z_diag_gpu,
                diag_idx_gpu=diag_idx_gpu,
                obs_interleaved_np=obs_interleaved_np,
                device=device,
                n_cpus=n_cpus,
            )
            del H_int_gpu, h_z_diag_gpu
            if device.type == "cuda":
                torch.cuda.empty_cache()
        sys.exit(0)

    evol_rdtype = torch.float32 if use_fp32 else torch.float64
    obs_interleaved_gpu = torch.tensor(obs_interleaved_np, device=device, dtype=evol_rdtype).contiguous()
    del obs_interleaved_np

    rho_s_washout = build_input_rho_sequence(s_washout_np, device, evol_rdtype)
    rho_s_train = build_input_rho_sequence(s_train_np, device, evol_rdtype)
    rho_s_test = build_input_rho_sequence(s_test_np, device, evol_rdtype)
    print(f"Shared observable & input setup finished in {time.time() - t0:.2f} s.")

    # Flatten all (h_idx, seed_idx) tasks so GPU batches span across both seeds AND h_values
    tasks = [
        (h_idx, s_idx, float(h_val))
        for h_idx, h_val in enumerate(h_values)
        for s_idx in range(n_realizations)
    ]
    total_tasks = len(tasks)

    prec_suffix = "fp32" if use_fp32 else "fp64"
    output_dir = f"Data/Cvh/N_{N}"
    os.makedirs(output_dir, exist_ok=True)

    for alpha_val in alpha_list:
        alpha_start_time = time.time()
        print(f"\n================ Starting scan for alpha = {alpha_val} ================")

        t_ham = time.time()
        H_int_all_np, h_z_diag_np = precompute_interaction_hamiltonians(N, J, alpha_val, seed_values)
        H_int_gpu = torch.tensor(H_int_all_np, device=device, dtype=torch.float64).contiguous()
        h_z_diag_gpu = torch.tensor(h_z_diag_np, device=device, dtype=torch.float64).contiguous()
        del H_int_all_np
        print(f"Hamiltonian precomputation for alpha = {alpha_val} finished in {time.time() - t_ham:.2f} s.")

        batch_size = select_batch_size(total_tasks, n_obs, device, use_fp32=use_fp32, max_batch_size=1024)
        results_matrix = np.zeros((len(h_values), n_realizations, 2), dtype=np.float64)

        gpu_time_total = 0.0
        cpu_time_total = 0.0

        for b_start in range(0, total_tasks, batch_size):
            batch = tasks[b_start : b_start + batch_size]
            h_batch_vals = [item[2] for item in batch]
            seed_batch_indices = [item[1] for item in batch]

            # Step 1: Extract X_train and X_test in parallel on GPU
            t_gpu = time.time()
            X_train_batch, X_test_batch = extract_features_batch_gpu(
                H_int_gpu=H_int_gpu,
                h_z_diag_gpu=h_z_diag_gpu,
                diag_idx_gpu=diag_idx_gpu,
                obs_interleaved_gpu=obs_interleaved_gpu,
                rho_s_washout=rho_s_washout,
                rho_s_train=rho_s_train,
                rho_s_test=rho_s_test,
                h_batch_vals=h_batch_vals,
                seed_batch_indices=seed_batch_indices,
                tau_val=tau,
                device=device,
                use_fp32=use_fp32,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_gpu = time.time() - t_gpu
            gpu_time_total += dt_gpu

            # Step 2: Fit and evaluate LinearRegression on CPU via scikit-learn
            t_cpu = time.time()
            batch_scores = Parallel(n_jobs=n_cpus, prefer="threads")(
                delayed(fit_and_evaluate_single_cpu)(X_train_batch[i], X_test_batch[i])
                for i in range(len(batch))
            )
            dt_cpu = time.time() - t_cpu
            cpu_time_total += dt_cpu

            for (h_idx, s_idx, _), (c_lin, c_narma) in zip(batch, batch_scores):
                results_matrix[h_idx, s_idx, 0] = c_lin
                results_matrix[h_idx, s_idx, 1] = c_narma

            del X_train_batch, X_test_batch
            if device.type == "cuda":
                torch.cuda.empty_cache()

            done = b_start + len(batch)
            print(
                f"[alpha={alpha_val}] Progress: {done}/{total_tasks} ({100.0 * done / total_tasks:.1f}%) | "
                f"GPU: {dt_gpu:.2f}s | CPU sklearn: {dt_cpu:.2f}s"
            )

        del H_int_gpu, h_z_diag_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Separate tasks along last axis
        matrix_LinMem = results_matrix[:, :, 0]
        matrix_NARMA = results_matrix[:, :, 1]

        # Compute statistics for Linear Memory
        c_mean_LinMem = np.mean(matrix_LinMem, axis=1)
        c_std_LinMem = np.std(matrix_LinMem, axis=1)
        c_se_LinMem = np.std(matrix_LinMem, axis=1, ddof=1) / np.sqrt(n_realizations)

        # Compute statistics for NARMA
        c_mean_NARMA = np.mean(matrix_NARMA, axis=1)
        c_std_NARMA = np.std(matrix_NARMA, axis=1)
        c_se_NARMA = np.std(matrix_NARMA, axis=1, ddof=1) / np.sqrt(n_realizations)

        output_file = os.path.join(output_dir, f"cvh_tfim_alpha_{alpha_val}_N_{N}_gpu_{prec_suffix}.npz")
        np.savez_compressed(
            output_file,
            n_realizations=n_realizations,
            h_values=h_values,
            # Raw matrix outputs
            c_raw_LinMem=matrix_LinMem,
            c_raw_NARMA=matrix_NARMA,
            # LinMem Metrics
            c_mean_LinMem=c_mean_LinMem,
            c_std_LinMem=c_std_LinMem,
            c_se_LinMem=c_se_LinMem,
            # NARMA Metrics
            c_mean_NARMA=c_mean_NARMA,
            c_std_NARMA=c_std_NARMA,
            c_se_NARMA=c_se_NARMA,
            # Metadata
            n_spins=N,
            J_val=J,
            tau_val=tau,
            alpha=alpha_val,
            evolution_precision=prec_suffix,
            model="long-range transverse field ising model; H = sum_ij J_ij X_i X_j + h sum_i Z_i; J_ij = J_ij0/max(|i-j|^alpha, N-|i-j|^alpha) in U(-J_val/2,J_val/2).",
        )
        print(f"Simulation complete for alpha = {alpha_val}. Final data saved to {output_file}.")
        print(f"--- Resource Usage Report (power law {alpha_val}, GPU {prec_suffix} + sklearn) ---")
        print(f"Total GPU Feature Extraction Time: {gpu_time_total:.2f} seconds")
        print(f"Total CPU sklearn Regression Time: {cpu_time_total:.2f} seconds")
        print(f"Scan for alpha = {alpha_val} Finished in {time.time() - alpha_start_time:.2f} seconds.")

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"\nAll alphas {alpha_list} complete! Peak CPU RAM: {usage / 1024:.2f} MB | Total Wall Time: {time.time() - overall_start_time:.2f} s.")
