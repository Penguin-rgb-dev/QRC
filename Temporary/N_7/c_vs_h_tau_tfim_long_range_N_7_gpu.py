# GPU-accelerated 2D scan of Capacity (Linear Memory 10 & NARMA 10) over (h_values, tau_values)
# across MULTIPLE power-law exponents `alpha` for the long-range TFIM.
# Target hardware: NVIDIA RTX 4000 Ada (20 GB VRAM) + Intel i9-14900K (24 physical cores)
#
# Architecture:
#   (1) Shared observables, input density sequences, and H_Z diagonal are uploaded to GPU ONCE
#       and reused across all alpha values.
#   (2) For each alpha, seed-dependent interaction Hamiltonians H_int are built once on CPU and
#       uploaded to GPU. Each (h, seed) Hamiltonian is diagonalized ONCE in exact float64
#       (torch.linalg.eigh) and reused across all tau_values.
#   (3) Reservoir time evolution (washout, X_train, X_test) runs in parallel on GPU batched
#       across (h_val, tau_val, seed) triples. Supports mixed precision:
#         - USE_FP32_EVOLUTION = True  -> complex64/float32 evolution (~30-50x faster on RTX 4000 Ada)
#         - USE_FP32_EVOLUTION = False -> full complex128/float64 evolution
#   (4) LinearRegression training and evaluation run on CPU in float64 using scikit-learn
#       (parallelized across physical CPU cores via joblib threads).
#   (5) Saves one .npz file immediately after each alpha finishes (safe for long sweeps;
#       use --skip-existing to resume interrupted runs).
#
# Usage:
#   python Temporary/N_7/c_vs_h_tau_tfim_long_range_N_7_gpu.py
#   python Temporary/N_7/c_vs_h_tau_tfim_long_range_N_7_gpu.py --alpha 0.5 1 2 3 5 10
#   python Temporary/N_7/c_vs_h_tau_tfim_long_range_N_7_gpu.py --alpha 1 2 --tau 0.5 1 2 5 10 20 50
#   python Temporary/N_7/c_vs_h_tau_tfim_long_range_N_7_gpu.py --alpha 1 2 --skip-existing
#   python Temporary/N_7/c_vs_h_tau_tfim_long_range_N_7_gpu.py --fp64
#   python Temporary/N_7/c_vs_h_tau_tfim_long_range_N_7_gpu.py --verify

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


# ---- 2. System Parameters & Default Scan Grids ----
N, J = 7, 1
DEFAULT_ALPHAS = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]  # PUT YOUR alpha_values HERE!
DEFAULT_H_VALUES = np.logspace(-2, 2, 41) * 0.5
DEFAULT_TAU_VALUES = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0])       # PUT YOUR tau_values HERE!
DEFAULT_N_REALIZATIONS = 100

dims = 2**N
sub_dim = 2 ** (N - 1)

MODEL_DESC = (
    "long-range transverse field ising model; H = sum_ij J_ij X_i X_j + h sum_i Z_i; "
    "J_ij = J_ij0/min(|i-j|, N-|i-j|)^alpha in U(-J_val/2,J_val/2)."
)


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
    s_t64 = torch.tensor(s_seq, device=device, dtype=torch.float64)
    one_minus_s = 1.0 - s_t64
    off_diag = torch.sqrt(s_t64 * one_minus_s)

    rho_s_seq = torch.empty((len(s_seq), 2, 2), device=device, dtype=torch.float64)
    rho_s_seq[:, 0, 0] = s_t64
    rho_s_seq[:, 0, 1] = off_diag
    rho_s_seq[:, 1, 0] = off_diag
    rho_s_seq[:, 1, 1] = one_minus_s
    return rho_s_seq.to(rdtype).contiguous()


def build_hz_diagonal(num_sites):
    """Computes the constant diagonal of H_Z = sum_i Z_i."""
    states = np.arange(1 << num_sites, dtype=np.int32)
    h_z_diag = np.zeros(1 << num_sites, dtype=np.float64)
    for pos in range(num_sites):
        h_z_diag += 1 - 2 * ((states >> pos) & 1)
    return h_z_diag


def precompute_interaction_hamiltonians(num_sites, J_val, alpha_val, seed_values):
    """
    Builds seed-dependent long-range interaction Hamiltonians H_int (with h = 0)
    once per seed for a given `alpha_val`.
    """
    H_int_all = np.empty((len(seed_values), 1 << num_sites, 1 << num_sites), dtype=np.float64)
    for idx, seed in enumerate(seed_values):
        local_rng = np.random.default_rng(seed)
        J_ij = J_matrix_alpha(num_sites, -J_val / 2, J_val / 2, alpha_val, local_rng, use_kac=False)
        H_int_all[idx] = FullyConnected_TFIM(num_sites, J_ij, 0.0).toarray()
    return H_int_all


def select_batch_size(total_tasks, n_obs, device, use_fp32, max_batch_size=1024, safety_factor=0.60):
    """Dynamically selects a safe GPU batch size based on free VRAM (e.g., 20 GB RTX 4000 Ada)."""
    if device.type != "cuda":
        return min(64, total_tasks)

    free_vram, total_vram = torch.cuda.mem_get_info(device)
    usable_vram = free_vram * safety_factor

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


# ---- 3. Batched GPU Diagonalization & Feature Extraction ----
@torch.no_grad()
def diagonalize_hs_chunk_gpu(H_int_gpu, h_z_diag_gpu, diag_idx_gpu, h_chunk_vals, seed_chunk_indices, device):
    """
    Assembles and diagonalizes a chunk of M (h, seed) Hamiltonians ONCE in exact FP64.
    The resulting (E_chunk, U_complex) are reused across all tau_values.
    """
    seed_idx_t = torch.tensor(seed_chunk_indices, device=device, dtype=torch.long)
    h_t = torch.tensor(h_chunk_vals, device=device, dtype=torch.float64)

    H_batch = H_int_gpu.index_select(0, seed_idx_t).clone()
    H_batch[:, diag_idx_gpu, diag_idx_gpu] += h_t.unsqueeze(1) * h_z_diag_gpu.unsqueeze(0)

    E_chunk, U_chunk = torch.linalg.eigh(H_batch)
    del H_batch

    U_complex = U_chunk.to(torch.complex128)
    del U_chunk
    return E_chunk, U_complex


@torch.no_grad()
def extract_features_from_eigh_gpu(
    E_chunk,
    U_complex,
    tau_chunk_vals,
    obs_interleaved_gpu,
    rho_s_washout,
    rho_s_train,
    rho_s_test,
    device,
    use_fp32=True,
):
    """
    Given M pre-diagonalized (h, seed) Hamiltonians (E_chunk, U_complex) and K values
    in `tau_chunk_vals`, evaluates all B = M * K combinations in parallel on GPU.

    Ordering along axis 0 of returned arrays:
        index = k * M + m   (for k in range(K), m in range(M))
    Returns float64 CPU numpy arrays:
        X_train_np: (B, train, n_obs)
        X_test_np:  (B, test, n_obs)
    """
    M = E_chunk.shape[0]
    K = len(tau_chunk_vals)
    B = M * K
    n_obs = obs_interleaved_gpu.shape[1]
    rdtype = torch.float32 if use_fp32 else torch.float64
    cdtype = torch.complex64 if use_fp32 else torch.complex128

    # 3.1 Build batched propagators V(tau) = U diag(e^{-i E tau}) U^T in exact complex128,
    #     then store in cdtype slice-by-slice to keep peak VRAM low.
    U_T = U_complex.transpose(1, 2)
    V_batch = torch.empty((B, dims, dims), device=device, dtype=cdtype)
    for k, tau_val in enumerate(tau_chunk_vals):
        exp_phase = torch.exp((-1j * float(tau_val)) * E_chunk)  # (M, dims) complex128
        V_k = torch.bmm(U_complex * exp_phase.unsqueeze(1), U_T)
        V_batch[k * M : (k + 1) * M].copy_(V_k.to(cdtype))
        del V_k, exp_phase
    V_dag_batch = V_batch.mH.contiguous()

    # 3.2 Pre-allocate working buffers (zero allocations inside time loops)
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

    # 3.3 Washout phase
    for t in range(rho_s_washout.shape[0]):
        step_inplace(rho_s_washout[t])

    # 3.4 Training feature extraction (stored as (T, B, n_obs) for contiguous in-place GEMM)
    T_train = rho_s_train.shape[0]
    X_train_tbn = torch.empty((T_train, B, n_obs), device=device, dtype=rdtype)
    for t in range(T_train):
        step_inplace(rho_s_train[t])
        torch.mm(rho_batch_real_flat, obs_interleaved_gpu, out=X_train_tbn[t])

    # 3.5 Testing feature extraction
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
    alpha_val,
    test_h_values=(0.005, 0.25, 50.0),
    test_tau_values=(1.0, 10.0),
    n_test_seeds=3,
):
    """Compares complex64 vs complex128 evolution across representative (h, tau) pairs."""
    print(
        f"\n=== Verifying FP32 vs FP64 (alpha = {alpha_val}) across "
        f"{len(test_h_values)} h x {len(test_tau_values)} tau x {n_test_seeds} seeds ==="
    )
    h_chunk = [float(h) for h in test_h_values for _ in range(n_test_seeds)]
    seed_chunk = [s_idx for _ in test_h_values for s_idx in range(n_test_seeds)]
    E_chunk, U_complex = diagonalize_hs_chunk_gpu(
        H_int_gpu, h_z_diag_gpu, diag_idx_gpu, h_chunk, seed_chunk, device
    )

    outputs = {}
    for mode_name, use_fp32 in [("FP64", False), ("FP32", True)]:
        rdtype = torch.float32 if use_fp32 else torch.float64
        obs_gpu = torch.tensor(obs_interleaved_np, device=device, dtype=rdtype).contiguous()
        rw = build_input_rho_sequence(s_washout_np, device, rdtype)
        rtr = build_input_rho_sequence(s_train_np, device, rdtype)
        rte = build_input_rho_sequence(s_test_np, device, rdtype)

        t0 = time.time()
        X_tr, X_te = extract_features_from_eigh_gpu(
            E_chunk=E_chunk,
            U_complex=U_complex,
            tau_chunk_vals=test_tau_values,
            obs_interleaved_gpu=obs_gpu,
            rho_s_washout=rw,
            rho_s_train=rtr,
            rho_s_test=rte,
            device=device,
            use_fp32=use_fp32,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0

        scores = Parallel(n_jobs=n_cpus, prefer="threads")(
            delayed(fit_and_evaluate_single_cpu)(X_tr[i], X_te[i]) for i in range(X_tr.shape[0])
        )
        scores_arr = np.array(scores).reshape(len(test_tau_values), len(test_h_values), n_test_seeds, 2)
        outputs[mode_name] = (scores_arr, X_te, dt)
        del obs_gpu, rw, rtr, rte, X_tr
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del E_chunk, U_complex
    s64, _, t64 = outputs["FP64"]
    s32, _, t32 = outputs["FP32"]
    M = len(h_chunk)
    print(f"Batch GPU time ({M * len(test_tau_values)} runs): FP64 = {t64:.2f}s | FP32 = {t32:.2f}s (speedup: {t64 / max(t32, 1e-6):.1f}x)")
    print(f"{'h':>7s} {'tau':>6s} | {'LinMem FP64':>11s} {'FP32':>9s} {'|diff|':>9s} | {'NARMA FP64':>10s} {'FP32':>9s} {'|diff|':>9s}")
    print("-" * 86)
    for k, tau_val in enumerate(test_tau_values):
        for hi, h_val in enumerate(test_h_values):
            lm64, lm32 = s64[k, hi, :, 0].mean(), s32[k, hi, :, 0].mean()
            na64, na32 = s64[k, hi, :, 1].mean(), s32[k, hi, :, 1].mean()
            print(
                f"{h_val:7.4f} {tau_val:6.2f} | {lm64:11.6f} {lm32:9.6f} {abs(lm64 - lm32):9.2e} | "
                f"{na64:10.6f} {na32:9.6f} {abs(na64 - na32):9.2e}"
            )
    print("=" * 86 + "\n")


# ---- 6. MAIN EXECUTION ----
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GPU-accelerated 2D (h_values, tau_values) scan across multiple alpha values (long-range TFIM)."
    )
    parser.add_argument(
        "--alpha",
        type=float,
        nargs="+",
        default=DEFAULT_ALPHAS,
        help=f"One or more power-law decay exponents alpha to evaluate (default: {DEFAULT_ALPHAS}).",
    )
    parser.add_argument(
        "--tau",
        type=float,
        nargs="+",
        default=None,
        help="Optional list of tau_values to override DEFAULT_TAU_VALUES.",
    )
    parser.add_argument(
        "--h",
        type=float,
        nargs="+",
        default=None,
        help="Optional list of h_values to override DEFAULT_H_VALUES.",
    )
    parser.add_argument(
        "--n-realizations",
        type=int,
        default=DEFAULT_N_REALIZATIONS,
        help=f"Number of disorder realizations / seeds (default: {DEFAULT_N_REALIZATIONS}).",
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
        "--skip-existing",
        action="store_true",
        help="Skip any alpha whose output .npz file already exists on disk.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run a quick FP32 vs FP64 accuracy & speedup verification for each alpha and exit.",
    )
    args = parser.parse_args()

    alpha_list = args.alpha
    h_values = np.asarray(args.h, dtype=np.float64) if args.h is not None else DEFAULT_H_VALUES
    tau_values = np.asarray(args.tau, dtype=np.float64) if args.tau is not None else DEFAULT_TAU_VALUES
    n_realizations = args.n_realizations
    seed_values = list(range(n_realizations))

    use_fp32 = USE_FP32_EVOLUTION and (not args.fp64)
    overall_start_time = time.time()

    # Keep IEEE FP32 precision (disable 10-bit TF32 truncation on Ada/Ampere Tensor Cores)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device for reservoir dynamics: {device}")

    # Cap default CPU threads to physical cores (22 on i9-14900K) unless overridden
    if args.n_cpus is not None:
        n_cpus = max(1, args.n_cpus)
    elif os.environ.get("SLURM_CPUS_PER_TASK"):
        n_cpus = int(os.environ["SLURM_CPUS_PER_TASK"])
    else:
        n_cpus = min(DEFAULT_PHYSICAL_CPUS, os.cpu_count() or 1)

    n_h = len(h_values)
    n_tau = len(tau_values)
    total_hs = n_h * n_realizations
    total_tasks_per_alpha = total_hs * n_tau

    print(
        f"Running long-range TFIM, N = {N}, alphas = {alpha_list} | "
        f"{n_h} h_values x {n_tau} tau_values x {n_realizations} seeds = {total_tasks_per_alpha} runs per alpha | "
        f"CPU threads for sklearn: {n_cpus}"
    )

    # Precompute alpha-independent observables, H_Z diagonal, and input sequences ONCE
    t0 = time.time()
    obs_interleaved_np = build_interleaved_obs_matrix(N)
    n_obs = obs_interleaved_np.shape[1]

    h_z_diag_np = build_hz_diagonal(N)
    h_z_diag_gpu = torch.tensor(h_z_diag_np, device=device, dtype=torch.float64).contiguous()
    diag_idx_gpu = torch.arange(dims, device=device, dtype=torch.long)

    if args.verify:
        for alpha_val in alpha_list:
            H_int_all_np = precompute_interaction_hamiltonians(N, J, alpha_val, seed_values)
            H_int_gpu = torch.tensor(H_int_all_np, device=device, dtype=torch.float64).contiguous()
            del H_int_all_np
            verify_fp32_vs_fp64(
                H_int_gpu=H_int_gpu,
                h_z_diag_gpu=h_z_diag_gpu,
                diag_idx_gpu=diag_idx_gpu,
                obs_interleaved_np=obs_interleaved_np,
                device=device,
                n_cpus=n_cpus,
                alpha_val=alpha_val,
            )
            del H_int_gpu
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

    hs_pairs = [
        (h_idx, s_idx, float(h_val))
        for h_idx, h_val in enumerate(h_values)
        for s_idx in range(n_realizations)
    ]

    prec_suffix = "fp32" if use_fp32 else "fp64"
    output_dir = f"Data/Cvh/N_{N}"
    os.makedirs(output_dir, exist_ok=True)
    ddof = 1 if n_realizations > 1 else 0

    for alpha_idx, alpha_val in enumerate(alpha_list, start=1):
        model_label = f"long_range_alpha_{alpha_val}"
        output_file = os.path.join(output_dir, f"c_vs_h_tau_tfim_{model_label}_N_{N}_gpu_{prec_suffix}.npz")

        if args.skip_existing and os.path.exists(output_file):
            print(f"\n[{alpha_idx}/{len(alpha_list)}] Skipping alpha = {alpha_val} (already exists: {output_file})")
            continue

        alpha_start_time = time.time()
        print(f"\n================ [{alpha_idx}/{len(alpha_list)}] Starting 2D (h, tau) scan for alpha = {alpha_val} ================")

        t_ham = time.time()
        H_int_all_np = precompute_interaction_hamiltonians(N, J, alpha_val, seed_values)
        H_int_gpu = torch.tensor(H_int_all_np, device=device, dtype=torch.float64).contiguous()
        del H_int_all_np
        print(f"Hamiltonian precomputation for alpha = {alpha_val} finished in {time.time() - t_ham:.2f} s.")

        # Determine GPU batch size B and split into (M_hs_chunk) x (K_tau_chunk) <= B
        batch_size = select_batch_size(total_tasks_per_alpha, n_obs, device, use_fp32=use_fp32, max_batch_size=1024)
        if n_tau <= batch_size:
            tau_chunk_size = n_tau
            hs_chunk_size = max(1, batch_size // n_tau)
        else:
            tau_chunk_size = batch_size
            hs_chunk_size = 1

        print(
            f"[alpha={alpha_val}] Scheduling: {hs_chunk_size} (h, seed) pairs x {tau_chunk_size} tau_values = "
            f"{hs_chunk_size * tau_chunk_size} parallel GPU trajectories per batch "
            f"(only {total_hs} total eigh calls instead of {total_tasks_per_alpha})."
        )

        # Raw results tensor: shape (len(h_values), len(tau_values), n_realizations, 2)
        results_matrix = np.zeros((n_h, n_tau, n_realizations, 2), dtype=np.float64)

        eigh_time_total = 0.0
        gpu_time_total = 0.0
        cpu_time_total = 0.0
        completed_tasks = 0

        for hs_start in range(0, total_hs, hs_chunk_size):
            hs_chunk = hs_pairs[hs_start : hs_start + hs_chunk_size]
            M = len(hs_chunk)
            h_chunk_vals = [item[2] for item in hs_chunk]
            seed_chunk_indices = [item[1] for item in hs_chunk]

            # Step 1: Diagonalize this chunk of M (h, seed) Hamiltonians ONCE in exact FP64
            t_eigh = time.time()
            E_chunk, U_complex = diagonalize_hs_chunk_gpu(
                H_int_gpu=H_int_gpu,
                h_z_diag_gpu=h_z_diag_gpu,
                diag_idx_gpu=diag_idx_gpu,
                h_chunk_vals=h_chunk_vals,
                seed_chunk_indices=seed_chunk_indices,
                device=device,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_eigh = time.time() - t_eigh
            eigh_time_total += dt_eigh

            # Step 2: Sweep across tau_values reusing (E_chunk, U_complex)
            for tau_start in range(0, n_tau, tau_chunk_size):
                tau_end = min(tau_start + tau_chunk_size, n_tau)
                tau_chunk_vals = tau_values[tau_start:tau_end]
                K = len(tau_chunk_vals)

                t_gpu = time.time()
                X_train_batch, X_test_batch = extract_features_from_eigh_gpu(
                    E_chunk=E_chunk,
                    U_complex=U_complex,
                    tau_chunk_vals=tau_chunk_vals,
                    obs_interleaved_gpu=obs_interleaved_gpu,
                    rho_s_washout=rho_s_washout,
                    rho_s_train=rho_s_train,
                    rho_s_test=rho_s_test,
                    device=device,
                    use_fp32=use_fp32,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_gpu = time.time() - t_gpu
                gpu_time_total += dt_gpu

                # Step 3: Fit and evaluate LinearRegression on CPU via scikit-learn
                t_cpu = time.time()
                batch_scores = Parallel(n_jobs=n_cpus, prefer="threads")(
                    delayed(fit_and_evaluate_single_cpu)(X_train_batch[i], X_test_batch[i])
                    for i in range(M * K)
                )
                dt_cpu = time.time() - t_cpu
                cpu_time_total += dt_cpu

                for k in range(K):
                    tau_idx = tau_start + k
                    offset = k * M
                    for m, (h_idx, s_idx, _) in enumerate(hs_chunk):
                        c_lin, c_narma = batch_scores[offset + m]
                        results_matrix[h_idx, tau_idx, s_idx, 0] = c_lin
                        results_matrix[h_idx, tau_idx, s_idx, 1] = c_narma

                del X_train_batch, X_test_batch
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                completed_tasks += M * K
                print(
                    f"[alpha={alpha_val}] Progress: {completed_tasks}/{total_tasks_per_alpha} "
                    f"({100.0 * completed_tasks / total_tasks_per_alpha:.1f}%) | "
                    f"eigh: {dt_eigh:.2f}s | GPU evol: {dt_gpu:.2f}s | CPU sklearn: {dt_cpu:.2f}s"
                )

            del E_chunk, U_complex
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del H_int_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Separate tasks: shape (n_h, n_tau, n_realizations)
        matrix_LinMem = results_matrix[:, :, :, 0]
        matrix_NARMA = results_matrix[:, :, :, 1]

        # Compute statistics across realizations (axis=2) -> shape (n_h, n_tau)
        c_mean_LinMem = np.mean(matrix_LinMem, axis=2)
        c_std_LinMem = np.std(matrix_LinMem, axis=2)
        c_se_LinMem = np.std(matrix_LinMem, axis=2, ddof=ddof) / np.sqrt(n_realizations)

        c_mean_NARMA = np.mean(matrix_NARMA, axis=2)
        c_std_NARMA = np.std(matrix_NARMA, axis=2)
        c_se_NARMA = np.std(matrix_NARMA, axis=2, ddof=ddof) / np.sqrt(n_realizations)

        np.savez_compressed(
            output_file,
            n_realizations=n_realizations,
            h_values=h_values,
            tau_values=tau_values,
            axes_order="(h_values, tau_values)",
            # Raw 3D matrix outputs: (len(h_values), len(tau_values), n_realizations)
            c_raw_LinMem=matrix_LinMem,
            c_raw_NARMA=matrix_NARMA,
            # LinMem Metrics: (len(h_values), len(tau_values))
            c_mean_LinMem=c_mean_LinMem,
            c_std_LinMem=c_std_LinMem,
            c_se_LinMem=c_se_LinMem,
            # NARMA Metrics: (len(h_values), len(tau_values))
            c_mean_NARMA=c_mean_NARMA,
            c_std_NARMA=c_std_NARMA,
            c_se_NARMA=c_se_NARMA,
            # Metadata
            n_spins=N,
            J_val=J,
            alpha=alpha_val,
            model_type="long_range",
            evolution_precision=prec_suffix,
            model=MODEL_DESC,
        )
        print(f"Simulation complete for alpha = {alpha_val}. Final data saved to {output_file}.")
        print(f"--- Resource Usage Report (alpha = {alpha_val}, 2D h x tau, GPU {prec_suffix} + sklearn) ---")
        print(f"Total GPU eigh Time: {eigh_time_total:.2f} seconds")
        print(f"Total GPU Feature Extraction Time: {gpu_time_total:.2f} seconds")
        print(f"Total CPU sklearn Regression Time: {cpu_time_total:.2f} seconds")
        print(f"2D Scan for alpha = {alpha_val} Finished in {time.time() - alpha_start_time:.2f} seconds.")

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        f"\nAll alphas {alpha_list} complete! "
        f"Peak CPU RAM: {usage / 1024:.2f} MB | Total Wall Time: {time.time() - overall_start_time:.2f} s."
    )
