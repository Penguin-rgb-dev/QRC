# GPU-accelerated Mackey-Glass NMSE vs h scan for TFIM reservoirs:
#   - fully_connected : All-to-all TFIM (J_ij ~ U(-J/2, J/2))
#   - 1dnn            : 1D nearest-neighbor TFIM (J_i ~ U(-J/2, J/2))
#   - long_range      : Power-law long-range TFIM across multiple `alpha` values
#
# Target hardware: NVIDIA RTX 4000 Ada (20 GB VRAM) + Intel i9-14900K (24 physical cores)
#
# Architecture:
#   (1) Shared observables, H_Z diagonal, regularization noise, and open-loop input
#       density sequences are built ONCE and reused across all models / alpha values.
#   (2) Hamiltonian diagonalization & propagator construction V = exp(-i H tau) run
#       on GPU in exact float64 / complex128.
#   (3) Open-loop washout & training feature extraction run in parallel on GPU batched
#       across (h_val, seed) pairs. Supports mixed precision:
#         - USE_FP32_EVOLUTION = True  -> complex64/float32 evolution
#         - USE_FP32_EVOLUTION = False -> full complex128/float64 evolution
#   (4) Ridge(alpha=1e-4) model training runs on CPU in float64 using scikit-learn
#       (parallelized across physical CPU cores via joblib threads).
#   (5) Closed-loop (autonomous feedback) testing runs step-by-step for test_len steps:
#       at every step t, each reservoir in the batch receives its own previous clipped
#       prediction on GPU, evolves rho -> V (rho_s(s_t) \otimes Tr_1(rho)) V^H on GPU,
#       extracts observables on GPU, transfers features to CPU, predicts the next step
#       using the CPU-trained scikit-learn Ridge model, clips to [0, 1], and feeds the
#       prediction back into the next step. NMSE is evaluated on CPU.
#   (6) Saves one .npz file immediately after each model / alpha finishes (safe for
#       long sweeps; use --skip-existing to resume interrupted runs).
#
# Usage:
#   python Temporary/N_7/mg_nmse_vs_h_tfim_fully_connected_N_7_gpu.py
#   python Temporary/N_7/mg_nmse_vs_h_tfim_fully_connected_N_7_gpu.py --model fully_connected
#   python Temporary/N_7/mg_nmse_vs_h_tfim_fully_connected_N_7_gpu.py --model 1dnn
#   python Temporary/N_7/mg_nmse_vs_h_tfim_fully_connected_N_7_gpu.py --model long_range --alpha 0.5 1 2 5 10
#   python Temporary/N_7/mg_nmse_vs_h_tfim_fully_connected_N_7_gpu.py --model 1dnn long_range --alpha 1 2 --skip-existing
#   python Temporary/N_7/mg_nmse_vs_h_tfim_fully_connected_N_7_gpu.py --fp64
#   python Temporary/N_7/mg_nmse_vs_h_tfim_fully_connected_N_7_gpu.py --verify

import argparse
import os
import sys
import time
import resource
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge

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
    J_matrix,
    J_matrix_alpha,
    FullyConnected_TFIM,
    TFIM_1DNN,
)

# Avoid nested BLAS oversubscription when running sklearn across threads
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    from contextlib import nullcontext as threadpool_limits


# ---- 0. Default Compute Configuration ----
USE_FP32_EVOLUTION = True  # True: complex64 GPU evolution + float64 eigh/sklearn; False: full FP64
DEFAULT_PHYSICAL_CPUS = 22  # Optimal for i9-14900K (24 physical cores; avoids HT contention)


# ---- 1. Dataset Generation (Mackey-Glass, identical to CPU reference script) ----
rng_data = np.random.default_rng(seed=42)
discard, washout_len, train_len, test_len = 1000, 1000, 10000, 2000
sigma, tau_MG, total_mg_steps = 0.1, 17, (discard + washout_len + train_len + test_len) * 10
A = np.zeros(total_mg_steps)
A[0] = 1.2
delay_idx = int(tau_MG / sigma)

for i in range(total_mg_steps - 1):
    delayed_val = A[i - delay_idx] if i >= delay_idx else 1.2
    A[i + 1] = A[i] + sigma * ((0.2 * delayed_val) / (1.0 + delayed_val**10) - 0.1 * A[i])

# Subsample (every 10th point) and discard initial transient
A = A[10000:]
y = A[::10]

# Min-Max Normalization to [0, 1]
y = (y - np.min(y)) / (np.max(y) - np.min(y))

# Input/Target partitioning
s_washout_np = y[: washout_len - 1]
s_train_np = y[washout_len - 1 : washout_len + train_len - 1]
y_train = y[washout_len : washout_len + train_len]
y_target = y[washout_len + train_len : washout_len + train_len + test_len]
y_target_ms = float(np.mean(y_target**2))


# ---- 2. System Parameters & Default Sweep Configuration ----
N, J, tau = 7, 1, 10
DEFAULT_MODELS = ["fully_connected", "1dnn", "long_range"]  # Options: "fully_connected", "1dnn", "long_range"
DEFAULT_ALPHAS = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]  # Used for "long_range"
DEFAULT_H_VALUES = np.logspace(-2, 2, 41) * 0.5
DEFAULT_N_REALIZATIONS = 100

dims = 2**N
sub_dim = 2 ** (N - 1)
sigma_noise = 1e-5
RIDGE_ALPHA = 1e-4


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
    """Precomputes 2x2 real input density matrices rho_s(s_k) on GPU for open-loop steps."""
    # Compute sqrt in float64 first, then cast to rdtype for best rounding accuracy
    s_t64 = torch.tensor(s_seq, device=device, dtype=torch.float64)
    one_minus_s = 1.0 - s_t64
    off_diag = torch.sqrt(torch.clamp(s_t64 * one_minus_s, min=0.0))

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


def precompute_interaction_hamiltonians(num_sites, J_val, model_type, seed_values, alpha_val=None):
    """
    Builds seed-dependent interaction Hamiltonians H_int (with h = 0) once per seed
    for the requested model_type: 'fully_connected', '1dnn', or 'long_range'.
    """
    H_int_all = np.empty((len(seed_values), 1 << num_sites, 1 << num_sites), dtype=np.float64)
    for idx, seed in enumerate(seed_values):
        local_rng = np.random.default_rng(seed)
        if model_type == "fully_connected":
            J_ij = J_matrix(num_sites, K_min=-J_val / 2, K_max=J_val / 2, rng=local_rng)
            H_int_all[idx] = FullyConnected_TFIM(num_sites, J_ij, 0.0).toarray()
        elif model_type == "1dnn":
            J_ij = local_rng.uniform(-J_val / 2, J_val / 2, size=num_sites)
            H_int_all[idx] = TFIM_1DNN(num_sites, J_ij, 0.0).toarray()
        elif model_type == "long_range":
            if alpha_val is None:
                raise ValueError("alpha_val must be provided for model_type='long_range'.")
            J_ij = J_matrix_alpha(num_sites, -J_val / 2, J_val / 2, alpha_val, local_rng, use_kac=False)
            H_int_all[idx] = FullyConnected_TFIM(num_sites, J_ij, 0.0).toarray()
        else:
            raise ValueError(
                f"Unknown model_type '{model_type}'. Expected 'fully_connected', '1dnn', or 'long_range'."
            )

    if model_type == "fully_connected":
        model_desc = (
            "fully connected transverse field ising model; H = sum_ij J_ij X_i X_j + h sum_i Z_i; "
            "J_ij in U(-J_val/2,J_val/2)."
        )
    elif model_type == "1dnn":
        model_desc = (
            "1D nearest-neighbor transverse field ising model; H = sum_i J_i X_i X_{i+1} + h sum_i Z_i; "
            "J_ij in U(-J_val/2,J_val/2)."
        )
    else:
        model_desc = (
            "long-range transverse field ising model; H = sum_ij J_ij X_i X_j + h sum_i Z_i; "
            "J_ij = J_ij0/min(|i-j|, N-|i-j|)^alpha in U(-J_val/2,J_val/2)."
        )

    return H_int_all, model_desc


def select_batch_size(total_tasks, n_obs, device, use_fp32, max_batch_size=512, safety_factor=0.60):
    """Dynamically selects a safe GPU batch size based on free VRAM and train_len=10000."""
    if device.type != "cuda":
        return min(64, total_tasks)

    free_vram, total_vram = torch.cuda.mem_get_info(device)
    usable_vram = free_vram * safety_factor

    # Memory per (h, seed) task:
    # - Phase A (FP64 eigh + V construction): ~6 complex128-equivalent matrices
    # - Phase B (washout/train evolution + X_train buffer): ~6 complex matrices + train_len * n_obs
    bytes_eigh_peak = 6 * dims * dims * 16
    if use_fp32:
        bytes_evol_peak = 6 * dims * dims * 8 + train_len * n_obs * 4
    else:
        bytes_evol_peak = 6 * dims * dims * 16 + train_len * n_obs * 8
    bytes_per_task = max(bytes_eigh_peak, bytes_evol_peak)

    est_batch = max(1, int(usable_vram // bytes_per_task))
    batch_size = min(est_batch, max_batch_size, total_tasks)

    precision_tag = "FP32 (complex64) evol + FP64 eigh/sklearn" if use_fp32 else "Full FP64 (complex128)"
    print(
        f"[GPU] {torch.cuda.get_device_name(device)} | Mode: {precision_tag}\n"
        f"      Free VRAM: {free_vram / (1024**3):.2f} / {total_vram / (1024**3):.2f} GB | "
        f"Batch size: {batch_size} (~{batch_size * bytes_per_task / (1024**3):.2f} GB GPU peak, "
        f"~{batch_size * train_len * n_obs * 8 / (1024**3):.2f} GB CPU X_train)"
    )
    return batch_size


# ---- 3. GPU Phase A: Propagators, Washout & Training Feature Extraction ----
@torch.no_grad()
def run_washout_and_train_gpu(
    H_int_gpu,
    h_z_diag_gpu,
    diag_idx_gpu,
    obs_interleaved_gpu,
    rho_s_washout,
    rho_s_train,
    h_batch_vals,
    seed_batch_indices,
    tau_val,
    device,
    use_fp32=True,
):
    """
    For a batch of B pairs of (h_val, seed):
      1. Diagonalizes H in exact FP64 and constructs V = exp(-i H tau) on GPU.
      2. Runs open-loop washout and training feature extraction on GPU in
         complex64 (if use_fp32=True) or complex128 (if use_fp32=False).
      3. Returns X_train_np (float64 CPU array of shape (B, train_len, n_obs))
         together with `gpu_state` (holding V, V_dag, rho_batch at end of training,
         and reusable working buffers) for the subsequent closed-loop test phase.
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

    def step_shared_inplace(rho_s_t):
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
        step_shared_inplace(rho_s_washout[t])

    # 3.5 Training feature extraction (stored as (T, B, n_obs) for contiguous in-place GEMM)
    T_train = rho_s_train.shape[0]
    X_train_tbn = torch.empty((T_train, B, n_obs), device=device, dtype=rdtype)
    for t in range(T_train):
        step_shared_inplace(rho_s_train[t])
        torch.mm(rho_batch_real_flat, obs_interleaved_gpu, out=X_train_tbn[t])

    # Move training features to CPU float64 for scikit-learn Ridge and release GPU X_train buffer
    X_train_np = X_train_tbn.permute(1, 0, 2).contiguous().cpu().numpy().astype(np.float64, copy=False)
    del X_train_tbn

    gpu_state = {
        "V_batch": V_batch,
        "V_dag_batch": V_dag_batch,
        "rho_batch": rho_batch,
        "rho_reduced": rho_reduced,
        "rho_in": rho_in,
        "rho_in_5d": rho_in_5d,
        "rho_tmp": rho_tmp,
        "rho_batch_real_flat": rho_batch_real_flat,
    }
    return X_train_np, gpu_state


# ---- 4. CPU Phase B: scikit-learn Ridge Training ----
def fit_single_ridge_cpu(X_train_i):
    """Fits sklearn Ridge(alpha=1e-4) on CPU in float64 for one realization."""
    with threadpool_limits(limits=1):
        model = Ridge(alpha=RIDGE_ALPHA)
        model.fit(X_train_i, y_train)
    return model


def fit_ridge_batch_cpu(X_train_np, noise_matrix, n_cpus):
    """
    Normalizes X_train to [0, 1], adds global regularization noise in-place, and
    fits one scikit-learn Ridge(alpha=1e-4) model per realization on CPU.
    """
    X_train_np += 1.0
    X_train_np *= 0.5
    X_train_np += noise_matrix[np.newaxis, :, :]

    models = Parallel(n_jobs=n_cpus, prefer="threads")(
        delayed(fit_single_ridge_cpu)(X_train_np[i]) for i in range(X_train_np.shape[0])
    )
    return models


# ---- 5. GPU + CPU Phase C: Closed-Loop Feedback Testing & NMSE Evaluation ----
@torch.no_grad()
def run_closed_loop_test_gpu_cpu(
    gpu_state,
    models,
    obs_interleaved_gpu,
    y_init,
    device,
    use_fp32=True,
    use_sklearn_predict_calls=False,
):
    """
    Runs closed-loop autonomous prediction for `test_len` steps across a batch of B
    reservoirs simultaneously:
      - GPU: per-reservoir input injection rho_s(s_i) \otimes Tr_1(rho_i), unitary
             evolution V rho V^H, and observable extraction.
      - CPU: prediction from the fitted scikit-learn Ridge models, clipping to [0, 1],
             feedback to next step's input, and final NMSE computation.

    By default, CPU evaluation uses the exact linear readout learned by each
    scikit-learn Ridge model (x_i @ model.coef_ + model.intercept_) in float64 to
    avoid millions of per-sample sklearn validation-wrapper calls; set
    `use_sklearn_predict_calls=True` to invoke `model.predict(x.reshape(1, -1))`
    directly (used in `--verify` to confirm equivalence).
    """
    V_batch = gpu_state["V_batch"]
    V_dag_batch = gpu_state["V_dag_batch"]
    rho_batch = gpu_state["rho_batch"]
    rho_reduced = gpu_state["rho_reduced"]
    rho_in = gpu_state["rho_in"]
    rho_in_5d = gpu_state["rho_in_5d"]
    rho_tmp = gpu_state["rho_tmp"]
    rho_batch_real_flat = gpu_state["rho_batch_real_flat"]

    B = len(models)
    n_obs = obs_interleaved_gpu.shape[1]
    rdtype = torch.float32 if use_fp32 else torch.float64

    # Extract fitted sklearn Ridge parameters on CPU (float64)
    coefs_cpu = np.ascontiguousarray(np.vstack([m.coef_ for m in models]), dtype=np.float64)
    intercepts_cpu = np.ascontiguousarray(
        np.array([m.intercept_ for m in models], dtype=np.float64)
    )

    # Pre-allocate GPU step buffers (zero allocations inside feedback loop)
    x_step_gpu = torch.empty((B, n_obs), device=device, dtype=rdtype)
    rho_s_batch_64 = torch.empty((B, 2, 2), device=device, dtype=torch.float64)

    # CPU prediction history and initial feedback input (y_train[-1])
    y_pred_all = np.empty((B, test_len), dtype=np.float64)
    input_signal_np = np.full(B, float(y_init), dtype=np.float64)

    for t in range(test_len):
        # 5.1 GPU: build per-reservoir 2x2 input density matrices rho_s(s_i)
        s_t64 = torch.from_numpy(input_signal_np).to(device=device, dtype=torch.float64)
        one_minus_s = 1.0 - s_t64
        off_diag = torch.sqrt(torch.clamp(s_t64 * one_minus_s, min=0.0))

        rho_s_batch_64[:, 0, 0] = s_t64
        rho_s_batch_64[:, 0, 1] = off_diag
        rho_s_batch_64[:, 1, 0] = off_diag
        rho_s_batch_64[:, 1, 1] = one_minus_s
        rho_s_batch = rho_s_batch_64.to(rdtype)

        # 5.2 GPU: partial trace over spin 1 + per-reservoir Kronecker product
        torch.add(
            rho_batch[:, :sub_dim, :sub_dim],
            rho_batch[:, sub_dim:, sub_dim:],
            out=rho_reduced,
        )
        torch.mul(
            rho_s_batch.view(B, 2, 1, 2, 1),
            rho_reduced.unsqueeze(1).unsqueeze(3),
            out=rho_in_5d,
        )

        # 5.3 GPU: unitary evolution & observable feature extraction
        torch.bmm(V_batch, rho_in, out=rho_tmp)
        torch.bmm(rho_tmp, V_dag_batch, out=rho_batch)
        torch.mm(rho_batch_real_flat, obs_interleaved_gpu, out=x_step_gpu)

        # 5.4 CPU: normalize features to [0, 1], predict with sklearn Ridge, clip & feed back
        x_step_np = x_step_gpu.cpu().numpy().astype(np.float64, copy=False)
        x_step_np = (x_step_np + 1.0) * 0.5

        if use_sklearn_predict_calls:
            pred_np = np.array(
                [models[i].predict(x_step_np[i : i + 1])[0] for i in range(B)],
                dtype=np.float64,
            )
        else:
            pred_np = np.einsum("bi,bi->b", x_step_np, coefs_cpu) + intercepts_cpu

        np.clip(pred_np, 0.0, 1.0, out=pred_np)
        y_pred_all[:, t] = pred_np
        input_signal_np = pred_np

    # 5.5 CPU: evaluate NMSE = mean((y_target - y_pred)^2) / mean(y_target^2)
    nmse_batch = np.mean((y_target[np.newaxis, :] - y_pred_all) ** 2, axis=1) / y_target_ms

    del x_step_gpu, rho_s_batch_64
    gpu_state.clear()
    return nmse_batch, y_pred_all


# ---- 6. Built-in FP32 vs FP64 (and sklearn.predict) Verification ----
def verify_fp32_vs_fp64(
    H_int_gpu,
    h_z_diag_gpu,
    diag_idx_gpu,
    obs_interleaved_np,
    noise_matrix,
    device,
    n_cpus,
    run_label,
    test_h_values=(0.005, 0.05, 0.25, 1.0, 50.0),
    n_test_seeds=5,
):
    """
    Compares:
      1. FP64 (complex128) vs FP32 (complex64) GPU evolution with CPU sklearn Ridge.
      2. Direct `model.predict(x.reshape(1, -1))` vs vectorized CPU `coef_/intercept_`
         evaluation on seed=0 at t=0 to confirm exact numerical equivalence.
    """
    n_seeds = min(n_test_seeds, H_int_gpu.shape[0])
    print(
        f"\n=== Verifying [{run_label}] FP32 (complex64) vs FP64 (complex128) across "
        f"{len(test_h_values)} h_values x {n_seeds} seeds ==="
    )
    h_batch = [float(h) for h in test_h_values for _ in range(n_seeds)]
    seed_batch = [s_idx for _ in test_h_values for s_idx in range(n_seeds)]

    outputs = {}
    for mode_name, use_fp32 in [("FP64", False), ("FP32", True)]:
        rdtype = torch.float32 if use_fp32 else torch.float64
        obs_gpu = torch.tensor(obs_interleaved_np, device=device, dtype=rdtype).contiguous()
        rw = build_input_rho_sequence(s_washout_np, device, rdtype)
        rtr = build_input_rho_sequence(s_train_np, device, rdtype)

        t0 = time.time()
        X_tr, gpu_state = run_washout_and_train_gpu(
            H_int_gpu=H_int_gpu,
            h_z_diag_gpu=h_z_diag_gpu,
            diag_idx_gpu=diag_idx_gpu,
            obs_interleaved_gpu=obs_gpu,
            rho_s_washout=rw,
            rho_s_train=rtr,
            h_batch_vals=h_batch,
            seed_batch_indices=seed_batch,
            tau_val=tau,
            device=device,
            use_fp32=use_fp32,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train_gpu = time.time() - t0

        X_tr_raw_copy = X_tr.copy()
        models = fit_ridge_batch_cpu(X_tr, noise_matrix, n_cpus)

        t1 = time.time()
        nmse_batch, y_pred_all = run_closed_loop_test_gpu_cpu(
            gpu_state=gpu_state,
            models=models,
            obs_interleaved_gpu=obs_gpu,
            y_init=y_train[-1],
            device=device,
            use_fp32=use_fp32,
            use_sklearn_predict_calls=False,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_test_loop = time.time() - t1

        nmse_arr = nmse_batch.reshape(len(test_h_values), n_seeds)
        outputs[mode_name] = (nmse_arr, X_tr_raw_copy, y_pred_all, t_train_gpu, t_test_loop)

        del obs_gpu, rw, rtr, X_tr, models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Cross-check vectorized CPU evaluation against literal `model.predict` on seed=0 (FP64)
    obs_gpu_64 = torch.tensor(obs_interleaved_np, device=device, dtype=torch.float64).contiguous()
    rw_64 = build_input_rho_sequence(s_washout_np, device, torch.float64)
    rtr_64 = build_input_rho_sequence(s_train_np, device, torch.float64)
    h_chk = [float(h) for h in test_h_values]
    s_chk = [0 for _ in test_h_values]
    X_chk, state_chk = run_washout_and_train_gpu(
        H_int_gpu, h_z_diag_gpu, diag_idx_gpu, obs_gpu_64, rw_64, rtr_64,
        h_chk, s_chk, tau, device, use_fp32=False,
    )
    models_chk = fit_ridge_batch_cpu(X_chk, noise_matrix, n_cpus)
    _, y_pred_literal = run_closed_loop_test_gpu_cpu(
        state_chk, models_chk, obs_gpu_64, y_train[-1], device,
        use_fp32=False, use_sklearn_predict_calls=True,
    )
    y_pred_vec_seed0 = outputs["FP64"][2][0::n_seeds]
    del obs_gpu_64, rw_64, rtr_64, X_chk, models_chk
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n64, x64, _, t_tr64, t_te64 = outputs["FP64"]
    n32, x32, _, t_tr32, t_te32 = outputs["FP32"]
    tot64, tot32 = t_tr64 + t_te64, t_tr32 + t_te32
    print(
        f"Batch GPU+feedback time ({len(h_batch)} runs): "
        f"FP64 = {tot64:.2f}s (train {t_tr64:.2f}s + test {t_te64:.2f}s) | "
        f"FP32 = {tot32:.2f}s (train {t_tr32:.2f}s + test {t_te32:.2f}s) | "
        f"speedup: {tot64 / max(tot32, 1e-6):.1f}x"
    )
    print(
        f"Max |y_pred_vec(t=0) - y_pred_literal(t=0)| on seed=0 (FP64): "
        f"{np.max(np.abs(y_pred_vec_seed0[:, 0] - y_pred_literal[:, 0])):.3e}"
    )
    print("Note: Mackey-Glass is chaotic; individual trajectories can separate after the Lyapunov horizon.")
    print(
        f"{'h':>8s} | {'NMSE FP64':>11s} {'NMSE FP32':>11s} {'|diff|':>10s} | {'max|dX_tr|':>10s}"
    )
    print("-" * 62)
    for idx, h_val in enumerate(test_h_values):
        m64, m32 = n64[idx].mean(), n32[idx].mean()
        dx = np.max(
            np.abs(
                x64[idx * n_seeds : (idx + 1) * n_seeds]
                - x32[idx * n_seeds : (idx + 1) * n_seeds]
            )
        )
        print(f"{h_val:8.4f} | {m64:11.6f} {m32:11.6f} {abs(m64 - m32):10.2e} | {dx:10.2e}")
    print("=" * 62 + "\n")


def build_run_plan(selected_models, alpha_list):
    """
    Expands requested model names and alpha_list into an ordered list of
    (model_type, alpha_val, model_label) tuples.
    """
    if "all" in selected_models:
        ordered_models = ["fully_connected", "1dnn", "long_range"]
    else:
        ordered_models = []
        for m in selected_models:
            if m not in ordered_models:
                ordered_models.append(m)

    run_plan = []
    for m in ordered_models:
        if m == "long_range":
            for a in alpha_list:
                run_plan.append(("long_range", float(a), f"long_range_alpha_{float(a)}"))
        else:
            run_plan.append((m, None, m))
    return run_plan


# ---- 7. MAIN EXECUTION ----
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "GPU-accelerated Mackey-Glass NMSE vs h scan for TFIM models "
            "(fully_connected, 1dnn, long_range with multiple alphas) with CPU scikit-learn Ridge."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        nargs="+",
        choices=["fully_connected", "1dnn", "long_range", "all"],
        default=DEFAULT_MODELS,
        help=(
            "One or more TFIM models to run (default: "
            f"{' '.join(DEFAULT_MODELS)}). Use 'all' for all three."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        nargs="+",
        default=DEFAULT_ALPHAS,
        help=f"One or more power-law exponents alpha for long_range TFIM (default: {DEFAULT_ALPHAS}).",
    )
    parser.add_argument(
        "--n-realizations",
        type=int,
        default=DEFAULT_N_REALIZATIONS,
        help=f"Number of disorder realizations/seeds per h value (default: {DEFAULT_N_REALIZATIONS}).",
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
        help=f"Number of CPU threads for sklearn Ridge training (default: SLURM_CPUS_PER_TASK or {DEFAULT_PHYSICAL_CPUS}).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip any model/alpha whose output .npz file already exists.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run a quick FP32 vs FP64 accuracy & speedup verification for the selected model(s) and exit.",
    )
    args = parser.parse_args()

    use_fp32 = USE_FP32_EVOLUTION and (not args.fp64)
    overall_start_time = time.time()

    print(f"Dataset normalized. y_min = {np.min(y):.4f}, y_max = {np.max(y):.4f}")

    # Keep IEEE FP32 precision (disable 10-bit TF32 truncation on Ada/Ampere Tensor Cores)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device for reservoir dynamics: {device}")

    h_values = DEFAULT_H_VALUES
    n_realizations = args.n_realizations
    seed_values = list(range(n_realizations))
    alpha_list = [float(a) for a in args.alpha]
    run_plan = build_run_plan(args.model, alpha_list)

    # Cap default CPU threads to physical cores (22 on i9-14900K) unless overridden
    if args.n_cpus is not None:
        n_cpus = max(1, args.n_cpus)
    elif os.environ.get("SLURM_CPUS_PER_TASK"):
        n_cpus = int(os.environ["SLURM_CPUS_PER_TASK"])
    else:
        n_cpus = min(DEFAULT_PHYSICAL_CPUS, os.cpu_count() or 1)

    print(
        f"Running Mackey-Glass NMSE sweep (N = {N}, tau = {tau}) | "
        f"{len(run_plan)} configuration(s): {[lbl for _, _, lbl in run_plan]}\n"
        f"Grid per config: {len(h_values)} h_values x {n_realizations} seeds = {len(h_values) * n_realizations} runs | "
        f"CPU threads for sklearn: {n_cpus}"
    )

    # Precompute shared observables, regularization noise, and H_Z diagonal ONCE
    t0 = time.time()
    obs_interleaved_np = build_interleaved_obs_matrix(N)
    n_obs = obs_interleaved_np.shape[1]
    NOISE = rng_data.uniform(-sigma_noise, sigma_noise, [len(s_train_np), n_obs])

    h_z_diag_np = build_hz_diagonal(N)
    h_z_diag_gpu = torch.tensor(h_z_diag_np, device=device, dtype=torch.float64).contiguous()
    diag_idx_gpu = torch.arange(dims, device=device, dtype=torch.long)

    if args.verify:
        for model_type, alpha_val, model_label in run_plan:
            H_int_all_np, _ = precompute_interaction_hamiltonians(
                N, J, model_type, seed_values[:5], alpha_val=alpha_val
            )
            H_int_gpu = torch.tensor(H_int_all_np, device=device, dtype=torch.float64).contiguous()
            del H_int_all_np
            verify_fp32_vs_fp64(
                H_int_gpu=H_int_gpu,
                h_z_diag_gpu=h_z_diag_gpu,
                diag_idx_gpu=diag_idx_gpu,
                obs_interleaved_np=obs_interleaved_np,
                noise_matrix=NOISE,
                device=device,
                n_cpus=n_cpus,
                run_label=model_label,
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
    print(f"Shared observable, noise & input setup finished in {time.time() - t0:.2f} s.")

    # Flatten all (h_idx, seed_idx) tasks so GPU batches span across both seeds AND h_values
    tasks = [
        (h_idx, s_idx, float(h_val))
        for h_idx, h_val in enumerate(h_values)
        for s_idx in range(n_realizations)
    ]
    total_tasks = len(tasks)

    output_dir = "Data/mg/nmse"
    os.makedirs(output_dir, exist_ok=True)
    prec_suffix = "fp32" if use_fp32 else "fp64"
    ddof = 1 if n_realizations > 1 else 0

    for run_idx, (model_type, alpha_val, model_label) in enumerate(run_plan, start=1):
        output_file = os.path.join(output_dir, f"mg_nmse_vs_h_tfim_{model_label}_N_{N}_gpu_{prec_suffix}.npz")

        if args.skip_existing and os.path.exists(output_file):
            print(f"\n[{run_idx}/{len(run_plan)}] Skipping {model_label} (already exists: {output_file})")
            continue

        run_start_time = time.time()
        print(f"\n================ [{run_idx}/{len(run_plan)}] Starting MG NMSE scan for {model_label} ================")

        t_ham = time.time()
        H_int_all_np, model_desc = precompute_interaction_hamiltonians(
            N, J, model_type, seed_values, alpha_val=alpha_val
        )
        H_int_gpu = torch.tensor(H_int_all_np, device=device, dtype=torch.float64).contiguous()
        del H_int_all_np
        print(f"[{model_label}] Hamiltonian precomputation finished in {time.time() - t_ham:.2f} s.")

        batch_size = select_batch_size(total_tasks, n_obs, device, use_fp32=use_fp32, max_batch_size=512)
        results_matrix = np.zeros((len(h_values), n_realizations), dtype=np.float64)

        gpu_train_time_total = 0.0
        cpu_fit_time_total = 0.0
        closed_loop_time_total = 0.0

        for b_start in range(0, total_tasks, batch_size):
            batch = tasks[b_start : b_start + batch_size]
            h_batch_vals = [item[2] for item in batch]
            seed_batch_indices = [item[1] for item in batch]

            # Step 1: GPU open-loop washout + training feature extraction
            t_tr = time.time()
            X_train_batch, gpu_state = run_washout_and_train_gpu(
                H_int_gpu=H_int_gpu,
                h_z_diag_gpu=h_z_diag_gpu,
                diag_idx_gpu=diag_idx_gpu,
                obs_interleaved_gpu=obs_interleaved_gpu,
                rho_s_washout=rho_s_washout,
                rho_s_train=rho_s_train,
                h_batch_vals=h_batch_vals,
                seed_batch_indices=seed_batch_indices,
                tau_val=tau,
                device=device,
                use_fp32=use_fp32,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_tr = time.time() - t_tr
            gpu_train_time_total += dt_tr

            # Step 2: CPU scikit-learn Ridge(alpha=1e-4) training
            t_fit = time.time()
            models = fit_ridge_batch_cpu(X_train_batch, NOISE, n_cpus)
            dt_fit = time.time() - t_fit
            cpu_fit_time_total += dt_fit
            del X_train_batch

            # Step 3: Closed-loop autonomous testing (GPU evolution/readout + CPU prediction & NMSE)
            t_cl = time.time()
            nmse_batch, _ = run_closed_loop_test_gpu_cpu(
                gpu_state=gpu_state,
                models=models,
                obs_interleaved_gpu=obs_interleaved_gpu,
                y_init=y_train[-1],
                device=device,
                use_fp32=use_fp32,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_cl = time.time() - t_cl
            closed_loop_time_total += dt_cl

            for (h_idx, s_idx, h_val), nmse_val in zip(batch, nmse_batch):
                results_matrix[h_idx, s_idx] = nmse_val
                if s_idx == 0:
                    print(f"[{model_label}] h = {h_val:.4f}, seed = {s_idx}, NMSE = {nmse_val:.6f}", flush=True)

            del models, gpu_state
            if device.type == "cuda":
                torch.cuda.empty_cache()

            done = b_start + len(batch)
            print(
                f"[{model_label}] Progress: {done}/{total_tasks} ({100.0 * done / total_tasks:.1f}%) | "
                f"GPU train: {dt_tr:.2f}s | CPU Ridge fit: {dt_fit:.2f}s | Closed-loop test: {dt_cl:.2f}s",
                flush=True,
            )

        del H_int_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

        mean = np.mean(results_matrix, axis=1)
        std = np.std(results_matrix, axis=1)
        se = np.std(results_matrix, axis=1, ddof=ddof) / np.sqrt(n_realizations)

        save_kwargs = dict(
            h_values=h_values,
            raw_data=results_matrix,
            mean=mean,
            std=std,
            se=se,
            # Metadata
            n_spins=N,
            J_val=J,
            tau_val=tau,
            n_realizations=n_realizations,
            model_type=model_type,
            evolution_precision=prec_suffix,
            model=model_desc,
        )
        if model_type == "long_range":
            save_kwargs["alpha"] = alpha_val

        np.savez_compressed(output_file, **save_kwargs)
        print(f"Simulation complete for {model_label}. Final data saved to {output_file}.")
        print(f"--- Resource Usage Report ({model_label}, GPU {prec_suffix} + sklearn) ---")
        print(f"Total GPU Washout+Train Time: {gpu_train_time_total:.2f} seconds")
        print(f"Total CPU sklearn Ridge Fit Time: {cpu_fit_time_total:.2f} seconds")
        print(f"Total Closed-Loop Test Time (GPU evol + CPU pred): {closed_loop_time_total:.2f} seconds")
        print(f"Scan for {model_label} Finished in {time.time() - run_start_time:.2f} seconds.")

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        f"\nAll {len(run_plan)} configuration(s) complete! "
        f"Peak CPU RAM: {usage / 1024:.2f} MB | Total Wall Time: {time.time() - overall_start_time:.2f} s."
    )
