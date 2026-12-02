# TFQ V2 Calibration Pipeline, Global MoE Knapsack & Multi-Vendor GPU Build Guide

This guide documents the **TFQ V2** calibrated quantization pipeline (sequential per-expert Hessian-LDLQ-H, Stage-2 post-quantization `H_down` propagation, exact Hessian scale & `su` polish, exact 65,536-state Viterbi, and cross-layer global MoE knapsack allocation) along with building and running TFQ converters across **Apple Silicon (Metal)**, **NVIDIA (CUDA)**, and **AMD (ROCm/HIP — MI300X / CDNA / RDNA)**.

All three GPU backends emit the exact same open **TFQ v5** wire format (`pw_v5_tables.bin` + `*.tffp5`; see [`FORMAT.md`](../FORMAT.md)) with deterministic IEEE-754 encoder settings (`-fno-fast-math`, `-ffp-contract=off`, `--fmad=false`) and zero runtime decode overhead from calibration or polish.

---

## 1. TFQ V2 Calibration Architecture

### 1.1 Per-Expert Hessian-LDLQ-H (`--hessian-dir`)

Given an input weight matrix $W \in \mathbb{R}^{R \times C}$ (padded to multiples of `128`) and an activation second-moment matrix $H = \frac{1}{N} X^T X \in \mathbb{R}^{C \times C}$ stored in a `tfq_hessian_v1` safetensors directory or file:

1. **Hessian Key Resolution:**
   - **Dense models (`tfq5-convert*`):** Matches `<name>.weight`, `<name>`, or shared `<prefix>.gate_up` / `<prefix>.w13` for `gate_proj` and `up_proj`.
   - **MoE models (`tfq5-moe-convert*`):** Resolves per-expert keys in priority order:
     - `L{ll}.e{eee}.{gate|up|down}` → `e{eee}.{gate|up|down}`
     - For `gate`/`up`: `L{ll}.e{eee}.gate_up` → `e{eee}.gate_up` → `L{ll}.e{eee}.w13` → `e{eee}.w13`
     - For `down`: `L{ll}.e{eee}.w2` → `e{eee}.w2`
     - Layer-level fallbacks: `L{ll}.layer.{gate_up|down}` → `layer.{gate_up|down}` → `L{ll}.{gate_up|down}`
     - Shared experts: `L{ll}.shared.{gate|up|down}` → `shared.{gate|up|down}` → `L{ll}.shared.gate_up`
   - Fast-path `F32` and `F64` safetensors loading directly populates padded `[pad_C, pad_C]` matrices with `1e-4` diagonal stabilization on padded columns.
2. **Equilibration (`--eq none | signs | sinkhorn | heq`):**
   - `signs` (default): deterministic `±1` Rademacher signs on `su[C]` and `sv[R]`.
   - `sinkhorn`: 4-step deterministic row/column RMS equilibration (`fp64 → fp16`).
   - `heq` (`tfq5-moe-convert*`): Cauchy–Schwarz Hessian-optimal equilibration minimizing $\bigl(\sum_c \|W_{:,c}\|_2^2 / s_{u,c}^2\bigr)\bigl(\sum_c H_{cc} s_{u,c}^2\bigr)$ via $s_{u,c} \propto (\|W_{:,c}\|_2^2 / H_{cc})^{1/4}$ normalized per 128-column block and $s_{v,r} \propto (\sum_c W_{rc}^2 H_{cc})^{1/2}$ normalized per 128-row block.
3. **Rotated Hessian & Damped Cholesky (`prepare_rotated_hessian`):**
   - Forms the symmetrized rotated Hessian $H_{\text{rot}} = H_{128}\operatorname{diag}(s_u)\,H\,\operatorname{diag}(s_u)\,H_{128}^T$ using row-vectorized orthonormal `FWHT-128`.
   - Applies diagonal damping $\lambda = \max(\text{damp} \cdot \operatorname{tr}(H_{\text{rot}})/C,\; 10^{-6})$ (`--damp 0.01` default, with automatic escalation multipliers `{1, 10, 100}` if needed) and computes lower-triangular $C_{\text{chol}}$ such that $H_{\text{rot}} + \lambda I = C_{\text{chol}} C_{\text{chol}}^T$.
   - Extracts normalized per-16-column positive weights `h_col[c]` (clamped to `[0.05, 20.0]`) passed into the Viterbi trellis encoder so high-curvature columns receive proportionally higher distortion weight.
4. **Block-16 Backward LDLQ Feedback + Global-Hessian Scale Refit:**
   - Processes `128`-column super-blocks right-to-left (`bc = n_bc - 1 .. 0`), and `16`-column strips right-to-left inside each super-block.
   - Before quantizing strip `[c0 : c0 + 16)`, computes exact backward error compensation $E[:, c_0 + 16 : C] \cdot G$ where $G = C_{\text{chol}}[c_0+16:C,\, c_0:c_0+16] \cdot C_{\text{chol}}[c_0:c_0+16,\, c_0:c_0+16]^{-1}$.
   - For 3-projection MoEs (`gate` + `up` sharing `H_gu` under `--eq signs`), the converter automatically uses the **fused `gate+up` LDLQ-H path** (`quantize_gu_pair_ldlq`), sharing a single `C_chol` factorization and batching both matrices into one GPU Viterbi launch (2× GPU occupancy).
   - After quantizing all 8 strips of column super-block `bc`, refits every `128×128` block scale $S_{\text{blk}}$ via closed-form global-Hessian least squares holding already-quantized error $E[:, >bc]$ fixed (`ldlq_refit_block_scales_H_f32`).

---

### 1.2 Stage-2 Post-Quantization `H_down` Propagation (`--stage gu` → `--stage down --merge-gu`)

In gated MLPs and MoEs ($y = W_{\text{down}}\bigl(\sigma(W_{\text{gate}} x) \odot (W_{\text{up}} x)\bigr)$), quantizing `gate` and `up` perturbs the intermediate activation distribution entering `down_proj`. Quantizing `down_proj` against unquantized calibration Hessians misses this covariate shift.

TFQ V2 solves this cleanly via a **2-stage per-layer sequential workflow**:

1. **Stage 1 (`--stage gu`):** Quantize `gate` and `up` for layer `L` using the incoming hidden-state Hessians `H_gu` (collected from the already-quantized prefix layers `0 .. L - 1`), writing an intermediate shard `moe_L{ll}_gu.tffp5`:
   ```bash
   ./build/tfq5-moe-convert-hip \
     --model /path/to/model \
     --out /path/to/out \
     --layers 0 0 \
     --stage gu \
     --rate-plan /path/to/rate_plan.json \
     --hessian-dir /path/to/hessians_L00_gu \
     --eq signs --quality exact --polish --polish-su --threads 8
   ```
2. **Stage-2 Activation Propagation (`H_down`):** Load the quantized `moe_L00_gu.tffp5` weights into the calibration runner, propagate calibration batches through quantized `gate`/`up` + gating nonlinearity, and accumulate exact post-quantization second-moment matrices `H_down` (`L00.e{eee}.down`) for every expert.
3. **Stage 2 (`--stage down --merge-gu`):** Quantize `down` against the post-quantization `H_down` Hessians and atomically merge Stage-1 `gate`/`up` tensors (plus optional `shared.*`) into the final `moe_L00.tffp5` shard:
   ```bash
   ./build/tfq5-moe-convert-hip \
     --model /path/to/model \
     --out /path/to/out \
     --layers 0 0 \
     --stage down \
     --merge-gu /path/to/out/moe_L00_gu.tffp5 \
     --rate-plan /path/to/rate_plan.json \
     --hessian-dir /path/to/hessians_L00_down \
     --eq signs --quality exact --polish --polish-su --threads 8
   ```
4. **Sequential Layer Propagation:** Advance calibration activations through the completed quantized layer `L` to produce exact input Hessians for layer `L + 1`, repeating across all layers.

---

### 1.3 Post-Quantization Coordinate-Descent Scale & Exact Hessian `su` Polish (`--polish --polish-su`)

With the discrete trellis symbols frozen, TFQ V2 refines the continuous `fp16` scale parameters in original weight space to minimize exact Hessian error $\operatorname{tr}\!\bigl((W - \hat{W}) H (W - \hat{W})^T\bigr)$:

1. **2-Step Coordinate-Descent Scale Polish (`--polish`, default ON with `--hessian-dir`, `--eq sinkhorn`, or `--eq heq`):**
   - **Step A (`S_blk`):** Closed-form Hessian least-squares refit of each `128×128` block scale `S_blk[br, bc]`, rounded to `fp16` and accepted only if the exact `fp64` quadratic objective strictly decreases (`-2*ds*num_delta + ds^2*den < 0`).
   - **Step B (`sv`):** When `FLAG_HAS_SV` is set, exact closed-form Hessian least-squares refit of each row scale `sv[r]` (preserving sign, clamping step ratio to `[0.25, 4.0]` around initial `sv`, rounded to `fp16` with strict `fp64` monotonicity check).
2. **Exact Global-Hessian Input-Channel `su` Polish (`--polish-su`):**
   - Expressing the pre-`su` reconstructed matrix as $M_{rc} = s_{v,r}\, S_{\text{blk}}(\lfloor r/128 \rfloor, \lfloor c/128 \rfloor)\, U_{rc}$, the objective is an exact quadratic in $s_u \in \mathbb{R}^C$:
     $$\min_{s_u} \; \operatorname{tr}(W H W^T) - 2 b^T s_u + s_u^T \bigl((M^T M) \odot H\bigr) s_u, \qquad b_c = \sum_r M_{rc} (WH)_{rc}$$
   - Solves the Levenberg–Marquardt damped system $(A + \lambda I)\,s_u^* = b + \lambda s_{u,\text{old}}$ via `fp64` Cholesky (`dpotrf` / `dpotrs`, GPU-offloaded on ROCm via `rocSOLVER`), evaluates candidate step sizes `{1.0, 0.5, 0.25}` after `fp16` rounding with strict monotonicity guards, and runs a final `S_blk`/`sv` sweep.
   - Because `S_blk`, `su`, and `sv` are already native fields of `TFP5` v5, `--polish --polish-su` adds **zero runtime inference overhead**.

---

### 1.4 Exact 65,536-State Viterbi vs Fast Beam-1024 (`--quality exact | fast`)

Each `16×16` tile is encoded independently over 256 stream steps (`p = 0 .. 255`) starting from `SEED_INIT = 0x5A5A` against the canonical 2,048-entry `PWV5` table (`lut_fp16[(state * 0x61C88647u) >> 21]`):

- **`--quality exact` (recommended for V2 calibrated runs):**
  - Exploits the 16-bit shift-register structure to compress the dynamic programming frontier from `65,536` states to `R_n = 65536 >> k_n` entries (`4,096` states for `4.0–5.0 bpw`, `8,192` for `3.0–3.5 bpw`, `16,384` for `2.0–2.5 bpw`), fitting directly in on-chip shared memory / LDS / threadgroup SRAM.
  - CUDA and ROCm/HIP kernels (`src/converters/tfq/tfq5_conv_kernels.cuh`) precompute the per-step `s_cost[2048] = wp * (xp - lut[i])^2` table in LDS/SMEM and use a **4-way `rn`-unrolled additive Weyl hash** (zero `uint32_t` multiplies in the inner loop), branchless updates, and coalesced `uint2`/`uchar4` writes — while staying **100% bit-identical** to Apple Silicon Metal (`convert.metal`).
- **`--quality fast`:** Deterministic top-1024 beam search for rapid data-free prototyping when conversion speed is prioritized over final dB SNR.

---

## 2. Global Cross-Layer + Per-Expert Hessian-Weighted Knapsack (`--mode global-moe`)

Uniform bit widths waste bits on low-sensitivity middle layers and cold MoE experts. `tools/tfq5_knapsack.py --mode global-moe` solves an **exact Multiple-Choice Knapsack Problem (MCKP)** jointly across all layers, experts, and projections (`gate`, `up`, `down`) over TFQ's 8-point `0.5 bpw` ladder (`1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0 bpw`).

### 2.1 Sensitivity Statistics Input Format (JSONL or JSON)

Provide one JSON object per line (`.jsonl`) or a JSON array / `{"records": [...]}` / `{"experts": [...]}` containing per-projection Hessian trace and Frobenius weight energy:

```jsonl
{"layer": 0, "expert": 0, "proj": "gate", "R": 1536, "C": 4096, "hessian_trace": 412.8, "weight_frob_sq": 19.4}
{"layer": 0, "expert": 0, "proj": "up",   "R": 1536, "C": 4096, "hessian_trace": 412.8, "weight_frob_sq": 18.9}
{"layer": 0, "expert": 0, "proj": "down", "R": 4096, "C": 1536, "hessian_trace": 286.5, "weight_frob_sq": 22.1}
```

Supported sensitivity fields (in priority order):
1. `sensitivity` / `h_weighted_energy` (e.g., exact $\operatorname{tr}(W H W^T) = \sum_{r,c} H_{cc} W_{rc}^2$).
2. `hessian_trace` + `weight_frob_sq` → computes $\frac{\operatorname{tr}(H)}{C} \|W\|_F^2$.
3. `hessian_mean_diag` + `weight_frob_sq` → computes $\overline{\operatorname{diag}(H)} \cdot \|W\|_F^2$.
4. Optional `distortion_by_rate` (`{"1.5": ..., "2.0": ..., ...}`) for direct empirical rate-distortion curves, `routing_prob` (activated via `--use-routing-prob` when Hessians are conditionally normalized per routed token), and per-entry `min_bits` / `max_bits`.

### 2.2 Solver & CLI Usage

`--solver auto` uses vectorized exact 0-1 MCKP dynamic programming (GCD-compressed byte steps) for moderate state spaces and exact lower-convex-hull Lagrangian marginal-utility optimization ($\max -\Delta(\text{H-weighted distortion}) / \Delta(\text{bytes})$) for massive 100k-expert models (provably identical to DP on equal-size convex curves):

```bash
# Allocate exact 2.50 bpw across all layers & experts (1.5..4.5 bpw, boosting down by +0.5 bpw)
python3 tools/tfq5_knapsack.py \
  --mode global-moe \
  --stats /path/to/moe_sensitivity.jsonl \
  --target-bpw 2.5 \
  --min-bits 1.5 --max-bits 4.5 \
  --down-boost \
  --out /path/to/rate_plan.json

# Or allocate directly to an exact total GiB budget (including scales, su/sv, headers & 16 KiB alignment)
python3 tools/tfq5_knapsack.py \
  --mode global-moe \
  --stats /path/to/moe_sensitivity.jsonl \
  --target-gib 185.0 \
  --allowed-bits 1.5,2.0,2.5,3.0,3.5,4.0,4.5 \
  --normalize-layers jensen \
  --down-boost \
  --out /path/to/rate_plan_185g.json

# Verify allocator self-test
python3 tools/tfq5_knapsack.py --self-test
```

The emitted `tfq5-rate-plan-v1` JSON uses layer-scoped keys (`"L00.e000.down"`, etc.) consumed directly by `load_rate_plan_json()` in `tfq5-moe-convert`, `tfq5-moe-convert-cuda`, and `tfq5-moe-convert-hip` with zero cross-layer key shadowing.

---

## 3. Building & Running Across Apple Metal, NVIDIA CUDA & AMD ROCm

### 3.1 Apple Silicon (Metal + Accelerate AMX BLAS/LAPACK)

Requirements: macOS with Xcode Command Line Tools (`clang++`, `xcrun metal`, `xcrun metallib`). Apple Accelerate (`cblas_*`, `dpotrf_`, `dpotrs_`) is linked automatically via `-DTFQ5_USE_ACCELERATE -DACCELERATE_NEW_LAPACK -framework Accelerate`.

```bash
make tools tfq5

# Dense calibrated conversion (per-128-row-block mixed + scale polish)
./build/tfq5-convert \
  --input /path/to/model \
  --output /path/to/out \
  --target-bpw 2.5 --mixed-rowblk \
  --hessian-dir /path/to/hessians \
  --eq sinkhorn --quality exact --polish

# MoE calibrated conversion with global knapsack rate plan
./build/tfq5-moe-convert \
  --model /path/to/model \
  --out /path/to/out \
  --rate-plan /path/to/rate_plan.json \
  --hessian-dir /path/to/hessians \
  --eq signs --quality exact --polish --polish-su --threads 8
```

### 3.2 NVIDIA GPUs (CUDA `sm_80+` + Optional OpenBLAS/LAPACK)

Requirements: CUDA Toolkit (`nvcc` 12+/13+) and `g++`. Pass `USE_CBLAS=1` (with OpenBLAS + LAPACK installed) to accelerate host LDLQ GEMMs and Cholesky solves during calibrated runs.

```bash
# Build dense + MoE CUDA converters (set CUDA_ARCH=sm_80|sm_89|sm_90|sm_100|sm_120|sm_121)
make tools tfq5-convert-cuda tfq5-moe-convert-cuda CUDA_ARCH=sm_90 USE_CBLAS=1

./build/tfq5-moe-convert-cuda \
  --model /path/to/model \
  --out /path/to/out \
  --rate-plan /path/to/rate_plan.json \
  --hessian-dir /path/to/hessians \
  --eq signs --quality exact --polish --polish-su --threads 8
```

### 3.3 AMD ROCm / HIP (MI300X `gfx942` + `rocBLAS` / `rocSOLVER` GPU Offload)

Requirements: ROCm 6.x+ (`hipcc`, `rocblas`, `rocsolver`) plus `openblas` / `lapack` (`libopenblas-dev`, `liblapack-dev`) for small-matrix CPU fallbacks.

**Makefile targets & flags:**
- `HIP_ARCH` defaults to `gfx942` (AMD Instinct MI300X, CDNA3); override for CDNA2 (`HIP_ARCH=gfx90a`) or RDNA3/4 (`HIP_ARCH=gfx1100` / `HIP_ARCH=gfx1200`).
- `HIP_USE_CBLAS=1` and `HIP_USE_ROCBLAS=1` default **ON** for HIP builds (`-DTFQ5_USE_CBLAS -DTFQ5_USE_ROCBLAS -lopenblas -llapack -lrocblas -lrocsolver`). Set `HIP_USE_ROCBLAS=0` to compile against CPU OpenBLAS/LAPACK only.

```bash
# Build tools + tfq5-convert-hip + tfq5-moe-convert-hip (default gfx942 + rocBLAS/rocSOLVER)
make hip HIP_ARCH=gfx942

# Or build just the MoE HIP converter
make tfq5-moe-convert-hip HIP_ARCH=gfx942

# Run multi-threaded calibrated MoE conversion on AMD Instinct MI300X
./build/tfq5-moe-convert-hip \
  --model /path/to/model \
  --out /path/to/out \
  --layers 0 47 \
  --rate-plan /path/to/rate_plan.json \
  --hessian-dir /path/to/hessians \
  --eq signs --quality exact --polish --polish-su --threads 8

# Validate every emitted shard (16 KiB alignment, metadata bounds, per-tensor XXH64)
./build/tfq3-inspect -v /path/to/out
```

#### How `rocBLAS` / `rocSOLVER` Offload Works (`src/converters/tfq/tfq5_rocblas.hpp`)

During Hessian LDLQ-H and `--polish --polish-su`, large matrix multiplications and `fp64` Cholesky solves dominate CPU time if left on the host. `tfq5_rocblas.hpp` transparently accelerates `tfq5_blas::*` calls while keeping results mathematically equivalent to CPU BLAS/LAPACK:

- **Thread-local HIP streams & handles:** Every `--threads N` worker lazily initializes its own `hipStream_t`, `rocblas_handle`, and grow-only device scratch buffers (`d_A`, `d_B`, `d_C`, `d_info`), avoiding cross-thread lock contention during GEMM/Cholesky execution.
- **RAII pinned `H_raw_f32` device cache (`ScopedGpuPinF32`):** Uploads the `[C, C]` FP32 Hessian shadow once per expert (or shared across fused `gate+up`), allowing all subsequent row-block polish `SGEMM` calls on slices of `H_raw_f32` to execute with zero repeated host-to-device copies.
- **Automatic size thresholds:**
  - `sgemm_rm`: GPU `rocblas_sgemm` when `N >= 64` and `M*N*K >= 6.4e7`; CPU `cblas_sgemm` for tiny strips (e.g. `N = 16` LDLQ updates).
  - `dgemm_rm`: GPU `rocblas_dgemm` when `N >= 64` and `M*N*K >= 3.2e7`; CPU `cblas_dgemm` below threshold.
  - `ssyrk_upper_trans_rm`: GPU `rocblas_ssyrk` for $M^T M$ Gram formation when `N >= 512`.
  - `dpotrf_upper` / `dpotrs_upper` / `dpotrf_solve_upper`: GPU `rocsolver_dpotrf` + `rocsolver_dpotrs` when `n >= 1024`. For `--polish-su`, `dpotrf_solve_upper` keeps the `[C, C]` factorized matrix resident on the GPU and copies only the length-`C` solution vector back to host memory.

---

## 4. Verification & Conformance Checklist

Before publishing or deploying any TFQ v5 checkpoint:

1. **Specification conformance:**
   ```bash
   python3 check_spec.py FORMAT.md
   python3 check_spec.py --plant-fault FORMAT.md
   ```
2. **Global knapsack self-test & unit suite:**
   ```bash
   python3 tools/tfq5_knapsack.py --self-test
   python3 tests/test_knapsack.py
   ```
3. **Checkpoint binary & `XXH64` integrity verification:**
   ```bash
   ./build/tfq3-inspect -v /path/to/out
   ```
