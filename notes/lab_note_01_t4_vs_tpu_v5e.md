# Lab Note #1: Fighting Both an NVIDIA T4 and a Google TPU v5e-1 on LLM Decode Kernels

**Date:** 2026-12-07  
**Repo:** `utsav1033/triton-evo-agent` (commit `62a2fa4`)  
**Hardware:** NVIDIA Tesla T4 (`sm_75`, 40 SMs, 320 GB/s spec GDDR6) & Google Cloud TPU `v5e-1` (`TPU v5 lite`, 128×128 MXU, 128 MB VMEM, 819 GB/s spec HBM)

---

## 1. What We Tested

We built and verified custom kernels for the 3 core memory-bound LLM decode operators — **`W4A16 GEMV`** (4-bit weights, 16-bit activations, zero-point 8), **`RMSNorm`**, and **`SwiGLU`** — across two opposite accelerator architectures:

- **NVIDIA T4:** OpenAI Triton (plus a hand-written CUDA C++ + inline PTX `lop3.b32` / `HFMA2` baseline for `W4A16`), verified against PyTorch `float32`-accumulated references and benchmarked against **`torch.compile`** via `triton.testing.do_bench`.
- **Google Cloud TPU `v5e-1`:** JAX Pallas (Mosaic TPU), verified against JAX `float32`-accumulated references and benchmarked against **`jax.jit` (XLA)**.

Every candidate passed a **5-stage anti-cheat gate**: (1) AST/regex fallback blocker, (2) smoke shape/dtype/NaN check, (3) multi-shape sweep including `M=1` and non-power-of-2/odd dimensions, (4) overflow/zero edge cases, and (5) determinism.

---

## 2. Verified Baseline Results

*(Note on denominator: percentages below are against **spec-sheet** peak HBM/GDDR bandwidth — 819 GB/s on `v5e-1`, 320 GB/s on `T4`. Real sustained copy ceilings are typically ~85–90% of spec; Phase 1's empirical prober will measure the true ceiling denominator directly.)*

### Google Cloud TPU `v5e-1` (70B-scale shapes, `bf16`, JAX Pallas)

| Op | Shape | Spec Roofline | Eager JAX | `jax.jit` (XLA) | Custom Pallas | vs XLA | Achieved BW (% Spec) | Max Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **W4A16 GEMV** | `1×8192×28672` | 0.1436 ms | 20.0859 ms | 0.6732 ms | **0.2324 ms** | **2.90×** | 506.0 GB/s (**61.8%**) | `6.25e-02` |
| **RMSNorm** | `4096×8192` | 0.1639 ms | 2.2536 ms | 0.2841 ms | **0.2082 ms** | **1.36×** | 644.7 GB/s (**78.7%**) | `0.00e+00` |
| **SwiGLU** | `2048×14336` | 0.2151 ms | 2.2454 ms | 0.2628 ms | **0.2647 ms** | 0.99× | 665.5 GB/s (**81.3%**) | `0.00e+00` |

### NVIDIA Tesla T4 (8B-scale shapes, `fp16`, OpenAI Triton & CUDA+PTX)

| Op | Shape | Spec Roofline | Eager PyTorch | `torch.compile` | Custom Kernel | vs Compile | Achieved BW (% Spec) | Max Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **W4A16 (Triton)** | `1×4096×4096` | 0.0263 ms | 2.9631 ms | 0.6567 ms | **0.0544 ms** | **12.08×** | 154.7 GB/s (**48.3%**) | `3.91e-03` |
| **W4A16 (CUDA+PTX)** | `1×4096×4096` | 0.0263 ms | 2.9631 ms | 0.6567 ms | 0.0657 ms | 9.99× | 128.0 GB/s (40.0%) | `1.61e-02` |
| **RMSNorm (Triton)** | `1024×4096` | 0.0525 ms | 0.7372 ms | 0.0745 ms | **0.0738 ms** | **1.01×** | 227.3 GB/s (**71.0%**) | `3.91e-03` |
| **SwiGLU (Triton)** | `256×14336` | 0.0688 ms | 0.6151 ms | 0.0909 ms | **0.0908 ms** | **1.00×** | 242.5 GB/s (**75.8%**) | `1.95e-03` |

---

## 3. Four Hardware & Measurement Traps We Hit (and What Fixed Them)

### 3.1 TPU `uint32 -> float32` VPU Emulation + 128 KB VREG Spill Cliff (`1.92× -> 2.90×` XLA)
At Gen 4 on `1×8192×28672`, our Pallas `W4A16` kernel stalled at **`0.3501 ms`** (`335.8 GB/s`, 41.0% spec BW) even though `SwiGLU` hit `665.5 GB/s` on the exact same chip. Two silent hardware traps caused the stall:
1. **Unsigned cast emulation:** `u4.astype(jnp.float32)` on `uint32` lowers to multi-instruction unsigned-to-float software emulation on the TPU VPU. Because unpacked 4-bit nibbles are in `[0, 15]` (always non-negative), `u4.astype(jnp.int32).astype(jnp.float32)` lowers to the single-instruction native signed `V_CVT_S32_F32`.
2. **VREG accumulator pressure:** TPU `v5e` has 32 vector registers of `(8, 128) × 4B = 128 KB`. Holding an `(8, 8, 256)` float32 accumulator (`64 KB`, 16/32 VREGs) across 16 K-steps crowded unpack temporaries; reshaping the same `512 KB` DMA tile to `bk=1024, bnp=128` shrank the accumulator to `32 KB` (8/32 VREGs) and halved K-loop reloads (`16 -> 8`).

Combined with hoisting the `-8.0` zero-point out of the kernel (`sum(x*(u-8)) == sum(x*u) - 8*sum(x)`), latency dropped **`0.3501 ms -> 0.2324 ms` (1.51× faster, 2.90× XLA)** in one change.

### 3.2 The ~45 µs Colab Python Dispatch Floor Lies on Small Shapes
When we first ran T4-sized shapes (`8–22 MB`) on TPU `v5e-1`, unchanged `jax.jit` XLA bounced randomly between `0.042 ms` and `0.065 ms`, and all three ops looked stuck around `~0.045–0.060 ms` despite having 2.5× different byte sizes.
- **Root cause:** On an `819 GB/s` TPU, `8–22 MB` has a `10–27 µs` roofline — *below* Colab Python's `~45–60 µs` async PJRT dispatch floor. Async timing measures `max(T_host_dispatch, T_device)`.
- **Fix:** Scale TPU microbenchmarks to `117–176 MB` (`0.14–0.22 ms` rooflines, >3× host dispatch) so async dispatch hides Python completely.

### 3.3 Why Naive Hand-Written CUDA+PTX Lost to Triton on T4
Writing raw CUDA C++ with inline PTX `lop3.b32` nibble extraction and `HFMA2` SIMD (`0.0657 ms`, `40.0%` spec BW) still lost to Triton (`0.0544 ms`, `48.3%` spec BW) on canonical row-major `(K, N//8)` weights.
- On T4, `BLOCK_NP=32` (`32 × 4B = 128 bytes`, one exact GDDR6 cache line) + `SPLIT_K=16` in Triton already saturated un-repacked row-major loads. Beating Triton cleanly requires **offline weight repacking** (Marlin-style nibble swizzling + Tensor Core layout).

### 3.4 Single-Client `libtpu` Locks Force a Zero-SDK Parent Harness
Unlike CUDA, TPU's `libtpu`/PJRT driver enforces exclusive single-process ownership of the chip. Importing `jax` in the parent evolution script before spawning verification subprocesses deadlocks immediately. Keeping `evolve.py` pure Python (zero `torch`, `triton`, or `jax` imports) and running both baseline profiling (`BASELINE_JSON`) and candidate verification (`VERIFY_JSON`) in short-lived subprocesses solved this cleanly.

---

## 4. Honest Limitations & What Comes Next

- **Simple streaming ops have almost no headroom over modern compilers:** `RMSNorm` and `SwiGLU` already sit at `71–81%` of spec BW (~85–90% of real sustained ceiling) under `torch.compile` and XLA. Custom kernels earn their keep where quantization/bit-packing breaks compiler fusion (`W4A16`), where offline layout co-design (`pack_weights`) unlocks faster unpacking, or where static-shape compilers struggle (quantized-KV decode attention).
- **The `× XLA` / `× compile` ratio is misleading:** `12.08×` on T4 `W4A16` mostly reflects how poorly `torch.compile` handles 4-bit unpacking (`~4%` BW). Going forward, we will measure every kernel against **`% of measured sustained HBM ceiling`**.
- **Next (Phase 1):** Build an automated 60-second silicon prober (`probe_chip.py`) on `TPU v5e-1` and `T4` (keeping `TPU v6e` strictly held-out for Phase 3) with one strict pass criterion: **blindly discover all 4 cliffs above without being told where they are.**

---

## 5. Reproduce

```bash
git clone https://github.com/utsav1033/triton-evo-agent.git
cd triton-evo-agent
python bench_all.py          # NVIDIA GPU (T4)
python tpu/bench_tpu.py      # Google Cloud TPU (v5e-1, 70B scale)
```
