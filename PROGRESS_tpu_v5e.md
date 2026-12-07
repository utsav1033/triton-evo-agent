# PROGRESS: TPU v5e-1 (JAX Pallas / Mosaic)

## Hardware Target
- **Chip:** Google Cloud TPU `v5e-1` (reported by JAX as `TPU v5 lite (x1)`)
- **Specs:** `128x128` MXU | `128 MB` VMEM | `819 GB/s` Peak HBM BW | Native dtype `bfloat16`
- **Harness:** `python tpu/bench_tpu.py` (`--scale 70b` default to clear Python's ~45 us host dispatch floor; `--scale 8b` for T4-matched shapes)

## Best Verified Results (`--scale 8b`, T4-matched shapes — dispatch-limited floor ~45 us)

| Op | Roofline | Eager JAX | `jax.jit` (XLA) | Best Pallas | vs XLA | % Peak BW | Gen |
|---|---:|---:|---:|---:|---:|---:|---|
| **rmsnorm** (`1024x4096`) | 0.0205 ms | 0.8747 ms | 0.0646 ms | **0.0442 ms** | **1.46x** | 46.3% (379.6 GB/s) | Gen 3 |
| **swiglu** (`256x14336`) | 0.0269 ms | 0.5042 ms | 0.0609 ms | **0.0439 ms** (G1) / **0.0593 ms** (G2) | **1.03x** | 61.3% (501.8 GB/s) | Gen 2 |
| **w4a16** (`1x4096x4096`) | 0.0103 ms | 1.9865 ms | 0.0605 ms | **0.0418 ms** | **1.45x** | 24.6% (201.4 GB/s) | Gen 2 |

## Iteration Log

### Gen 1 (`d07a4a1`) — First-pass Mosaic Pallas bringup
- **EXPECTED:** All 3 Pallas kernels compile on Mosaic TPU and pass verification.
- **SAW:** All 3 compiled & passed (`err=0.00e+00` on `rmsnorm`/`swiglu`, `6.25e-02` on `w4a16`), trailing XLA (`0.77x / 0.96x / 0.67x`).
- **FENCE:** Missing `dimension_semantics`; `rmsnorm` materialized `(8, n_pad)` broadcast; `w4a16` used tiny `128 KB` tiles.

### Gen 2 (`43d262a`) — VMEM DMA pipelining + zero-point hoisting
- **EXPECTED:** `dimension_semantics`, zero-copy `(1, n_pad)` weights, `bn=2048` on SwiGLU, `bk=512, bnp=256` + hoisted `zp_bias` on W4A16 beat XLA.
- **SAW:** **WIN on `w4a16` (`0.0794 -> 0.0418 ms`, 1.45x XLA)** and **WIN on `swiglu` (`1.03x` XLA)**; `rmsnorm` closed `0.77x -> 0.98x`.
- **FENCE:** Strided minor-dim DMAs + inner-loop `zp_bias`.

### Gen 3 (`555008e`) — Contiguous minor-dim HBM DMA + epilogue zero-point hoisting
- **EXPECTED:** Full-width minor-dim tiles (`bm=64` rmsnorm, `bm=16 bn=14336` swiglu, `bk=256 bnp=512` w4a16) cut latency further.
- **SAW:** **WIN on `rmsnorm` (`0.0598 -> 0.0442 ms`, 1.46x XLA!)**; REGRESSION on `swiglu` (`0.0635 ms`, 0.69x) and `w4a16` (`0.0585 ms`, 0.99x).
- **FENCE:**
  1. `swiglu` `(16, 14336)` blows up VREG pressure (`917 KB` per f32 operand vs `128 KB` VREG file).
  2. `w4a16` `bnp=512` doubles `o_ref` from `64 KB -> 128 KB` (fills entire VREG file, spilling on every `j=0..7`) and doubles K-loop steps (`8 -> 16`).
  3. **Measurement bottleneck:** On `8–22 MB` T4 shapes, TPU rooflines are only `0.010–0.027 ms`, BELOW Colab Python's `~0.045–0.060 ms` async host dispatch floor (`max(T_host, T_tpu)` = host time!). Unchanged XLA itself bounced `0.042–0.065 ms`.

### Gen 4 (in flight) — Best-of-breed cherry-pick + Llama-70B TPU-scale benchmark (`--scale 70b`)
- **EXPECTED:** Combining Gen 3 `rmsnorm` (`bm=64`), Gen 2 `swiglu` (`bm=128, bn=2048`), and Gen 2 `w4a16` (`bk=512, bnp=256`) + Gen 3 epilogue `zp_total` hoisting — measured at Llama-70B shapes (`0.14–0.22 ms` roofline `>> 0.045 ms` Python dispatch) — reveals true on-TPU HBM bandwidth (`65–85%` peak) and clean, noise-free Pallas vs XLA ratios.
- **SAW:** Pending Colab `v5e-1` run.

## Dead Ends & Silicon Notes
- **DO NOT** use `bm=16, bn=14336` on `pallas_swiglu` (VREG spill; regressed to `0.69x` XLA).
- **DO NOT** use `bnp=512, bk=256` on `pallas_w4a16` (`o_ref` doubles to `128 KB`, spilling VREGs; regressed `0.0418 -> 0.0585 ms`).
- **DO NOT** benchmark `8–22 MB` tensors on an `819 GB/s` TPU via Python loop — `0.010–0.027 ms` kernel time is completely masked by Python's `~0.045–0.060 ms` PJRT dispatch floor. Size TPU benchmarks to `>= 100 MB` (`>= 0.14 ms` roofline) so async dispatch hides Python completely.
