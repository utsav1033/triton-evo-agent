# PROGRESS: TPU v5e-1 (JAX Pallas / Mosaic)

## Hardware Target
- **Chip:** Google Cloud TPU `v5e-1` (reported by JAX as `TPU v5 lite (x1)`)
- **Specs:** `128x128` MXU | `128 MB` VMEM | `819 GB/s` Peak HBM BW | Native dtype `bfloat16`
- **Harness:** `python tpu/bench_tpu.py` (`--scale 70b` default clears Python's ~45 us dispatch floor; `--scale 8b` for T4-matched shapes)

## Best Verified Results (`--scale 70b`, True On-TPU Device Time)

| Op | Shape | Roofline | Eager JAX | `jax.jit` (XLA) | Best Pallas | vs XLA | % Peak BW | Gen |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **rmsnorm** | `4096x8192` | 0.1639 ms | 2.2536 ms | 0.2841 ms | **0.2082 ms** | **1.36x** | **78.7%** (644.7 GB/s) | Gen 4 |
| **swiglu** | `2048x14336` | 0.2151 ms | 2.2454 ms | 0.2628 ms | **0.2647 ms** | **0.99x** | **81.3%** (665.5 GB/s) | Gen 4 |
| **w4a16** | `1x8192x28672` | 0.1436 ms | 20.0729 ms | 0.6732 ms | **0.3501 ms** | **1.92x** | **41.0%** (335.8 GB/s) | Gen 4 |

## Iteration Log

### Gen 1 (`d07a4a1`) — First-pass Mosaic Pallas bringup (`--scale 8b`)
- **EXPECTED:** Compile cleanly and pass all verification tests on Mosaic TPU.
- **SAW:** All 3 passed (`err=0.00e+00` on `rmsnorm`/`swiglu`, `6.25e-02` on `w4a16`), trailing XLA (`0.77x / 0.96x / 0.67x`).
- **FENCE:** Missing `dimension_semantics`; `(8, n_pad)` weight broadcast; tiny `128 KB` tiles on `w4a16`.

### Gen 2 (`43d262a`) — VMEM DMA pipelining + zero-point hoisting (`--scale 8b`)
- **EXPECTED:** `dimension_semantics`, zero-copy `(1, n_pad)` weights, `bk=512, bnp=256` + hoisted `zp_bias` beat XLA.
- **SAW:** **WIN on `w4a16` (`0.0794 -> 0.0418 ms`, 1.45x XLA)** and **`swiglu` (`1.03x` XLA)**; `rmsnorm` closed `0.77x -> 0.98x`.

### Gen 3 (`555008e`) — Contiguous minor-dim HBM DMA (`--scale 8b`)
- **EXPECTED:** Full-width minor-dim tiles reduce strided HBM overhead.
- **SAW:** **WIN on `rmsnorm` (`bm=64`, `0.0442 ms`, 1.46x XLA)**; REGRESSION on `swiglu` (`0.69x`) and `w4a16` (`0.99x`) due to `128 KB` VREG file spills.

### Gen 4 (`162a7a0`) — Best-of-breed cherry-pick + Llama-70B scale (`--scale 70b`)
- **EXPECTED:** Clearing Python's ~45 us dispatch floor exposes true HBM bandwidth and clean Pallas vs XLA ratios.
- **SAW:** **HUGE CLEAN SIGNAL:**
  - `rmsnorm`: **`0.2082 ms` (1.36x XLA, 78.7% peak BW = 644.7 GB/s, `err=0.00e+00`)**.
  - `swiglu`: **`0.2647 ms` (0.99x XLA, 81.3% peak BW = 665.5 GB/s, `err=0.00e+00`)**.
  - `w4a16`: **`0.3501 ms` (1.92x XLA, 57.3x Eager, 41.0% peak BW = 335.8 GB/s)**.
- **FENCE:** `w4a16` is **VPU-unpack-bound** (`0.350 ms` vs `0.172 ms` HBM floor): `uint32 -> float32` requires multi-instruction software emulation on TPU VPU (which only has native signed `S32 -> F32`), and `o_ref` at `bnp=256` occupies `16/32` VREGs across 16 K-loop steps.

### Gen 5 (in flight) — Native signed `S32->F32` unpack + 8-VREG `w4a16` (`bk=1024, bnp=128`) + `bn=1024` SwiGLU
- **EXPECTED:**
  - `w4a16`: Casting `u4.astype(jnp.int32).astype(jnp.float32)` emits native single-instruction `V_CVT_S32_F32`, skipping `j=0` shift & `j=7` mask cuts VPU ops, and `bk=1024, bnp=128` halves `o_ref` (`64 KB -> 32 KB` = 8 VREGs) and K-loop steps (`16 -> 8`) -> target `< 0.27 ms` (`> 2.5x` XLA, `> 53%` peak BW).
  - `swiglu`: `bn=1024` halves VREG pressure per tile to edge past XLA (`> 1.00x`).
- **SAW:** Pending Colab `v5e-1` run.

## Dead Ends & Silicon Notes
- **DO NOT** use `bm=16, bn=14336` on `pallas_swiglu` or `bnp=512, bk=256` on `pallas_w4a16` (both spill the `128 KB` TPU VREG file).
- **DO NOT** benchmark `8–22 MB` tensors on an `819 GB/s` TPU via Python loop (`0.010–0.027 ms` is masked by `~0.045 ms` host dispatch). Use `--scale 70b` (`>= 117 MB`, `>= 0.14 ms`).
