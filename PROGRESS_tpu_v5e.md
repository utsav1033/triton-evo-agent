# PROGRESS: TPU v5e-1 (JAX Pallas / Mosaic)

## Hardware Target
- **Chip:** Google Cloud TPU `v5e-1` (reported by JAX as `TPU v5 lite (x1)`)
- **Specs:** `128x128` MXU | `128 MB` VMEM | `819 GB/s` Peak HBM BW | Native dtype `bfloat16`
- **Harness:** `python tpu/bench_tpu.py` (`--scale 70b` default clears Python's ~45 us dispatch floor; `--scale 8b` for T4-matched shapes)

## Best Verified Results (`--scale 70b`, True On-TPU Device Time)

| Op | Shape | Roofline | Eager JAX | `jax.jit` (XLA) | Best Pallas | vs XLA | % Peak BW | Gen |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **rmsnorm** | `4096x8192` | 0.1639 ms | 2.2536 ms | 0.2841 ms | **0.2082 ms** | **1.36x** | **78.7%** (644.7 GB/s) | Gen 4/5 |
| **swiglu** | `2048x14336` | 0.2151 ms | 2.2454 ms | 0.2628 ms | **0.2647 ms** | **0.99x** | **81.3%** (665.5 GB/s) | Gen 4 |
| **w4a16** | `1x8192x28672` | 0.1436 ms | 20.0859 ms | 0.6732 ms | **0.2324 ms** | **2.90x** | **61.8%** (506.0 GB/s) | Gen 5 |

## Iteration Log

### Gen 1 (`d07a4a1`) — First-pass Mosaic Pallas bringup (`--scale 8b`)
- **EXPECTED:** Compile cleanly and pass all verification tests on Mosaic TPU.
- **SAW:** All 3 passed (`err=0.00e+00` on `rmsnorm`/`swiglu`, `6.25e-02` on `w4a16`), trailing XLA (`0.77x / 0.96x / 0.67x`).
- **FENCE:** Missing `dimension_semantics`; `(8, n_pad)` weight broadcast; tiny `128 KB` tiles on `w4a16`.

### Gen 2 (`43d262a`) — VMEM DMA pipelining + zero-point hoisting (`--scale 8b`)
- **EXPECTED:** `dimension_semantics`, zero-copy `(1, n_pad)` weights, `bn=2048` on SwiGLU, `bk=512, bnp=256` + hoisted `zp_bias` beat XLA.
- **SAW:** **WIN on `w4a16` (`0.0794 -> 0.0418 ms`, 1.45x XLA)** and **`swiglu` (`1.03x` XLA)**; `rmsnorm` closed `0.77x -> 0.98x`.

### Gen 3 (`555008e`) — Contiguous minor-dim HBM DMA (`--scale 8b`)
- **EXPECTED:** Full-width minor-dim tiles reduce strided HBM overhead.
- **SAW:** **WIN on `rmsnorm` (`bm=64`, `0.0442 ms`, 1.46x XLA)**; REGRESSION on `swiglu` (`0.69x`) and `w4a16` (`0.99x`) due to `128 KB` VREG file spills.

### Gen 4 (`162a7a0`) — Best-of-breed cherry-pick + Llama-70B scale (`--scale 70b`)
- **EXPECTED:** Clearing Python's ~45 us dispatch floor exposes true HBM bandwidth and clean Pallas vs XLA ratios.
- **SAW:** **CLEAN SIGNAL:** `rmsnorm` **`0.2082 ms` (1.36x XLA, 78.7% BW)**, `swiglu` **`0.2647 ms` (0.99x XLA, 81.3% BW)**, `w4a16` **`0.3501 ms` (1.92x XLA, 41.0% BW)**.
- **FENCE:** `w4a16` VPU-unpack-bound (`uint32 -> float32` software emulation + `16/32` VREG accumulator pressure across 16 K-steps).

### Gen 5 (`3cd2817`) — Native signed `S32->F32` unpack + 8-VREG `w4a16` (`bk=1024, bnp=128`) + `bn=1024` SwiGLU
- **EXPECTED:** Signed `int32->float32` (`V_CVT_S32_F32`) + `bk=1024, bnp=128` (`o_ref` = `32 KB` = 8 VREGs, 8 K-steps) pushes `w4a16` `< 0.27 ms` (`>2.5x` XLA).
- **SAW:** **MASSIVE WIN on `w4a16`: `0.3501 -> 0.2324 ms` (1.51x self-speedup, **2.90x faster than XLA**, **86.4x faster than Eager JAX**, **61.8% peak HBM BW = `506.0 GB/s`**)!**
  `rmsnorm` held steady at `0.2085 ms` (`1.36x` XLA, `78.6%` BW).
  REGRESSION on `swiglu` (`bn=1024` dropped `0.2647 -> 0.2930 ms`, `81.3% -> 73.4%` BW) — reverted `pallas_swiglu` back to proven `bn=2048` winner (`0.2647 ms`, `81.3%` BW).

## Dead Ends & Silicon Notes
- **DO NOT** convert `uint32 -> float32` directly in Mosaic TPU — cast `u4.astype(jnp.int32).astype(jnp.float32)` for single-instruction `V_CVT_S32_F32` (`0.3501 -> 0.2324 ms`!).
- **DO NOT** use `bn=1024` or `bm=16, bn=14336` on `pallas_swiglu` (`bn=2048` 512 KB tiles hit `81.3%` peak BW vs `73.4%` at `bn=1024`).
- **DO NOT** use `bnp=512, bk=256` on `pallas_w4a16` (`o_ref` fills the entire `128 KB` VREG file). `bk=1024, bnp=128` keeps `o_ref` at `32 KB` (8/32 VREGs) while maintaining `512 KB` HBM DMA bursts.
- **DO NOT** benchmark `8–22 MB` tensors on an `819 GB/s` TPU via Python loop (`0.010–0.027 ms` is masked by `~0.045 ms` host dispatch). Use `--scale 70b` (`>= 117 MB`, `>= 0.14 ms`).
