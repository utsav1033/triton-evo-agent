# PROGRESS: TPU v5e-1 (JAX Pallas / Mosaic)

## Hardware Target
- **Chip:** Google Cloud TPU `v5e-1` (reported by JAX as `TPU v5 lite (x1)`)
- **Specs:** `128x128` MXU | `128 MB` VMEM | `819 GB/s` Peak HBM BW | Native dtype `bfloat16`
- **Harness:** `python tpu/bench_tpu.py` (smoke + `M=1` + odd/non-pow2 sweep + zero/overflow edge cases + determinism)

## Baseline & Best Verified Results

| Op | Roofline | Eager JAX | `jax.jit` (XLA) | Best Pallas | vs XLA | % Peak BW | Gen |
|---|---:|---:|---:|---:|---:|---:|---|
| **rmsnorm** (`1024x4096`) | 0.0205 ms | 0.7783 ms | 0.0587 ms | **0.0584 ms** (Gen 1) / **0.0598 ms** (Gen 2) | **0.98x** | 34.2–35.1% (280.5–287.3 GB/s) | Gen 2 |
| **swiglu** (`256x14336`) | 0.0269 ms | 0.5042 ms | 0.0609 ms | **0.0593 ms** | **1.03x** | 45.3% (371.3 GB/s) | Gen 2 |
| **w4a16** (`1x4096x4096`) | 0.0103 ms | 1.9865 ms | 0.0605 ms | **0.0418 ms** | **1.45x** | 24.6% (201.4 GB/s) | Gen 2 |

## Iteration Log

### Gen 1 (`d07a4a1`) — First-pass Mosaic Pallas bringup
- **EXPECTED:** All 3 Pallas kernels compile on Mosaic TPU without `(8, 128)` lowering errors and pass full multi-shape/edge verification.
- **SAW:** All 3 compiled & passed (`err=0.00e+00` on `rmsnorm` and `swiglu`, `err=6.25e-02` on `w4a16`), beating Eager JAX by **11.1x / 9.7x / 23.9x**, but trailing XLA (`0.77x / 0.96x / 0.67x`).
- **FENCE:** Missing `dimension_semantics`; `rmsnorm` materialized `(8, n_pad)` weight broadcast + 3D reshape; `w4a16` used tiny `128 KB` tiles (`bk=256, bnp=128`, 64 grid steps) and repeated `- 8.0` on all 8 nibbles.

### Gen 2 (`43d262a`) — VMEM DMA pipelining + zero-point hoisting
- **EXPECTED:** `dimension_semantics`, zero-copy `(1, n_pad)` weights, `bn=2048` on SwiGLU, and `512 KB` tiles (`bk=512, bnp=256`) + hoisted `zp_bias` on W4A16 beat XLA.
- **SAW:** **WIN on `w4a16` (`0.0794 -> 0.0418 ms`, 1.90x self-speedup, **1.45x faster than XLA**!)** and **WIN on `swiglu` (**1.03x vs XLA**, `err=0.00e+00`)**, and closed `rmsnorm` from `0.77x -> 0.98x` (`0.0598 vs 0.0587 ms`).
- **FENCE:**
  1. `swiglu` (`bn=2048` of `14336`) and `w4a16` (`bnp=256` of `512`) still issue **strided 2D HBM DMAs** along the minor dimension.
  2. `w4a16` still computes `zp_bias` and 8 subtractions inside the inner K-loop instead of once in the epilogue (`sum(x*(u-8)) == sum(x*u) - 8*sum(x)`).
  3. At `~0.04–0.06 ms`, Colab Python host PJRT dispatch (~35–55 us) is also a noticeable floor (XLA itself fluctuated `0.045 -> 0.059 ms` between runs).

### Gen 3 (in flight) — 100% contiguous full-width minor-dim HBM DMA + epilogue zero-point hoisting
- **EXPECTED:**
  - `rmsnorm`: `bm=64` (16 pipeline steps, `512 KB` contiguous tiles) cuts pipeline ramp-up overhead in half to edge past XLA (`>1.0x`).
  - `swiglu`: Full-row `bn=n_pad` (`bm=16`, `458 KB` 100% contiguous HBM bursts, zero stride) pushes further ahead of XLA.
  - `w4a16`: Full-width `bnp=512`, `bk=256` (`512 KB` zero-stride HBM bursts) + moving `-8.0 * sum(x)` completely out of the Pallas kernel into the epilogue pushes `< 0.040 ms` (`>1.5x` vs XLA).
- **SAW:** Pending Colab `v5e-1` run.

## Dead Ends & Silicon Notes
- `lax.fori_loop` microbenchmarking is a trap on JAX/XLA (allows buffer aliasing / LICM hoisting); keep plain Python dispatch loop + final `block_until_ready()`, and note the ~40–55 us Colab host floor when interpreting sub-60 us kernels.
- Small `(256, 128)` uint32 tiles (`128 KB`) under-utilize `v5e-1`'s `819 GB/s` HBM DMA engine (`0.0794 ms` vs `0.0418 ms` at `512 KB`).
- `BlockSpec(block_shape=(1, n_pad))` on `(1, n_pad)` weight works cleanly on Mosaic TPU without `(8, n_pad)` broadcast or 3D reshape.
