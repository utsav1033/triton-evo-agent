# PROGRESS: TPU v5e-1 (JAX Pallas / Mosaic)

## Hardware Target
- **Chip:** Google Cloud TPU `v5e-1` (reported by JAX as `TPU v5 lite (x1)`)
- **Specs:** `128x128` MXU | `128 MB` VMEM | `819 GB/s` Peak HBM BW | Native dtype `bfloat16`
- **Harness:** `python tpu/bench_tpu.py` (smoke + `M=1` + odd/non-pow2 sweep + zero/overflow edge cases + determinism)

## Baseline & Best Verified Results

| Op | Roofline | Eager JAX | `jax.jit` (XLA) | Best Pallas | vs XLA | % Peak BW | Gen |
|---|---:|---:|---:|---:|---:|---:|---|
| **rmsnorm** (`1024x4096`) | 0.0205 ms | 0.6486 ms | 0.0452 ms | **0.0584 ms** | 0.77x | 35.1% (287.3 GB/s) | Gen 1 |
| **swiglu** (`256x14336`) | 0.0269 ms | 0.4253 ms | 0.0423 ms | **0.0439 ms** | 0.96x | 61.3% (501.8 GB/s) | Gen 1 |
| **w4a16** (`1x4096x4096`) | 0.0103 ms | 1.9010 ms | 0.0534 ms | **0.0794 ms** | 0.67x | 12.9% (106.0 GB/s) | Gen 1 |

## Iteration Log

### Gen 1 (`d07a4a1`) — First-pass Mosaic Pallas bringup
- **EXPECTED:** All 3 Pallas kernels compile on Mosaic TPU without `(8, 128)` lowering errors and pass full multi-shape/edge verification.
- **SAW:** All 3 compiled & passed on the first run (`err=0.00e+00` on `rmsnorm` and `swiglu`, `err=6.25e-02` on `w4a16`). Beat Eager JAX by **11.1x / 9.7x / 23.9x**, but trailed `jax.jit` (XLA) on all 3 (`0.77x / 0.96x / 0.67x`).
- **FENCE:** Missing `pltpu.CompilerParams(dimension_semantics=...)` (defaults to `"arbitrary"`, disabling aggressive DMA overlap); `rmsnorm` materialized a `(8, n_pad)` weight broadcast + 3D reshape; `w4a16` used tiny `128 KB` tiles (`bk=256, bnp=128`, 64 grid steps) and repeated `- 8.0` on every unpacked nibble.

### Gen 2 (in flight) — VMEM DMA pipelining + zero-point hoisting
- **EXPECTED:** Adding `dimension_semantics`, removing `rmsnorm` 3D reshape (`w_2d = (1, n_pad)`), widening `swiglu` to `bn=2048` (512 KB tiles), and widening `w4a16` to `bk=512, bnp=256` (512 KB DMA bursts, 16 pipeline steps) + hoisting `-8.0` zero-point out of the 8-nibble loop closes or beats XLA.
- **SAW:** Pending Colab `v5e-1` run.

## Dead Ends & Silicon Notes
- Unlike `torch.compile` on T4 (`0.657 ms` on `w4a16`), XLA on TPU `v5e-1` already compiles `w4a16` down to `0.0534 ms`.
- Small `(256, 128)` uint32 tiles (`128 KB`) under-utilize `v5e-1`'s `819 GB/s` HBM DMA engine and `128 MB` VMEM.
- TPU `v5e` VREG file is `32 x (8, 128) x 4B = 128 KB`; oversized `bk` tiles spill intermediates to VMEM while reducing pipeline step count.
