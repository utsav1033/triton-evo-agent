# triton-evo-agent

Evolving custom LLM decode kernels (`W4A16 GEMV`, `RMSNorm`, `SwiGLU`) to beat **`torch.compile` on NVIDIA T4** and **XLA on Google Cloud TPU v5e-1** — plus the unfiltered hardware traps hit across two completely different silicon architectures.

Every kernel is validated by a 5-stage anti-cheat verifier and measured against exact HBM bandwidth rooflines, never against slow eager mode dressed up as a win.

## Verified Results

### Google Cloud TPU `v5e-1` (`TPU v5 lite` · 128×128 MXU · 128 MB VMEM · 819 GB/s HBM) — JAX Pallas

| Op | `jax.jit` (XLA) | Custom Pallas | vs XLA | % Peak BW |
|---|---:|---:|---:|---:|
| **W4A16 GEMV** | 0.6732 ms | **0.2324 ms** | **2.90×** | **61.8%** (506.0 GB/s) |
| **RMSNorm** | 0.2841 ms | **0.2082 ms** | **1.36×** | **78.7%** (644.7 GB/s) |
| **SwiGLU** | 0.2628 ms | 0.2647 ms | 0.99× | **81.3%** (665.5 GB/s) |

> **70B decode shapes (bf16):** `W4A16` `1×8192×28672` (roofline `0.1436 ms`, eager `20.0859 ms` / 86.4×, `err=6.25e-02`) · `RMSNorm` `4096×8192` (roofline `0.1639 ms`, eager `2.2536 ms`, `err=0.00e+00`) · `SwiGLU` `2048×14336` (roofline `0.2151 ms`, eager `2.2454 ms`, `err=0.00e+00`).

### NVIDIA Tesla T4 (`sm_75` · 40 SMs · 320 GB/s GDDR6) — Triton & CUDA+PTX

| Op | `torch.compile` | Custom Kernel | vs Compile | % Peak BW |
|---|---:|---:|---:|---:|
| **W4A16 (Triton)** | 0.6567 ms | **0.0544 ms** | **12.08×** | **48.3%** (154.7 GB/s) |
| **W4A16 (CUDA+PTX)** | 0.6567 ms | 0.0657 ms | 9.99× | 40.0% (128.0 GB/s) |
| **RMSNorm (Triton)** | 0.0745 ms | **0.0738 ms** | **1.01×** | **71.0%** (227.3 GB/s) |
| **SwiGLU (Triton)** | 0.0909 ms | **0.0908 ms** | 1.00× | **75.8%** (242.5 GB/s) |

> **8B decode shapes (fp16):** `W4A16` `1×4096×4096` (roofline `0.0263 ms`, eager `2.9631 ms` — 54.5× Triton / 45.1× CUDA+PTX, `err=3.91e-03` / `1.61e-02`) · `RMSNorm` `1024×4096` (roofline `0.0525 ms`, eager `0.7372 ms`, `err=3.91e-03`) · `SwiGLU` `256×14336` (roofline `0.0688 ms`, eager `0.6151 ms`, `err=1.95e-03`). Hand-written CUDA+PTX still trailed Triton here without Marlin-style offline weight repacking.

## Silicon Lessons

- **TPU `uint32 -> float32` software emulation vs. native `V_CVT_S32_F32` (`1.92× -> 2.90×` XLA in one shot):** Direct `u4.astype(jnp.float32)` triggers multi-instruction unsigned emulation on the TPU VPU. Because 4-bit nibbles are `0..15` (always non-negative), `u4.astype(jnp.int32).astype(jnp.float32)` hits single-cycle signed `V_CVT_S32_F32`; pairing it with `bk=1024, bnp=128` kept the accumulator at `32 KB` (8 of 32 VREGs) instead of spilling the `128 KB` VREG file (`0.3501 -> 0.2324 ms`).
- **The ~45 µs Python dispatch floor trap:** T4-sized shapes (`8–22 MB`) have `10–27 µs` rooflines on an `819 GB/s` TPU — completely buried under Colab Python's `~45–60 µs` async dispatch floor. Benchmarking them just times Python; sizing up to Llama-3-70B (`117–176 MB`, `0.14–0.22 ms` rooflines) exposed true HBM bandwidth.
- **Why raw CUDA+PTX lost to Triton on T4 (`0.0657` vs `0.0544 ms`):** Hand-rolled `lop3.b32` + `HFMA2` couldn't beat a well-pipelined Triton kernel (`BLOCK_NP=32` exact 128-byte GDDR6 cache lines + `SPLIT_K=16`) without Marlin-style offline weight repacking. On simple streaming ops (`RMSNorm`, `SwiGLU`), `torch.compile` and XLA already sit at `70–81%` peak BW — custom kernels win big when bit-packing breaks compiler fusion (`W4A16`) or explicit DMA pipelining beats XLA's reduction schedule (`RMSNorm` on TPU: **1.36×**).
- **Single-client `libtpu` deadlocks forced a zero-SDK parent loop:** Importing `jax` in the evolution harness grabs the TPU device lock and crashes child verifier processes. Keeping `evolve.py` pure Python and running profiling + verification in short-lived subprocesses avoids driver deadlocks cleanly.

## Architecture

```text
evolve.py  (pure Python — zero torch / triton / jax imports)
   │  Gemini mutation + roofline diagnosis + PROGRESS_*.md memory
   ▼
silicon.py  (subprocess wall: BASELINE_JSON + VERIFY_JSON)
   ├──▶ verify.py         ──▶ NVIDIA GPU  (Triton / CUDA+PTX)
   ├──▶ tpu/verify_tpu.py ──▶ Cloud TPU   (JAX Pallas / Mosaic)
   └──▶ <chip>/verify.py  ──▶ Any future custom ASIC / NPU
```

Every candidate must pass 5 anti-cheat stages (AST fallback blocker, smoke test, multi-shape incl. `M=1` & odd dims, overflow edge cases, determinism). Targeting a new chip is one verifier script plus one `SiliconTarget` entry in `silicon.py`.

## Reproduce

```bash
git clone https://github.com/utsav1033/triton-evo-agent.git
cd triton-evo-agent

# Benchmark verified winners
python bench_all.py                  # NVIDIA GPU (T4 / L4 / A100 / H100)
python tpu/bench_tpu.py              # Cloud TPU v5e/v6e (70B scale, clears ~45us floor)
python tpu/bench_tpu.py --scale 8b   # Cloud TPU (T4-matched shapes)

# Run autonomous kernel evolution (auto-detects GPU vs TPU)
pip install -q -U "google-genai>=2.34.0,<3"
export GEMINI_API_KEY="your_key"
python evolve.py --op w4a16 --gens 3 --cands 2
```

## Repo Map

- `evolve.py` — Pure-Python evolutionary loop (never imports `torch`, `triton`, or `jax`).
- `silicon.py` — Backend registry (`triton_gpu`, `pallas_tpu`), subprocess wall, roofline bottleneck diagnoser.
- `verify.py` / `tpu/verify_tpu.py` — 5-stage anti-cheat verifiers & hardware benchmarks.
- `ops/` — Ground-truth `float32`-accumulated references and exact HBM byte calculators.
- `winners/` — Verified Triton, CUDA+PTX, and JAX Pallas winning kernels.
- `PROGRESS_*.md` & `LOOP.md` — Per-generation experiment logs, dead ends, and silicon notes.
