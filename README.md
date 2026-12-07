# triton-evo-agent

Writing and evolving custom LLM decode kernels (`RMSNorm`, `SwiGLU`, `W4A16 GEMV`) across two completely different chips — **NVIDIA T4 (OpenAI Triton + CUDA/PTX)** and **Google Cloud TPU v5e-1 (JAX Pallas / Mosaic)** — behind a strict 5-stage anti-cheat verifier and exact HBM bandwidth rooflines.

No comparisons against slow eager mode dressed up as wins: every kernel is measured against **`torch.compile`** (GPU) or **`jax.jit` XLA** (TPU) and checked against theoretical peak memory bandwidth.

## Results

### Google Cloud TPU `v5e-1` (`TPU v5 lite`, 128×128 MXU, 128 MB VMEM, 819 GB/s HBM) — JAX Pallas

| Op | Shape | Roofline | Eager JAX | `jax.jit` (XLA) | Custom Pallas | vs XLA | % Peak HBM BW | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **RMSNorm** | `4096×8192` (bf16) | 0.1639 ms | 2.2536 ms | 0.2841 ms | **0.2082 ms** | **1.36×** | **78.7%** (644.7 GB/s) | PASS (`err=0.00e+00`) |
| **SwiGLU** | `2048×14336` (bf16) | 0.2151 ms | 2.2454 ms | 0.2628 ms | **0.2647 ms** | **0.99×** | **81.3%** (665.5 GB/s) | PASS (`err=0.00e+00`) |
| **W4A16 GEMV** | `1×8192×28672` (w4a16) | 0.1436 ms | 20.0859 ms | 0.6732 ms | **0.2324 ms** | **2.90×** *(86.4× Eager)* | **61.8%** (506.0 GB/s) | PASS (`err=6.25e-02`) |

### NVIDIA Tesla T4 (`sm_75`, 40 SMs, 320 GB/s GDDR6) — OpenAI Triton & CUDA+PTX

| Op | Shape | Roofline | Eager PyTorch | `torch.compile` | Custom Kernel | vs Compile | % Peak HBM BW | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **RMSNorm (Triton)** | `1024×4096` (fp16) | 0.0525 ms | 0.7372 ms | 0.0745 ms | **0.0738 ms** | **1.01×** | **71.0%** (227.3 GB/s) | PASS (`err=3.91e-03`) |
| **SwiGLU (Triton)** | `256×14336` (fp16) | 0.0688 ms | 0.6151 ms | 0.0909 ms | **0.0908 ms** | **1.00×** | **75.8%** (242.5 GB/s) | PASS (`err=1.95e-03`) |
| **W4A16 (Triton)** | `1×4096×4096` (w4a16) | 0.0263 ms | 2.9631 ms | 0.6567 ms | **0.0544 ms** | **12.08×** *(54.5× Eager)* | **48.3%** (154.7 GB/s) | PASS (`err=3.91e-03`) |
| **W4A16 (CUDA+PTX)** | `1×4096×4096` (w4a16) | 0.0263 ms | 2.9631 ms | 0.6567 ms | **0.0657 ms** | **9.99×** *(45.1× Eager)* | **40.0%** (128.0 GB/s) | PASS (`err=1.61e-02`) |

## What Actually Mattered (and What Didn't)

- **TPU `W4A16` jumped `0.3501 ms -> 0.2324 ms` (`1.92× -> 2.90×` XLA) from one hardware detail:** `u4.astype(jnp.float32)` on `uint32` triggers multi-instruction unsigned-to-float software emulation on TPU VPU. Since 4-bit nibbles are `0..15` (always non-negative), casting `u4.astype(jnp.int32).astype(jnp.float32)` hits the single-cycle native `V_CVT_S32_F32` instruction. Pairing that with `bk=1024, bnp=128` kept the 8-nibble accumulator at `32 KB` (8 of 32 VREGs) instead of spilling the `128 KB` VREG file.
- **Small GPU shapes lie on TPU:** T4 shapes (`8–22 MB`) have `10–27 µs` rooflines on an `819 GB/s` TPU — below Colab Python's `~45–60 µs` async dispatch floor, so timing them just measures Python. Sizing to Llama-3-70B shapes (`117–176 MB`, `0.14–0.22 ms` rooflines) hides host dispatch cleanly.
- **On simple streaming ops (`RMSNorm`, `SwiGLU`), modern compilers are already tough:** `torch.compile` on T4 and XLA on TPU already hit `70–81%` peak BW. Custom kernels win big when quantization/bit-packing breaks compiler fusion (`W4A16`: **12.08×** on T4, **2.90×** on TPU) or where explicit DMA pipelining beats XLA's reduction schedule (`RMSNorm` on TPU: **1.36×**).
- **Hand-written CUDA+PTX (`lop3.b32` + `HFMA2`) lost to Triton on T4 (`0.0657` vs `0.0544 ms`):** without offline weight repacking (like Marlin), raw C++ doesn't magically beat a well-pipelined Triton kernel with `BLOCK_NP=32` (exact 128-byte GDDR6 cache line) + `SPLIT_K=16`.
- **Single-client TPU drivers deadlock if you import `jax` in the parent loop:** keeping `evolve.py` vendor-SDK-free and running profiling + verification in short-lived subprocesses (`BASELINE_JSON` / `VERIFY_JSON`) avoids `libtpu` device-lock crashes cleanly.

## Reproduce

```bash
git clone https://github.com/utsav1033/triton-evo-agent.git
cd triton-evo-agent

# NVIDIA GPU (T4 / L4 / A100 / H100):
python bench_all.py

# Google Cloud TPU (v5e / v6e):
python tpu/bench_tpu.py              # Llama-70B shapes (clears ~45us host dispatch floor)
python tpu/bench_tpu.py --scale 8b   # T4-matched shapes
```

To run the autonomous evolution loop (auto-detects GPU vs TPU):

```bash
pip install -q -U "google-genai>=2.34.0,<3"
export GEMINI_API_KEY="your_key"
python evolve.py --op w4a16 --gens 3 --cands 2
```

## Repo Map

- `evolve.py` — Pure-Python evolution loop (never imports `torch`, `triton`, or `jax`).
- `silicon.py` — Backend registry (`triton_gpu`, `pallas_tpu`), subprocess wall, roofline bottleneck diagnoser.
- `verify.py` / `tpu/verify_tpu.py` — 5-stage anti-cheat gates (AST fallback blocker, smoke, multi-shape incl. `M=1` & odd dims, overflow edge cases, determinism).
- `ops/` — Ground-truth `float32`-accumulated references and HBM byte calculators.
- `winners/` — Verified Triton, CUDA+PTX, and JAX Pallas winning kernels.
- `PROGRESS_*.md` & `LOOP.md` — Per-generation logs, hypotheses, and dead ends.
