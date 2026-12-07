# Silicon-Aware LLM Decode Kernel Harness (v2)

A minimal, silicon-aware Level 4 evolutionary harness that auto-profiles the active CUDA GPU, computes each op's theoretical HBM bandwidth roofline, runs untrusted kernels behind a 5-stage anti-cheat subprocess wall, tracks disk memory in `PROGRESS_<op>.md`, and evolves custom **OpenAI Triton** kernels for the 3 core memory-bound LLM decode ops: **`RMSNorm`**, **`SwiGLU`**, and **`W4A16 GEMV`**.

## Repo Layout

- `LOOP.md` — Levels 1–4 harness & loop contract (walls, `GREEN` check, `EXPECTED/SAW/DEAD ENDS` feedback, hard exits).
- `hw_profile.py` — Queries `torch.cuda.get_device_properties(0)`, maps known GPUs (`T4`, `L4`, `A100`, `H100`, `RTX PRO 6000 / G4`, `RTX 4090`) to peak HBM/GDDR bandwidth, and formats the roofline prompt block.
- `verify.py` — 5-stage anti-cheat verification gate + isolated `--bench --json` subprocess runner (static AST/regex fallback blocker, smoke metadata/accuracy, multi-shape sweep incl. non-pow2 dims, numerical stability edge cases, determinism + no input mutation).
- `ops/` — Ground-truth PyTorch references (`float32` accumulation), minimum HBM byte calculators, and test suites:
  - `ops/rmsnorm.py`
  - `ops/swiglu.py`
  - `ops/w4a16.py`
- `evolve.py` — CLI Level 4 evolutionary loop using `google-genai`, persistent `PROGRESS_<op>.md` disk memory (auto-resumes after Colab disconnects), isolated `verify.py` subprocess execution, winners in `winners/winning_<op>.py`, and full logs in `results.tsv`.

## Quickstart (Google Colab T4 / L4 / A100 / G4 or any CUDA GPU)

```bash
git clone https://github.com/utsav1033/triton-evo-agent.git
cd triton-evo-agent
pip install -q -U "google-genai>=2.34.0,<3"   # pins <3 to avoid Colab google-adk/auth conflicts

export GEMINI_API_KEY="your_api_key_here"

# Check detected silicon & roofline
python hw_profile.py

# Evolve kernels (auto-resumes from PROGRESS_<op>.md; pass --fresh to reset)
python evolve.py --op rmsnorm --gens 3 --cands 2
python evolve.py --op swiglu  --gens 3 --cands 2
python evolve.py --op w4a16   --gens 5 --cands 2
```

> **Tip:** To polish a winning kernel with a heavier model, pass `--seed winners/winning_w4a16.py --model gemini-4-neon`. For Vertex AI Express Mode keys (`AQ.`), add `--vertexai` (or `export GOOGLE_GENAI_USE_VERTEXAI=true`).

## Cross-Silicon Benchmark Summary

### 1. NVIDIA Tesla T4 (`sm_75`, 40 SMs, 320 GB/s Peak GDDR6 — OpenAI Triton)

| Op | Eager PyTorch | `torch.compile` | Evolved Triton | % Peak HBM BW |
|---|---:|---:|---:|---:|
| **RMSNorm** (`1024×4096`, fp16) | 0.7476 ms | 0.0745 ms | **0.0738 ms** *(10.1× vs Eager, 1.01× vs compile)* | **71.1%** *(227.6 GB/s)* |
| **SwiGLU** (`256×14336`, fp16) | 0.6152 ms | 0.0910 ms | **0.0908 ms** *(6.8× vs Eager, 1.00× vs compile)* | **75.8%** *(242.5 GB/s)* |
| **W4A16 GEMV** (`1×4096×4096`, w4a16) | 2.9719 ms | 0.6566 ms | **0.0544 ms** *(54.5× vs Eager, **12.08× vs compile**)* | **48.3%** *(154.7 GB/s)* |

*(All 3 GPU winning kernels in `winners/` pass all 5 stages of `verify.py` and reproduce via `python bench_all.py`.)*

### 2. Google Cloud TPU `v5e-1` (`TPU v5 lite`, 128×128 MXU, 128 MB VMEM, 819 GB/s Peak HBM — JAX Pallas)

| Op | Roofline | Eager JAX | `jax.jit` (XLA) | Custom Pallas | % Peak HBM BW |
|---|---:|---:|---:|---:|---:|
| **RMSNorm** (`4096×8192`, bf16) | 0.1639 ms | 2.2536 ms | 0.2841 ms | **0.2082 ms** *(10.8× vs Eager, **1.36× vs XLA**)* | **78.7%** *(644.7 GB/s)* |
| **SwiGLU** (`2048×14336`, bf16) | 0.2151 ms | 2.2454 ms | 0.2628 ms | **0.2647 ms** *(8.5× vs Eager, 0.99× vs XLA)* | **81.3%** *(665.5 GB/s)* |
| **W4A16 GEMV** (`1×8192×28672`, w4a16) | 0.1436 ms | 20.0859 ms | 0.6732 ms | **0.2324 ms** *(**86.4× vs Eager, 2.90× vs XLA**)* | **61.8%** *(506.0 GB/s)* |

*(Reproduce on any Colab/GCP TPU via `python tpu/bench_tpu.py`. Detailed per-generation hardware logs and dead ends are tracked in `PROGRESS_<op>.md` and `PROGRESS_tpu_v5e.md`.)*
