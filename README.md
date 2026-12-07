# Silicon-Agnostic LLM Decode Kernel Harness

A minimal, **silicon-agnostic** Level 4 evolutionary kernel harness targeting any inference accelerator (**NVIDIA GPUs via OpenAI Triton**, **Google Cloud TPUs via JAX Pallas**, or **any custom inference ASIC** via a 2-step backend plugin).

`evolve.py` never imports `torch`, `triton`, or `jax` — it auto-detects the active chip, measures baselines and verifies untrusted candidates behind an isolated subprocess wall (so single-client drivers like TPU `libtpu`/PJRT never lock), auto-calibrates problem sizes above the chip's host dispatch floor, classifies hardware bottlenecks (`HBM_WALL`, `COMPUTE_OR_SPILL_BOUND`, `DISPATCH_BOUND`, `LOWERING_CONSTRAINT`), and persists silicon-scoped disk memory (`PROGRESS_<op>_<chip>.md`).

## Repo Layout

- `LOOP.md` — Levels 1–4 harness contract (subprocess wall, `EXPECTED / SAW / DIAGNOSIS / DEAD ENDS`, hard exits).
- `silicon.py` — Silicon-agnostic backend registry (`BACKENDS`), zero-SDK hardware detection, subprocess wall, and roofline bottleneck diagnoser. **To add a custom inference chip:** add `verify_<chip>.py` emitting `BASELINE_JSON` + `VERIFY_JSON`, and register 1 `SiliconTarget` entry.
- `evolve.py` — Pure-Python silicon-agnostic evolutionary loop (`--op`, `--backend auto|triton_gpu|pallas_tpu`, `--scale auto|70b|8b`).
- **NVIDIA GPU backend (`triton_gpu`):** `hw_profile.py`, `verify.py`, `ops/{rmsnorm,swiglu,w4a16}.py`, `bench_all.py`, `winners/winning_*.py`.
- **Google TPU backend (`pallas_tpu`):** `tpu/hw_profile_tpu.py`, `tpu/verify_tpu.py`, `tpu/pallas_kernels.py`, `tpu/bench_tpu.py`, `winners/pallas_tpu/winning_*.py`.

## Quickstart (Works Identically on NVIDIA GPU or Google Cloud TPU)

```bash
git clone https://github.com/utsav1033/triton-evo-agent.git
cd triton-evo-agent
pip install -q -U "google-genai>=2.34.0,<3"

# Verify & benchmark all winners on active silicon:
python bench_all.py          # NVIDIA GPU (Triton + CUDA/PTX)
python tpu/bench_tpu.py      # Google Cloud TPU (JAX Pallas)

# Run autonomous silicon-agnostic evolution (auto-detects GPU vs TPU):
export GEMINI_API_KEY="your_api_key_here"
python evolve.py --op w4a16 --gens 3 --cands 2
```

> **Tip:** Pass `--backend triton_gpu` or `--backend pallas_tpu` to override auto-detection, `--seed winners/pallas_tpu/winning_w4a16.py` to polish an existing winner, or `--vertexai` for Vertex AI Express Mode keys.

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
