# Silicon-Aware LLM Decode Kernel Harness (v2)

A minimal, silicon-aware evolutionary harness that auto-profiles the active CUDA GPU, computes each op's theoretical HBM bandwidth roofline, enforces a 5-stage anti-cheat verification gate, and evolves custom **OpenAI Triton** kernels for the 3 core memory-bound LLM decode ops: **`RMSNorm`**, **`SwiGLU`**, and **`W4A16 GEMV`**.

## Repo Layout

- `hw_profile.py` — Queries `torch.cuda.get_device_properties(0)`, maps known GPUs (`T4`, `L4`, `A100`, `H100`, `RTX 4090`) to peak HBM bandwidth, and formats the roofline prompt block.
- `verify.py` — 5-stage anti-cheat verification gate (static AST/regex fallback blocker, smoke metadata/accuracy, multi-shape sweep incl. non-pow2 dims, numerical stability edge cases, determinism + no input mutation).
- `ops/` — Ground-truth PyTorch references (`float32` accumulation), minimum HBM byte calculators, and test suites:
  - `ops/rmsnorm.py`
  - `ops/swiglu.py`
  - `ops/w4a16.py`
- `evolve.py` — CLI evolutionary loop using `google-genai`, benchmarking via `triton.testing.do_bench`, saving winners to `winners/winning_<op>.py`, and appending runs to `results.tsv`.

## Quickstart (Google Colab T4 or any CUDA GPU)

```bash
git clone https://github.com/utsav1033/triton-evo-agent.git
cd triton-evo-agent
pip install -U "google-genai>=2.34.0"   # torch & triton are preinstalled on Colab

export GEMINI_API_KEY="your_api_key_here"

# Check detected silicon & roofline
python hw_profile.py

# Evolve kernels (defaults to gemini-4-hydrogen; pass --model gemini-4-neon if billed)
python evolve.py --op rmsnorm --gens 3 --cands 2
python evolve.py --op swiglu  --gens 3 --cands 2
python evolve.py --op w4a16   --gens 5 --cands 2
```

> **Tip:** To polish a winning kernel with a heavier model, pass `--seed winners/winning_w4a16.py --model gemini-4-neon`. For Vertex AI Express Mode keys (`AQ.`), add `--vertexai` (or `export GOOGLE_GENAI_USE_VERTEXAI=true`).

## Benchmark Summary (NVIDIA T4 — `sm_75`, 40 SMs, 320 GB/s Peak HBM)

| Op | Eager PyTorch | `torch.compile` | Evolved Triton | % Peak HBM BW |
|---|---:|---:|---:|---:|
| **RMSNorm** (`1024×4096`, fp16) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **SwiGLU** (`256×14336`, fp16) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **W4A16 GEMV** (`1×4096×4096`, w4a16) | _TBD_ | _TBD_ | _TBD_ *(v1: 0.0559 ms)* | _TBD_ *(v1: 47.0%)* |

*(Run the 3 `evolve.py` commands on Colab T4 and populate this table from `results.tsv`.)*
