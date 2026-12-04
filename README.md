# Autonomous W4A16 Triton Kernel Optimizer

An evolutionary LLM agent that automatically generates, mathematically verifies (`torch.allclose`), and benchmarks custom **OpenAI Triton** kernels for 4-bit weight-only matrix-vector multiplication (**W4A16 GEMV**)—the core memory-bandwidth bottleneck in single-token LLM decoding.

Running on a single **NVIDIA T4 GPU** (Google Colab), the agent evolved a verified kernel that runs **3.26× faster than NVIDIA's native FP16 cuBLAS** and **47.92× faster than naive PyTorch**.

## Benchmark Results (NVIDIA T4, `K=4096, N=4096`, `batch=1`)

| Implementation | Latency (ms) | Speedup vs. PyTorch | Speedup vs. cuBLAS FP16 | Effective Bandwidth |
|---|---:|---:|---:|---:|
| Naive PyTorch W4A16 (unfused) | 2.6764 ms | 1.00× | 0.07× | — |
| NVIDIA cuBLAS FP16 (`x @ w_fp16`) | 0.1821 ms | 14.70× | 1.00× | — |
| **Agent-Evolved Triton W4A16** | **0.0559 ms** | **47.92×** | **3.26×** | **150.5 GB/s** *(T4 peak: 320 GB/s)* |

*(Theoretical maximum speedup of 4-bit over 16-bit memory-bound GEMV is 4.0×.)*

## How the Agent Loop Works

1. **Generate / Mutate:** Prompts Gemini (`gemini-2.5-pro` with fallback) to write or optimize a Triton W4A16 GEMV kernel targeting the T4 architecture.
2. **Compile & Verify:** Writes each candidate to a temporary `.py` file for `@triton.jit` compilation, then checks output shapes and numerical accuracy against a ground-truth PyTorch reference (`rtol=2e-2, atol=2e-2`).
3. **Benchmark & Evolve:** Times passing kernels with `triton.testing.do_bench`. Broken kernels feed their tracebacks back into the next prompt; faster kernels become the new parent for the next generation (5 generations × 2 candidates).

## Key Optimizations Discovered by the Agent

Without manual intervention, the winning kernel (`winning_kernel.py`) combined four GPU systems optimizations:
* **Register-Level 4-Bit Unpacking:** Loads packed `int32` weights (8× 4-bit weights per word) and unpacks them directly inside registers/SRAM, eliminating ~400 MB of intermediate HBM traffic.
* **Algebraic Hoisting:** Factors out the zero-point offset (`-8.0`) from the inner loop via $\sum (u - 8)x = \sum (u \cdot x) - 8\sum x$, avoiding millions of redundant subtractions.
* **Split-K Parallelism (`SPLIT_K = 16`):** Slices the reduction dimension into 16 parallel chunks to saturate the T4's Streaming Multiprocessors during batch-1 decode, followed by a lightweight reduction kernel.
* **L2 Cache Eviction Hints & Autotuning:** Uses `evict_last` to pin the reused activation vector `x` in L2 cache, `evict_first` to stream `qweight` without cache pollution, and `@triton.autotune` across 8 tile/warp configurations.

## Quickstart

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"
python evolve.py
