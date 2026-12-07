# PROGRESS: w4a16 (Tesla T4, sm_75)
GOAL: beat eager (2.9719 ms) & torch.compile (0.6566 ms) toward roofline (0.0263 ms, >= 85% peak BW)
BEST:
- Triton:   0.0543-0.0546 ms (48.2-48.4% peak BW, 154.9 GB/s, 54.4x vs Eager, 12.09x vs compile) -> winners/winning_w4a16.py
- CUDA+PTX: 0.0620 ms (42.4% peak BW, 135.8 GB/s, Gen 3 HFMA2 ready to test) -> winners/winning_w4a16_cuda.py
TRIED:
- Triton G1 (SPLIT_K=16, BLOCK_NP=32 128B loads, int32 shifts, 8 stores): PASS 0.0547 ms (48.1% peak BW) -> NEW BEST
- Triton G2 (SPLIT_K=8, tl.interleave epilogue, uint32 bitcast): PASS 0.0567 ms (46.4% peak BW, slower)
- Triton G3 (SPLIT_K=16, BLOCK_K=32 only, tl.interleave, BLOCK_N=512 reducer): PASS 0.0779 ms (33.8% peak BW, regressed)
- Triton G4 (dropped BLOCK_NP=32, added BLOCK_K=256, uint32 bitcast): PASS 0.0914 ms (28.8% peak BW, regressed)
- Triton G5 (restored int32 + BLOCK_NP=32/64 128B/256B tiles, SPLIT_K=16): PASS 0.0543-0.0546 ms (48.4% peak BW) -> NEW BEST
- CUDA+PTX G1 (single-launch dim3(8,32), 32-bit loads, lop3+hsub2->fp32): PASS 0.0733 ms (35.9% peak BW)
- CUDA+PTX G2 (Split-K=10, 128-bit uint4 loads, acc[32], 160 exact blocks): PASS 0.0620 ms (42.4% peak BW) -> NEW CUDA BEST
- CUDA+PTX G3 (dim3(32,8) 100% occupancy, lop3+HFMA2 FP16x2 SIMD, cached workspace): PUSHED (pending A100/T4 bench)
DEAD ENDS:
- Triton BLOCK_NP < 32 (8 or 16) breaks 128B GDDR6 cache-line coalescing (0.0546 -> 0.0914 ms).
- Triton 3-stage tl.interleave adds shared-memory barriers on T4.
- Triton SPLIT_K=8 under-saturates T4's 40 SMs vs SPLIT_K=16 (0.0547 -> 0.0567 ms).
- Reducer BLOCK_N=512 only launches 8 blocks on N=4096 (leaving 32/40 T4 SMs idle).
- CUDA G1 32-bit loads + 64 blocks on 40 SMs caused 40% tail-wave waste (0.0733 ms).
- CUDA G2 acc[32] (~72 regs/thread) throttled Turing SM occupancy to ~37% (0.0620 ms).
NEXT: run bench_all.py on A100 (sm_80, 108 SMs) to benchmark Triton G5 + CUDA+PTX G3 HFMA2, then tune SPLIT_K for 108 SMs if needed.
NEVER: torch.nn.functional, torch.matmul, @, mean/rsqrt/silu host fallbacks, in-place input mutation
