# PROGRESS: swiglu (Tesla T4, sm_75)
GOAL: beat eager (0.6152 ms) & torch.compile (0.0910 ms) toward roofline (0.0688 ms, >= 85% peak BW)
BEST: 0.0908 ms (75.8% peak BW, 242.5 GB/s, 6.8x vs Eager, 1.00x vs compile) -> winners/winning_swiglu.py
TRIED:
- G1 (BLOCK_SIZE=1024..4096, evict_first): PASS 0.0961 ms (71.6% peak BW, slower than compile 0.0909 ms)
- G2 (dropped evict_first, BLOCK_SIZE=256..1024, warps=2/4/8): PASS 0.0931 ms (73.9% peak BW) -> NEW BEST
- G4 (BLOCK_SIZE=128..1024, num_warps=4, zero-copy wrapper): PASS 0.0908 ms (75.8% peak BW, matches/beats compile) -> LOCKED IN
DEAD ENDS:
- Large BLOCK_SIZE (2048-4096) with evict_first hurt T4 occupancy (0.0961 ms vs 0.0908 ms).
- num_warps=2 with BLOCK_SIZE=512 plateaued at 0.0931 ms; num_warps=4 with BLOCK_SIZE=128/256 hit 0.0908 ms.
NEXT: benchmark winners/winning_swiglu.py on A100 (sm_80) and compare % peak HBM BW.
NEVER: torch.nn.functional, torch.matmul, @, mean/rsqrt/silu host fallbacks, in-place input mutation
