# PROGRESS: rmsnorm (Tesla T4, sm_75)
GOAL: beat eager (0.7476 ms) & torch.compile (0.0745 ms) toward roofline (0.0525 ms, >= 85% peak BW)
BEST: 0.0738 ms (71.1% peak BW, 227.6 GB/s, 10.1x vs Eager, 1.01x vs compile) -> winners/winning_rmsnorm.py
TRIED:
- G1 (single-pass evict_first x + evict_last weight, warps=4/8/16): PASS 0.0738 ms (71.1% peak BW) -> NEW BEST
- G2 (dropped evict_first on x, added max_contiguous + 1/N): PASS 0.0746 ms (70.3% peak BW, slower)
- G3 (restored evict_first on x + 1/N + zero-copy wrapper): PASS 0.0737-0.0738 ms (71.1-71.2% peak BW) -> LOCKED IN
DEAD ENDS:
- Removing evict_first on streaming x regressed T4 latency (0.0738 -> 0.0746 ms) because streaming x evicted the 8 KB weight vector from T4's 4 MB L2 cache.
NEXT: benchmark winners/winning_rmsnorm.py on A100 (sm_80) and compare % peak HBM BW.
NEVER: torch.nn.functional, torch.matmul, @, mean/rsqrt/silu host fallbacks, in-place input mutation
