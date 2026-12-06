# LOOP.md — Levels 1–4 Harness & Loop Contract

This repository implements a strict **Level 4** autonomous optimization loop:
- **Harness (L1–L2)** = what the agent CAN do (environment, disk memory, hard walls)
- **Loop (L3–L4)** = what is actually TRUE (deterministic check, convergent feedback, hard exits)

## Level 2 — Memory & Walls
- **Disk Memory (`PROGRESS_<op>.md`)**: Stores `GOAL`, `BEST`, `TRIED`, `DEAD ENDS`, `NEXT`, and `NEVER` outside the LLM context window. Re-running `evolve.py` resumes automatically from disk (pass `--fresh` to reset).
- **Subprocess Wall**: Every candidate is verified and benchmarked inside an isolated child process (`verify.py --bench --json`) with a hard `--timeout` (default `60s`). A CUDA illegal memory access or hang cannot kill the outer loop.
- **Static Wall**: Stage 1 AST/regex runs *before* importing candidate code, blocking PyTorch fallbacks (`torch.nn.*`, `torch.matmul`, `@`, etc.) and `ops.*` imports.
- **Write Fence**: Candidates run from temp files; `winners/winning_<op>.py` is updated only when a candidate passes all 5 stages and beats `BEST`.

## Level 3 — Check (`GREEN` Contract)
A candidate is `GREEN` only when **all 5 deterministic stages** in `verify.py` pass:
1. `1_static_ast` — Real `@triton.jit`/`@triton.autotune` kernel + grid launch; zero PyTorch fallbacks.
2. `2_smoke` — Exact shape, dtype, device match, finite values, and `torch.allclose`.
3. `3_multi_shape` — Single-token decode (`M=1`), batched decode, and non-power-of-two/odd hidden dims.
4. `4_edge_cases` — Zero inputs, near-zero variance, fp16-overflow stress tests (`float32` accum), nibble bounds.
5. `5_determinism` — Bit-exact identical outputs across runs + zero in-place input mutation.

## Level 4 — Convergent Feedback & Hard Exits
Every prompt is structured as:
- `EXPECTED`: roofline latency floor + target `% peak HBM BW`
- `SAW`: exact failing stage + diagnostic error, or measured latency + `% peak HBM BW`
- `FENCE`: single Python module implementing only the op's required signature
- `DEAD ENDS`: prior failed or slower attempts so the loop does not retry them

**Hard Exits (stops immediately instead of burning budget):**
1. **Target reached** — achieved `>= --target-bw` (default `85%` peak HBM BW).
2. **Same `SAW` twice** — identical failure repeats twice in a row → stop and escalate.
3. **Budget spent** — `gens × cands` exhausted.
