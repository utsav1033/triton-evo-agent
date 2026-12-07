"""Blind empirical micro-prober for NVIDIA CUDA GPU (OpenAI Triton).

Discovers 4 hardware cliffs without any hardcoded chip answers:
  1. Kernel launch / dispatch floor (empty Triton kernel via CUDA events)
  2. Sustained HBM/GDDR copy ceiling + block-size burst knee + strided penalty
  3. Dtype cast throughput matrix (compute-resident 32-rep cast loop)
  4. Register spill cliff (live per-block fp32 accumulator sweep + Triton n_regs/n_spills metadata)
"""

import json
import re
import torch
import triton
import triton.language as tl

from hw_profile import get_gpu_profile


@triton.jit
def _noop_kernel():
    pass


@triton.jit
def _copy_kernel(in_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(in_ptr + offs, mask=mask, eviction_policy="evict_first")
    tl.store(out_ptr + offs, x, mask=mask)


@triton.jit
def _strided_copy_kernel(in_ptr, out_ptr, rows, cols, BLOCK_R: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs = r_offs * cols + pid_c
    mask = r_offs < rows
    x = tl.load(in_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)


@triton.jit
def _cast_kernel(in_ptr, out_ptr, n_elements, DST_IS_FP16: tl.constexpr, BLOCK: tl.constexpr, REPS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    cur = tl.load(in_ptr + offs, mask=mask)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for _ in range(REPS):
        c = cur.to(tl.float16) if DST_IS_FP16 else cur.to(tl.float32)
        acc += c.to(tl.float32)
        cur = (cur + 1).to(cur.dtype)
    tl.store(out_ptr + offs, acc.to(tl.float16), mask=mask)


def probe_dispatch() -> dict:
    """Probe 1: Empty Triton kernel floor via CUDA hardware events."""
    ms = float(triton.testing.do_bench(lambda: _noop_kernel[(1,)]()))
    return {"dispatch_ms": round(ms, 5), "dispatch_us": round(ms * 1000.0, 2), "min_bench_ms": round(3.0 * ms, 4)}


def probe_hbm_burst() -> dict:
    """Probe 2: Streaming fp16 copy (64 MB in + 64 MB out = 128 MB, 32x T4 L2) across BLOCK sizes + strided."""
    n_elems = 33_554_432  # 64 MB fp16 -> 128 MB R+W
    x = torch.ones(n_elems, device="cuda", dtype=torch.float16)
    y = torch.empty_like(x)
    total_bytes = 2 * x.numel() * x.element_size()

    rows = []
    for blk in (64, 128, 256, 512, 1024, 2048, 4096):
        grid = (triton.cdiv(n_elems, blk),)
        ms = float(triton.testing.do_bench(lambda: _copy_kernel[grid](x, y, n_elems, BLOCK=blk)))
        gbps = (total_bytes / (ms * 1e-3)) / 1e9
        rows.append({
            "label": f"coalesced_B{blk}", "block": blk, "tile_kb": round((blk * 2) / 1024.0, 3),
            "ms": round(ms, 4), "gbps": round(gbps, 1),
        })

    # Strided (column-major access on 4096x8192) to expose uncoalesced cache-line cliff.
    rows_m, cols_n = 4096, 8192
    xs = x.view(rows_m, cols_n)
    ys = y.view(rows_m, cols_n)
    ms_s = float(triton.testing.do_bench(lambda: _strided_copy_kernel[(cols_n, rows_m // 256)](xs, ys, rows_m, cols_n, BLOCK_R=256)))
    gbps_s = (total_bytes / (ms_s * 1e-3)) / 1e9
    rows.append({"label": "strided_col_B256", "block": 256, "tile_kb": 0.5, "ms": round(ms_s, 4), "gbps": round(gbps_s, 1)})

    coalesced = [r for r in rows if r["label"].startswith("coalesced")]
    ceiling = max(r["gbps"] for r in coalesced)
    knee = next((r for r in sorted(coalesced, key=lambda r: r["block"]) if r["gbps"] >= 0.90 * ceiling), None)
    return {
        "tensor_mb_rw": round(total_bytes / 1e6, 1),
        "measured_hbm_ceiling_gbps": ceiling,
        "burst_knee_kb": knee["tile_kb"] if knee else None,
        "burst_knee_label": knee["label"] if knee else None,
        "strided_penalty_ratio": round(ceiling / max(gbps_s, 1e-6), 2),
        "sweep": rows,
    }


def probe_cast_matrix() -> dict:
    """Probe 3: Compute-resident dtype cast sweep (32 chained casts/elem)."""
    n_elems = 1_048_576
    reps = 32
    total_casts = n_elems * reps
    out = torch.empty(n_elems, device="cuda", dtype=torch.float16)

    src_types = [
        ("int8", torch.int8, 8),
        ("uint8", torch.uint8, 8),
        ("int16", torch.int16, 16),
        ("int32", torch.int32, 32),
    ]
    # Include uint16 / uint32 when supported by active PyTorch build.
    if hasattr(torch, "uint16"):
        src_types.append(("uint16", torch.uint16, 16))
    if hasattr(torch, "uint32"):
        src_types.append(("uint32", torch.uint32, 32))

    rows = []
    for s_name, s_dt, s_bits in src_types:
        arr = torch.ones(n_elems, device="cuda", dtype=s_dt)
        for d_name, is_fp16 in (("float32", False), ("float16", True)):
            try:
                grid = (triton.cdiv(n_elems, 512),)
                ms = float(triton.testing.do_bench(
                    lambda: _cast_kernel[grid](arr, out, n_elems, DST_IS_FP16=is_fp16, BLOCK=512, REPS=reps)
                ))
                ns_per_m = (ms * 1e6) / (total_casts / 1e6)
                rows.append({
                    "src": s_name, "src_bits": s_bits, "dst": d_name,
                    "status": "OK", "ms": round(ms, 4), "ns_per_M_casts": round(ns_per_m, 1),
                })
            except Exception as exc:
                rows.append({
                    "src": s_name, "src_bits": s_bits, "dst": d_name,
                    "status": "UNSUPPORTED", "error": str(exc).splitlines()[0][:120],
                })

    traps = []
    for r in rows:
        if r["status"] != "OK":
            continue
        peers = [p["ms"] for p in rows if p["status"] == "OK" and p["src_bits"] == r["src_bits"] and p["dst"] == r["dst"]]
        fastest = min(peers)
        ratio = r["ms"] / fastest
        r["ratio_vs_fastest_peer"] = round(ratio, 2)
        if ratio >= 1.40:
            traps.append({"cast": f"{r['src']}->{r['dst']}", "ratio": round(ratio, 2), "ms": r["ms"], "fastest_peer_ms": fastest})

    unsupported = [f"{r['src']}->{r['dst']}" for r in rows if r["status"] == "UNSUPPORTED"]
    return {"reps": reps, "sweep": rows, "emulated_traps": traps, "unsupported_casts": unsupported}


def _make_reg_kernel(n_acc: int):
    """Build a Triton kernel holding n_acc simultaneous per-block fp32 vectors live across 32 steps."""
    lines = [
        "import triton",
        "import triton.language as tl",
        "@triton.jit",
        "def _reg_k(in_ptr, out_ptr, BLOCK: tl.constexpr):",
        "    pid = tl.program_id(0)",
        "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
        "    v = tl.load(in_ptr + offs)",
    ]
    for i in range(n_acc):
        lines.append(f"    a{i} = v + {i * 0.01:.4f}")
    lines.append("    for _ in range(32):")
    for i in range(n_acc):
        nxt = (i + 1) % n_acc
        lines.append(f"        n{i} = a{i} * 0.99 + a{nxt} * 0.01 + v")
    for i in range(n_acc):
        lines.append(f"        a{i} = n{i}")
    sum_expr = " + ".join(f"a{i}" for i in range(n_acc))
    lines.append(f"    tl.store(out_ptr + offs, {sum_expr})")
    ns: dict = {}
    exec("\n".join(lines), ns)
    return ns["_reg_k"]


def probe_register_spill() -> dict:
    """Probe 4: Sweep simultaneously-live fp32 vectors (BLOCK=256, 4 warps -> 2 regs/vec/thread)."""
    grid_n, blk, k_steps = 1024, 256, 32
    x = torch.ones(grid_n * blk, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    counts = [4, 8, 16, 24, 32, 48, 64, 96]

    rows = []
    for n_acc in counts:
        live_kb = n_acc * blk * 4 / 1024.0  # per-CTA live footprint in KB
        try:
            kern = _make_reg_kernel(n_acc)
            compiled = kern[(grid_n,)](x, y, BLOCK=blk, num_warps=4)
            torch.cuda.synchronize()
            n_regs = getattr(compiled, "n_regs", None)
            n_spills = getattr(compiled, "n_spills", None)
            ms = float(triton.testing.do_bench(lambda: kern[(grid_n,)](x, y, BLOCK=blk, num_warps=4)))
            ns_per_acc_step = (ms * 1e6) / (grid_n * k_steps * n_acc)
            rows.append({
                "n_vecs": n_acc, "live_kb": live_kb, "n_regs": n_regs, "n_spills": n_spills,
                "ms": round(ms, 4), "ns_per_acc_step": round(ns_per_acc_step, 2),
            })
        except Exception as exc:
            rows.append({"n_vecs": n_acc, "live_kb": live_kb, "error": str(exc).splitlines()[0][:120]})

    valid = [r for r in rows if "ns_per_acc_step" in r]
    base_pts = [r["ns_per_acc_step"] for r in valid if 4 <= r["n_vecs"] <= 16] or [r["ns_per_acc_step"] for r in valid[:2]]
    base_cost = min(base_pts) if base_pts else 1.0
    cliff = None
    for r in valid:
        r["ratio_vs_base"] = round(r["ns_per_acc_step"] / base_cost, 2)
        spilled = (r.get("n_spills") or 0) > 0
        if cliff is None and (spilled or (r["n_vecs"] > 8 and r["ratio_vs_base"] >= 1.50)):
            cliff = {
                "spill_cliff_kb": r["live_kb"], "spill_cliff_vecs": r["n_vecs"],
                "n_regs": r.get("n_regs"), "n_spills": r.get("n_spills"), "ratio": r["ratio_vs_base"],
            }

    return {"base_ns_per_acc_step": round(base_cost, 2), "spill_cliff": cliff, "sweep": rows}


def main() -> None:
    prof = get_gpu_profile(0)
    chip_slug = re.sub(r"[^a-z0-9]+", "_", prof.name.lower()).strip("_")
    report = {
        "backend": "triton_gpu",
        "chip_name": f"{prof.name} ({prof.arch})",
        "chip_slug": chip_slug,
        "spec_hbm_bw_gbps": prof.peak_hbm_bw_gbps,
        "sm_count": prof.sm_count,
        "sram_per_block_kb": prof.sram_per_block_kb,
        "dispatch": probe_dispatch(),
        "hbm": probe_hbm_burst(),
        "casts": probe_cast_matrix(),
        "registers": probe_register_spill(),
    }
    print(f"PROBE_JSON:{json.dumps(report)}")


if __name__ == "__main__":
    main()
