"""Verify and benchmark all 3 winning kernels vs Eager PyTorch, torch.compile, and GPU roofline."""

from pathlib import Path
import torch
import triton

from hw_profile import achieved_bw_gbps, get_gpu_profile, roofline_ms
from ops import AVAILABLE_OPS, get_op
from verify import verify_kernel


def _bench_compile(op, args, kwargs) -> float | None:
    try:
        fn = torch.compile(op.reference)
        fn(*args, **kwargs)
        torch.cuda.synchronize()
        return float(triton.testing.do_bench(lambda: fn(*args, **kwargs)))
    except Exception:
        return None


def main() -> None:
    prof = get_gpu_profile(0)
    bw_str = f"{prof.peak_hbm_bw_gbps:.0f} GB/s" if prof.peak_hbm_bw_gbps else "Unknown"
    print(f"GPU: {prof.name} ({prof.arch}) | SMs: {prof.sm_count} | SRAM/block: {prof.sram_per_block_kb} KB | Peak BW: {bw_str}\n")
    print("| Op | Roofline | Eager PyTorch | `torch.compile` | Evolved Triton | Speedup vs Compile | % Peak HBM BW | Status |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")

    for op_name in AVAILABLE_OPS:
        op = get_op(op_name)
        b_args, b_kwargs = op.bench_inputs(device="cuda", dtype=op.DEFAULT_DTYPE)
        nbytes = op.total_bytes(*b_args, **b_kwargs)
        floor = roofline_ms(nbytes, prof.peak_hbm_bw_gbps)
        eager = float(triton.testing.do_bench(lambda: op.reference(*b_args, **b_kwargs)))
        comp = _bench_compile(op, b_args, b_kwargs)

        kpath = Path("winners") / f"winning_{op_name}.py"
        if not kpath.exists():
            print(f"| **{op_name}** | {floor:.4f} ms | {eager:.4f} ms | {comp:.4f} ms | — | — | — | MISSING |")
            continue

        res = verify_kernel(kpath, op_name, device="cuda", bench=True)
        if not res.passed or res.latency_ms is None:
            print(f"| **{op_name}** | {floor:.4f} ms | {eager:.4f} ms | {comp:.4f} ms | FAIL | — | — | {res.failed_stage}: {res.message} |")
            continue

        ms = res.latency_ms
        gbps = achieved_bw_gbps(nbytes, ms)
        pct = f"{100.0 * gbps / prof.peak_hbm_bw_gbps:.1f}%" if prof.peak_hbm_bw_gbps else "N/A"
        spd = f"{comp / ms:.2f}x" if comp else "N/A"
        comp_s = f"{comp:.4f} ms" if comp else "N/A"
        floor_s = f"{floor:.4f} ms" if floor else "N/A"
        print(f"| **{op_name}** | {floor_s} | {eager:.4f} ms | {comp_s} | **{ms:.4f} ms** | **{spd}** | **{pct}** ({gbps:.1f} GB/s) | PASS (err={res.max_abs_err:.2e}) |")


if __name__ == "__main__":
    main()
