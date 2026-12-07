"""Verify (smoke, multi-shape sweep, edge cases, determinism) and benchmark Pallas TPU kernels."""

from pathlib import Path
import sys
import time
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tpu.hw_profile_tpu import achieved_bw_gbps, get_tpu_profile, roofline_ms
from tpu.pallas_kernels import (
    bytes_rmsnorm,
    bytes_swiglu,
    bytes_w4a16,
    pallas_rmsnorm,
    pallas_swiglu,
    pallas_w4a16,
    ref_rmsnorm,
    ref_swiglu,
    ref_w4a16,
)

DTYPE = jnp.bfloat16


def _bench_ms(fn, args, warmup: int = 5, iters: int = 100) -> float:
    for _ in range(warmup):
        out = fn(*args)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) * 1000.0 / iters


def _check_all(fn, ref_fn, cases, rtol: float, atol: float) -> tuple[bool, str, float]:
    max_err = 0.0
    for label, args in cases:
        out = fn(*args)
        ref = ref_fn(*args)
        jax.block_until_ready(out)
        if out.shape != ref.shape or out.dtype != ref.dtype:
            return False, f"{label}: metadata mismatch {out.shape}/{out.dtype} vs {ref.shape}/{ref.dtype}", max_err
        if not bool(jnp.all(jnp.isfinite(out))):
            return False, f"{label}: NaN or Inf in output", max_err
        err = float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref.astype(jnp.float32))))
        max_err = max(max_err, err)
        if not bool(jnp.allclose(out.astype(jnp.float32), ref.astype(jnp.float32), rtol=rtol, atol=atol)):
            return False, f"{label}: allclose failed (max_abs_err={err:.3e})", max_err

    # Determinism check on first case
    _, a0 = cases[0]
    o1, o2 = fn(*a0), fn(*a0)
    if not bool(jnp.array_equal(o1, o2)):
        return False, "determinism failed", max_err
    return True, "PASS", max_err


def _make_rmsnorm(k, m, n):
    k1, k2 = jax.random.split(k)
    return (jax.random.normal(k1, (m, n), DTYPE), jax.random.normal(k2, (n,), DTYPE) * 0.5 + 1.0)


def _make_swiglu(k, m, n):
    k1, k2 = jax.random.split(k)
    return (jax.random.normal(k1, (m, n), DTYPE), jax.random.normal(k2, (m, n), DTYPE))


def _make_w4a16(k, m, kk, n):
    k1, k2, k3 = jax.random.split(k, 3)
    x = jax.random.normal(k1, (m, kk), DTYPE)
    qw = jax.random.randint(k2, (kk, n // 8), 0, 2**31 - 1, dtype=jnp.uint32)
    sc = jax.random.normal(k3, (1, n), DTYPE) * 0.01
    return (x, qw, sc)


import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=("70b", "8b"), default="70b", help="70b saturates 819 GB/s TPU above Python's ~45us dispatch floor; 8b matches T4 shapes.")
    args = ap.parse_args()

    prof = get_tpu_profile()
    bw_s = f"{prof.peak_hbm_bw_gbps:.0f} GB/s" if prof.peak_hbm_bw_gbps else "Unknown"
    print(f"TPU: {prof.name} (x{prof.chip_count}) | MXU: {prof.mxu_dims} | VMEM: {prof.vmem_mb} MB | Peak HBM BW: {bw_s} | Scale: {args.scale}\n")
    print("| Op | Shape | Roofline | Eager JAX | `jax.jit` (XLA) | Custom Pallas | Speedup vs XLA | % Peak HBM BW | Status |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")

    key = jax.random.PRNGKey(42)
    if args.scale == "70b":
        # Llama-3-70B class shapes: 117-176 MB/call -> 0.14-0.22 ms roofline >> ~0.045 ms Python dispatch floor.
        b_rms, s_rms = _make_rmsnorm(key, 4096, 8192), "4096x8192"
        b_swi, s_swi = _make_swiglu(key, 2048, 14336), "2048x14336"
        b_w4, s_w4 = _make_w4a16(key, 1, 8192, 28672), "1x8192x28672"
    else:
        b_rms, s_rms = _make_rmsnorm(key, 1024, 4096), "1024x4096"
        b_swi, s_swi = _make_swiglu(key, 256, 14336), "256x14336"
        b_w4, s_w4 = _make_w4a16(key, 1, 4096, 4096), "1x4096x4096"

    suite = [
        (
            "rmsnorm",
            s_rms,
            ref_rmsnorm,
            pallas_rmsnorm,
            bytes_rmsnorm,
            b_rms,
            [
                ("smoke_16x4096", _make_rmsnorm(key, 16, 4096)),
                ("decode_1x4096", _make_rmsnorm(key, 1, 4096)),
                ("nonpow2_17x3072", _make_rmsnorm(key, 17, 3072)),
                ("odd_64x4097", _make_rmsnorm(key, 64, 4097)),
                ("all_zeros", (jnp.zeros((8, 4096), DTYPE), jnp.ones((4096,), DTYPE))),
                ("large_500", (jnp.full((8, 4096), 500.0, DTYPE), jnp.ones((4096,), DTYPE))),
            ],
            2e-2, 2e-2,
        ),
        (
            "swiglu",
            s_swi,
            ref_swiglu,
            pallas_swiglu,
            bytes_swiglu,
            b_swi,
            [
                ("smoke_16x4096", _make_swiglu(key, 16, 4096)),
                ("decode_1x14336", _make_swiglu(key, 1, 14336)),
                ("odd_64x4097", _make_swiglu(key, 64, 4097)),
                ("all_zeros", (jnp.zeros((8, 4096), DTYPE), jnp.zeros((8, 4096), DTYPE))),
                ("neg_large", (jnp.full((8, 4096), -50.0, DTYPE), jnp.ones((8, 4096), DTYPE))),
            ],
            2e-2, 2e-2,
        ),
        (
            "w4a16",
            s_w4,
            ref_w4a16,
            pallas_w4a16,
            bytes_w4a16,
            b_w4,
            [
                ("smoke_1x1024x1024", _make_w4a16(key, 1, 1024, 1024)),
                ("decode_1x4096x4096", _make_w4a16(key, 1, 4096, 4096)),
                ("nonpow2_1x1536x3072", _make_w4a16(key, 1, 1536, 3072)),
                ("batched_4x2048x2048", _make_w4a16(key, 4, 2048, 2048)),
                ("centered_8s", (
                    jax.random.normal(key, (1, 1024), DTYPE),
                    jnp.full((1024, 128), jnp.uint32(0x88888888), dtype=jnp.uint32),
                    jnp.full((1, 1024), 1e-3, DTYPE),
                )),
            ],
            3e-2, 3e-2,
        ),
    ]

    for name, shape_s, ref_fn, pal_fn, bytes_fn, b_args, cases, rtol, atol in suite:
        nbytes = bytes_fn(*b_args)
        floor = roofline_ms(nbytes, prof.peak_hbm_bw_gbps)
        floor_s = f"{floor:.4f} ms" if floor else "N/A"
        eager_ms = _bench_ms(ref_fn, b_args, warmup=2, iters=20)
        jit_ms = _bench_ms(jax.jit(ref_fn), b_args)
        try:
            ok, msg, max_err = _check_all(pal_fn, ref_fn, cases, rtol, atol)
            if not ok:
                print(f"| **{name}** | `{shape_s}` | {floor_s} | {eager_ms:.4f} ms | {jit_ms:.4f} ms | FAIL | — | — | {msg} |")
                continue
            pal_ms = _bench_ms(pal_fn, b_args)
            gbps = achieved_bw_gbps(nbytes, pal_ms)
            pct = f"{100.0 * gbps / prof.peak_hbm_bw_gbps:.1f}%" if prof.peak_hbm_bw_gbps else "N/A"
            print(f"| **{name}** | `{shape_s}` | {floor_s} | {eager_ms:.4f} ms | {jit_ms:.4f} ms | **{pal_ms:.4f} ms** | **{jit_ms / pal_ms:.2f}x** | **{pct}** ({gbps:.1f} GB/s) | PASS (err={max_err:.2e}) |")
        except Exception as exc:
            print(f"| **{name}** | `{shape_s}` | {floor_s} | {eager_ms:.4f} ms | {jit_ms:.4f} ms | ERR | — | — | {str(exc).splitlines()[0][:90]} |")


if __name__ == "__main__":
    main()
