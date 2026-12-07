"""Blind empirical micro-prober for Google Cloud TPU (JAX Pallas / Mosaic).

Discovers 4 hardware cliffs without any hardcoded chip answers:
  1. Host dispatch floor (empty jit call latency)
  2. Sustained HBM copy ceiling + DMA burst-size knee + strided penalty
  3. Dtype cast throughput matrix (flags emulated casts >= 1.5x slower than same-bitwidth peers)
  4. Register/VREG spill cliff (live accumulator sweep from 16 KB to 192 KB)
"""

import json
from pathlib import Path
import re
import sys
import time
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tpu.hw_profile_tpu import get_tpu_profile


def _time_ms(fn, args, warmup: int = 5, iters: int = 60) -> float:
    for _ in range(warmup):
        out = fn(*args)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) * 1000.0 / iters


def probe_dispatch() -> dict:
    """Probe 1: Empty-kernel host dispatch floor."""
    noop = jax.jit(lambda x: x)
    x = jnp.zeros((8, 128), jnp.bfloat16)
    ms = _time_ms(noop, (x,), warmup=10, iters=200)
    return {"dispatch_ms": round(ms, 5), "dispatch_us": round(ms * 1000.0, 2), "min_bench_ms": round(3.0 * ms, 4)}


def probe_hbm_burst() -> dict:
    """Probe 2: Streaming copy (128 MB in + 128 MB out = 256 MB) across VMEM tile sizes & strides."""
    m, n = 4096, 16384  # 128 MB bf16 -> 256 MB total HBM R+W (> 0.3 ms >> ~45 us dispatch)
    x = jnp.ones((m, n), dtype=jnp.bfloat16)
    total_bytes = 2 * x.size * x.dtype.itemsize

    configs = [
        (8, 1024, "16KB_strided"),
        (16, 2048, "64KB_strided"),
        (32, 2048, "128KB_strided"),
        (64, 2048, "256KB_strided"),
        (128, 2048, "512KB_strided"),
        (128, 4096, "1024KB_strided"),
        (256, 4096, "2048KB_strided"),
        (8, 16384, "256KB_contiguous"),
        (16, 16384, "512KB_contiguous"),
    ]
    rows = []
    for bm, bn, label in configs:
        tile_kb = (bm * bn * 2) / 1024.0
        try:
            def _make(bm=bm, bn=bn):
                @jax.jit
                def _copy(a):
                    def _k(in_ref, out_ref):
                        out_ref[...] = in_ref[...]
                    spec = pl.BlockSpec(block_shape=(bm, bn), index_map=lambda i, j: (i, j))
                    return pl.pallas_call(
                        _k,
                        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
                        grid=(m // bm, n // bn),
                        in_specs=[spec],
                        out_specs=spec,
                        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
                    )(a)
                return _copy

            fn = _make()
            ms = _time_ms(fn, (x,), warmup=3, iters=30)
            gbps = (total_bytes / (ms * 1e-3)) / 1e9
            rows.append({"label": label, "bm": bm, "bn": bn, "tile_kb": tile_kb, "ms": round(ms, 4), "gbps": round(gbps, 1)})
        except Exception as exc:
            rows.append({"label": label, "bm": bm, "bn": bn, "tile_kb": tile_kb, "error": str(exc).splitlines()[0][:120]})

    valid = [r for r in rows if "gbps" in r]
    ceiling = max((r["gbps"] for r in valid), default=0.0)
    knee = next((r for r in sorted(valid, key=lambda r: r["tile_kb"]) if r["gbps"] >= 0.90 * ceiling), None)
    return {
        "tensor_mb_rw": round(total_bytes / 1e6, 1),
        "measured_hbm_ceiling_gbps": ceiling,
        "burst_knee_kb": knee["tile_kb"] if knee else None,
        "burst_knee_label": knee["label"] if knee else None,
        "sweep": rows,
    }


def probe_cast_matrix() -> dict:
    """Probe 3: Compute-resident dtype cast sweep (32 chained casts/elem via lax.fori_loop)."""
    grid_n = 64
    bm, bn = 128, 1024  # 131,072 elems/tile x 64 tiles x 32 reps = 268.4M casts/call (>0.4 ms)
    reps = 32
    total_casts = grid_n * bm * bn * reps

    src_types = [
        ("int8", jnp.int8, 8),
        ("uint8", jnp.uint8, 8),
        ("int16", jnp.int16, 16),
        ("uint16", jnp.uint16, 16),
        ("int32", jnp.int32, 32),
        ("uint32", jnp.uint32, 32),
    ]
    dst_types = [("float32", jnp.float32), ("bfloat16", jnp.bfloat16)]

    rows = []
    for s_name, s_dt, s_bits in src_types:
        arr = jnp.ones((grid_n * bm, bn), dtype=s_dt)
        for d_name, d_dt in dst_types:
            try:
                def _make(s_dt=s_dt, d_dt=d_dt):
                    @jax.jit
                    def _run(a):
                        def _k(in_ref, out_ref):
                            one = jnp.array(1, dtype=s_dt)
                            init = (in_ref[...], jnp.zeros((bm, bn), dtype=jnp.float32))

                            def _body(_, carry):
                                cur, acc = carry
                                c = cur.astype(d_dt)
                                return (cur + one, acc + c.astype(jnp.float32))

                            _, acc = jax.lax.fori_loop(0, reps, _body, init)
                            out_ref[...] = acc.astype(jnp.bfloat16)

                        return pl.pallas_call(
                            _k,
                            out_shape=jax.ShapeDtypeStruct((grid_n * bm, bn), jnp.bfloat16),
                            grid=(grid_n,),
                            in_specs=[pl.BlockSpec(block_shape=(bm, bn), index_map=lambda i: (i, 0))],
                            out_specs=pl.BlockSpec(block_shape=(bm, bn), index_map=lambda i: (i, 0)),
                            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
                        )(a)
                    return _run

                fn = _make()
                ms = _time_ms(fn, (arr,), warmup=3, iters=25)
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

    # Blind trap detection: compare each OK cast against the fastest OK cast of same (src_bits, dst).
    traps = []
    for r in rows:
        if r["status"] != "OK":
            continue
        peers = [p["ms"] for p in rows if p["status"] == "OK" and p["src_bits"] == r["src_bits"] and p["dst"] == r["dst"]]
        fastest = min(peers)
        ratio = r["ms"] / fastest
        r["ratio_vs_fastest_peer"] = round(ratio, 2)
        if ratio >= 1.40:
            traps.append({
                "cast": f"{r['src']}->{r['dst']}",
                "ratio": round(ratio, 2),
                "ms": r["ms"],
                "fastest_peer_ms": fastest,
            })

    unsupported = [f"{r['src']}->{r['dst']}" for r in rows if r["status"] == "UNSUPPORTED"]
    return {"reps": reps, "sweep": rows, "emulated_traps": traps, "unsupported_casts": unsupported}


def probe_vreg_spill() -> dict:
    """Probe 4: Sweep simultaneously-live (8, 128) fp32 accumulators (4 KB each) to find VREG spill cliff."""
    grid_n = 2048
    k_steps = 64  # >= 524K VREG updates even at n_acc=4 -> >0.35 ms (clears ~45 us dispatch floor)
    x = jnp.ones((grid_n * 8, 128), dtype=jnp.float32)
    counts = [4, 8, 12, 16, 20, 24, 28, 32, 40, 48]  # 16 KB .. 192 KB

    rows = []
    for n_acc in counts:
        kb = n_acc * 4  # each (8, 128) fp32 VREG = 4 KB
        try:
            def _make(n_acc=n_acc):
                @jax.jit
                def _run(a):
                    def _k(in_ref, out_ref):
                        v = in_ref[...]
                        init = tuple(v + jnp.float32(i * 0.01) for i in range(n_acc))
                        c1, c2 = jnp.float32(0.99), jnp.float32(0.01)

                        def _body(_, accs):
                            # Circular dependency forces all n_acc VREGs to stay live simultaneously.
                            return tuple(accs[i] * c1 + accs[(i + 1) % n_acc] * c2 + v for i in range(n_acc))

                        accs = jax.lax.fori_loop(0, k_steps, _body, init)
                        total = accs[0]
                        for i in range(1, n_acc):
                            total = total + accs[i]
                        out_ref[...] = total

                    spec = pl.BlockSpec(block_shape=(8, 128), index_map=lambda i: (i, 0))
                    return pl.pallas_call(
                        _k,
                        out_shape=jax.ShapeDtypeStruct((grid_n * 8, 128), jnp.float32),
                        grid=(grid_n,),
                        in_specs=[spec],
                        out_specs=spec,
                        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
                    )(a)
                return _run

            fn = _make()
            ms = _time_ms(fn, (x,), warmup=3, iters=20)
            ns_per_vreg_step = (ms * 1e6) / (grid_n * k_steps * n_acc)
            rows.append({
                "n_vregs": n_acc, "live_kb": kb, "ms": round(ms, 4),
                "ns_per_vreg_step": round(ns_per_vreg_step, 2),
            })
        except Exception as exc:
            rows.append({"n_vregs": n_acc, "live_kb": kb, "error": str(exc).splitlines()[0][:120]})

    # Blind cliff detection: first live_kb where ns_per_vreg_step >= 1.35x baseline of [8..16 VREGs].
    valid = [r for r in rows if "ns_per_vreg_step" in r]
    base_pts = [r["ns_per_vreg_step"] for r in valid if 8 <= r["n_vregs"] <= 16] or [r["ns_per_vreg_step"] for r in valid[:3]]
    base_cost = min(base_pts) if base_pts else 1.0
    cliff = None
    for r in valid:
        r["ratio_vs_base"] = round(r["ns_per_vreg_step"] / base_cost, 2)
        if cliff is None and r["n_vregs"] > 12 and r["ratio_vs_base"] >= 1.35:
            cliff = {"spill_cliff_kb": r["live_kb"], "spill_cliff_vregs": r["n_vregs"], "ratio": r["ratio_vs_base"]}

    return {"base_ns_per_vreg_step": round(base_cost, 2), "spill_cliff": cliff, "sweep": rows}


def main() -> None:
    prof = get_tpu_profile()
    chip_slug = re.sub(r"[^a-z0-9]+", "_", prof.name.lower()).strip("_")
    report = {
        "backend": "pallas_tpu",
        "chip_name": f"{prof.name} (x{prof.chip_count})",
        "chip_slug": chip_slug,
        "spec_hbm_bw_gbps": prof.peak_hbm_bw_gbps,
        "vmem_mb": prof.vmem_mb,
        "mxu_dims": prof.mxu_dims,
        "dispatch": probe_dispatch(),
        "hbm": probe_hbm_burst(),
        "casts": probe_cast_matrix(),
        "registers": probe_vreg_spill(),
    }
    print(f"PROBE_JSON:{json.dumps(report)}")


if __name__ == "__main__":
    main()
