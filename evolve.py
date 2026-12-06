"""Silicon-aware evolutionary Triton kernel harness."""

import argparse
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import re
import tempfile
import torch
import triton
from google import genai

from hw_profile import achieved_bw_gbps, format_hw_prompt, get_gpu_profile, roofline_ms
from ops import AVAILABLE_OPS, get_op
from verify import verify_kernel

TSV_HEADER = (
    "timestamp\tgpu\top\tmodel\tgen\tcand\tstatus\tlatency_ms\t"
    "eager_ms\tcompile_ms\troofline_ms\tachieved_gbps\tpct_peak_bw\tmax_abs_err\n"
)


def extract_code(text: str) -> str:
    """Extract Python source from a markdown code fence (or return raw text)."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return (m.group(1) if m else text).strip() + "\n"


def _load_fn(path: Path, name: str):
    spec = importlib.util.spec_from_file_location("_bench_kernel", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, name)


def _bench_compile(op, args, kwargs) -> float | None:
    try:
        compiled = torch.compile(op.reference)
        compiled(*args, **kwargs)
        torch.cuda.synchronize()
        return float(triton.testing.do_bench(lambda: compiled(*args, **kwargs)))
    except Exception as exc:
        print(f"[warn] torch.compile baseline skipped: {exc}")
        return None


def build_prompt(hw_block, op, eager_ms, compile_ms, floor_ms, best_code, best_ms, errors) -> str:
    comp = f"{compile_ms:.4f} ms" if compile_ms else "N/A"
    floor = f"{floor_ms:.4f} ms" if floor_ms else "Unknown"
    parts = [
        "You are an expert GPU kernel engineer writing an ultra-fast OpenAI Triton kernel.",
        hw_block,
        f"Baselines -> Eager PyTorch: {eager_ms:.4f} ms | torch.compile: {comp} | Roofline: {floor}",
        f"Required API:\n{op.SIGNATURE_DOC}",
        (
            "Strict Rules:\n"
            "- Output ONLY one ```python``` block containing a self-contained module.\n"
            "- Implement the computation in @triton.jit / @triton.autotune kernels (launched via kernel[grid](...)).\n"
            "- NEVER use PyTorch math fallbacks (torch.nn.functional, torch.matmul, @, mean, rsqrt, silu, etc.).\n"
            "- Handle arbitrary row counts and non-power-of-two hidden dimensions with proper masking.\n"
            "- Do not mutate input tensors in-place; accumulate reductions/activations in tl.float32."
        ),
    ]
    if best_code:
        ms_label = f"{best_ms:.4f} ms" if best_ms < float("inf") else "the seed baseline"
        parts.append(
            f"Current best kernel achieves {ms_label}. Mutate and optimize it (better tiling, "
            f"coalescing, L2 eviction_policy hints, register reuse, @triton.autotune configs, or Split-K "
            f"for GEMV) to move closer to the {floor} roofline:\n```python\n{best_code}\n```"
        )
    if errors:
        parts.append("Fix these errors from previous candidates:\n" + "\n".join(errors[-2:]))
    return "\n\n".join(parts)


def append_tsv(path: Path, row: list) -> None:
    if not path.exists():
        path.write_text(TSV_HEADER, encoding="utf-8")
    with path.open("a", encoding="utf-8") as f:
        f.write("\t".join(str(x) for x in row) + "\n")


def _fmt(val: float | None, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None else "NA"


def evolve(args: argparse.Namespace) -> None:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment.")
    use_vertex = args.vertexai or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() == "true"
    client = genai.Client(api_key=api_key, vertexai=True) if use_vertex else genai.Client(api_key=api_key)

    op = get_op(args.op)
    profile = get_gpu_profile(0)
    b_args, b_kwargs = op.bench_inputs(device="cuda", dtype=op.DEFAULT_DTYPE)
    nbytes = op.total_bytes(*b_args, **b_kwargs)
    floor_ms = roofline_ms(nbytes, profile.peak_hbm_bw_gbps)
    hw_block = format_hw_prompt(profile, op.OP_NAME, nbytes)

    eager_ms = float(triton.testing.do_bench(lambda: op.reference(*b_args, **b_kwargs)))
    compile_ms = _bench_compile(op, b_args, b_kwargs)
    print(f"{hw_block}\nEager: {eager_ms:.4f} ms | torch.compile: {_fmt(compile_ms)} ms\n" + "-" * 60)

    best_code = Path(args.seed).read_text(encoding="utf-8") if args.seed else None
    best_ms = float("inf")
    if args.seed and verify_kernel(args.seed, op.OP_NAME, device="cuda").passed:
        seed_fn = _load_fn(Path(args.seed), op.ENTRYPOINT)
        best_ms = float(triton.testing.do_bench(lambda: seed_fn(*b_args, **b_kwargs)))
        print(f"Seed kernel verified: {best_ms:.4f} ms")

    winner_path = Path("winners") / f"winning_{op.OP_NAME}.py"
    winner_path.parent.mkdir(parents=True, exist_ok=True)
    results_path = Path(args.results)
    recent_errors: list[str] = []

    for gen in range(1, args.gens + 1):
        for cand in range(1, args.cands + 1):
            prompt = build_prompt(hw_block, op, eager_ms, compile_ms, floor_ms, best_code, best_ms, recent_errors)
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            try:
                resp = client.models.generate_content(model=args.model, contents=prompt)
                code = extract_code(resp.text or "")
            except Exception as exc:
                print(f"[G{gen} C{cand}] API error: {exc}")
                append_tsv(results_path, [ts, profile.name, op.OP_NAME, args.model, gen, cand,
                                          "API_ERR", "NA", _fmt(eager_ms), _fmt(compile_ms), _fmt(floor_ms), "NA", "NA", "NA"])
                continue

            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
                f.write(code)
                tmp = Path(f.name)
            try:
                ver = verify_kernel(tmp, op.OP_NAME, device="cuda")
                if not ver.passed:
                    msg = f"[G{gen} C{cand}] FAIL ({ver.failed_stage}): {ver.message}"
                    print(msg)
                    recent_errors.append(msg)
                    append_tsv(results_path, [ts, profile.name, op.OP_NAME, args.model, gen, cand,
                                              f"FAIL:{ver.failed_stage}", "NA", _fmt(eager_ms), _fmt(compile_ms),
                                              _fmt(floor_ms), "NA", "NA", _fmt(ver.max_abs_err, 6)])
                    continue

                fn = _load_fn(tmp, op.ENTRYPOINT)
                ms = float(triton.testing.do_bench(lambda: fn(*b_args, **b_kwargs)))
                gbps = achieved_bw_gbps(nbytes, ms)
                pct_bw = (100.0 * gbps / profile.peak_hbm_bw_gbps) if profile.peak_hbm_bw_gbps else None
                print(f"[G{gen} C{cand}] PASS | {ms:.4f} ms | {gbps:.1f} GB/s ({_fmt(pct_bw, 1)}% peak) | err={ver.max_abs_err:.2e}")
                append_tsv(results_path, [ts, profile.name, op.OP_NAME, args.model, gen, cand, "PASS",
                                          _fmt(ms), _fmt(eager_ms), _fmt(compile_ms), _fmt(floor_ms),
                                          _fmt(gbps, 1), _fmt(pct_bw, 1), _fmt(ver.max_abs_err, 6)])
                if ms < best_ms:
                    best_ms, best_code = ms, code
                    winner_path.write_text(code, encoding="utf-8")
                    print(f"  -> New winner saved to {winner_path} ({eager_ms / best_ms:.2f}x vs eager)")
            finally:
                tmp.unlink(missing_ok=True)

    print("-" * 60)
    if best_ms < float("inf"):
        gbps = achieved_bw_gbps(nbytes, best_ms)
        pct = f"{100.0 * gbps / profile.peak_hbm_bw_gbps:.1f}%" if profile.peak_hbm_bw_gbps else "N/A"
        print(f"Winner ({op.OP_NAME}): {best_ms:.4f} ms | {gbps:.1f} GB/s ({pct} peak BW) -> {winner_path}")
    else:
        print(f"No passing kernel evolved for {op.OP_NAME}. Check {results_path} for failure stages.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Silicon-aware evolutionary Triton kernel harness.")
    p.add_argument("--op", required=True, choices=AVAILABLE_OPS, help="Target decode op")
    p.add_argument("--gens", type=int, default=3, help="Number of generations")
    p.add_argument("--cands", type=int, default=2, help="Candidates per generation")
    p.add_argument("--model", default="gemini-4-hydrogen", help="Gemini model ID")
    p.add_argument("--vertexai", action="store_true", help="Use Vertex AI Express Mode backend")
    p.add_argument("--seed", default=None, help="Optional path to seed kernel .py")
    p.add_argument("--results", default="results.tsv", help="Output TSV log path")
    evolve(p.parse_args())
