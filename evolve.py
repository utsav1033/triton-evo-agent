"""Silicon-aware Level 4 evolutionary Triton kernel harness (see LOOP.md)."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import torch
import triton
from google import genai

from hw_profile import achieved_bw_gbps, format_hw_prompt, get_gpu_profile, roofline_ms
from ops import AVAILABLE_OPS, get_op
from verify import VerifyResult

TSV_HEADER = (
    "timestamp\tgpu\top\tmodel\tgen\tcand\tstatus\tlatency_ms\t"
    "eager_ms\tcompile_ms\troofline_ms\tachieved_gbps\tpct_peak_bw\tmax_abs_err\n"
)
NEVER_RULES = "torch.nn.functional, torch.matmul, @, mean/rsqrt/silu host fallbacks, in-place input mutation"


def extract_code(text: str) -> str:
    """Extract the Triton module from markdown code fences (prefers @triton block, else longest)."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if not blocks:
        return text.strip() + "\n"
    triton_blocks = [b for b in blocks if "@triton" in b or "triton.jit" in b]
    best = max(triton_blocks or blocks, key=len)
    return best.strip() + "\n"


def _fmt(val: float | None, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None else "NA"


def _bench_compile(op, args, kwargs) -> float | None:
    try:
        compiled = torch.compile(op.reference)
        compiled(*args, **kwargs)
        torch.cuda.synchronize()
        return float(triton.testing.do_bench(lambda: compiled(*args, **kwargs)))
    except Exception as exc:
        print(f"[warn] torch.compile baseline skipped: {exc}")
        return None


def run_sandboxed(kernel_path: Path, op_name: str, timeout: int) -> VerifyResult:
    """Level 2 wall: run 5-stage verify + do_bench in an isolated subprocess."""
    cmd = [
        sys.executable, str(Path(__file__).with_name("verify.py")),
        "--op", op_name, "--kernel", str(kernel_path), "--bench", "--json",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return VerifyResult(False, "timeout", f"Subprocess exceeded {timeout}s timeout")

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("VERIFY_JSON:"):
            return VerifyResult(**json.loads(line.removeprefix("VERIFY_JSON:")))
    err = (proc.stderr or proc.stdout).strip().splitlines()
    tail = " | ".join(err[-2:]) if err else f"exit code {proc.returncode}"
    return VerifyResult(False, "crash", f"Subprocess crashed: {tail}")


def load_progress(path: Path) -> tuple[list[str], list[str]]:
    """Load TRIED and DEAD ENDS lists from PROGRESS_<op>.md if present."""
    if not path.exists():
        return [], []
    tried, dead, section = [], [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("TRIED:"):
            section = "tried"
        elif line.startswith("DEAD ENDS:"):
            section = "dead"
        elif line.startswith(("NEXT:", "NEVER:", "GOAL:", "BEST:")):
            section = None
        elif line.startswith("- "):
            (tried if section == "tried" else dead if section == "dead" else []).append(line[2:])
    return tried, dead


def save_progress(
    path: Path, op_name: str, gpu: str, goal: str, best_line: str, tried: list[str], dead: list[str], nxt: str
) -> None:
    """Persist Level 2 external disk memory to PROGRESS_<op>.md."""
    tried_blk = "\n".join(f"- {t}" for t in tried[-15:]) or "- (none yet)"
    dead_blk = "\n".join(f"- {d}" for d in dead[-10:]) or "- (none yet)"
    text = (
        f"# PROGRESS: {op_name} ({gpu})\n"
        f"GOAL: {goal}\n"
        f"BEST: {best_line}\n"
        f"TRIED:\n{tried_blk}\n"
        f"DEAD ENDS:\n{dead_blk}\n"
        f"NEXT: {nxt}\n"
        f"NEVER: {NEVER_RULES}\n"
    )
    path.write_text(text, encoding="utf-8")


def build_prompt(hw_block, op, expected, last_saw, best_code, dead_ends) -> str:
    """Build Level 4 convergent feedback prompt (EXPECTED / SAW / FENCE / DEAD ENDS)."""
    dead_blk = "\n".join(f"- {d}" for d in dead_ends[-6:]) or "- (none)"
    parts = [
        "You are an expert GPU kernel engineer writing a high-bandwidth OpenAI Triton kernel.",
        hw_block,
        f"EXPECTED: {expected}\nSAW: {last_saw}\nFENCE: Single self-contained ```python``` module.\n"
        f"NEVER: {NEVER_RULES}\nDEAD ENDS:\n{dead_blk}",
        f"Required API:\n{op.SIGNATURE_DOC}",
        "Rules: Use @triton.jit / @triton.autotune launched via kernel[grid](...), mask non-pow2 dims, "
        "accumulate in tl.float32, output ONLY one ```python``` code block.",
    ]
    if best_code:
        parts.append(
            "Mutate and optimize the current BEST kernel (tiling, coalescing, L2 eviction_policy hints, "
            f"register reuse, @triton.autotune configs, or Split-K for GEMV):\n```python\n{best_code}\n```"
        )
    return "\n\n".join(parts)


def _generate_with_retry(client, models: list[str], prompt: str, thinking: str) -> tuple[str, str]:
    """Retry transient 503/429/timeout spikes with exponential backoff."""
    cfg = genai.types.GenerateContentConfig(
        thinking_config=genai.types.ThinkingConfig(thinking_level=thinking)
    )
    last_exc: Exception | None = None
    for model in models:
        for delay in (0, 5, 12, 25):
            if delay:
                time.sleep(delay)
            try:
                resp = client.models.generate_content(model=model, contents=prompt, config=cfg)
                return extract_code(resp.text or ""), model
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if any(k in msg for k in ("503", "UNAVAILABLE", "429", "timed out", "Timeout")):
                    print(f"  [retry] {model} transient error ({msg[:65]}), retrying...", flush=True)
                    continue
                raise
    raise last_exc or RuntimeError("All models failed")


def append_tsv(path: Path, row: list) -> None:
    if not path.exists():
        path.write_text(TSV_HEADER, encoding="utf-8")
    with path.open("a", encoding="utf-8") as f:
        f.write("\t".join(str(x) for x in row) + "\n")


def evolve(args: argparse.Namespace) -> None:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment.")
    use_vertex = args.vertexai or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() == "true"
    http_opts = genai.types.HttpOptions(timeout=args.api_timeout * 1000)
    client = (
        genai.Client(api_key=api_key, vertexai=True, http_options=http_opts)
        if use_vertex
        else genai.Client(api_key=api_key, http_options=http_opts)
    )
    models = [args.model] + ([args.fallback_model] if args.fallback_model and args.fallback_model != args.model else [])

    op = get_op(args.op)
    profile = get_gpu_profile(0)
    b_args, b_kwargs = op.bench_inputs(device="cuda", dtype=op.DEFAULT_DTYPE)
    nbytes = op.total_bytes(*b_args, **b_kwargs)
    floor_ms = roofline_ms(nbytes, profile.peak_hbm_bw_gbps)
    hw_block = format_hw_prompt(profile, op.OP_NAME, nbytes)

    eager_ms = float(triton.testing.do_bench(lambda: op.reference(*b_args, **b_kwargs)))
    compile_ms = _bench_compile(op, b_args, b_kwargs)
    goal = f"beat eager ({eager_ms:.4f} ms) & compile ({_fmt(compile_ms)} ms) toward roofline ({_fmt(floor_ms)} ms, >= {args.target_bw:.0f}% peak BW)"
    print(f"{hw_block}\nGOAL: {goal}\n" + "-" * 60, flush=True)

    winner_path = Path("winners") / f"winning_{op.OP_NAME}.py"
    winner_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = Path(args.progress or f"PROGRESS_{op.OP_NAME}.md")
    results_path = Path(args.results)

    tried, dead_ends = ([], []) if args.fresh else load_progress(progress_path)
    seed_path = Path(args.seed) if args.seed else (winner_path if (not args.fresh and winner_path.exists()) else None)
    best_code, best_ms = None, float("inf")
    if seed_path and seed_path.exists():
        seed_res = run_sandboxed(seed_path, op.OP_NAME, args.timeout)
        if seed_res.passed and seed_res.latency_ms is not None:
            best_code, best_ms = seed_path.read_text(encoding="utf-8"), seed_res.latency_ms
            print(f"Resumed BEST from {seed_path}: {best_ms:.4f} ms", flush=True)

    last_saw = f"Resumed BEST {best_ms:.4f} ms" if best_code else f"No passing kernel yet (eager {eager_ms:.4f} ms)"
    prev_fail_sig: str | None = None
    exit_reason = "budget spent"

    for gen in range(1, args.gens + 1):
        for cand in range(1, args.cands + 1):
            tag = f"G{gen}C{cand}"
            prompt = build_prompt(hw_block, op, goal, last_saw, best_code, dead_ends)
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            print(f"[{tag}] Generating ({args.model}, thinking={args.thinking})...", flush=True)
            try:
                code, used_model = _generate_with_retry(client, models, prompt, args.thinking)
            except Exception as exc:
                print(f"[{tag}] API error: {exc}", flush=True)
                append_tsv(results_path, [ts, profile.name, op.OP_NAME, args.model, gen, cand,
                                          "API_ERR", "NA", _fmt(eager_ms), _fmt(compile_ms), _fmt(floor_ms), "NA", "NA", "NA"])
                continue

            print(f"[{tag}] Verifying & benchmarking in sandbox...", flush=True)

            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
                f.write(code)
                tmp = Path(f.name)
            try:
                ver = run_sandboxed(tmp, op.OP_NAME, args.timeout)
            finally:
                tmp.unlink(missing_ok=True)

            if not ver.passed or ver.latency_ms is None:
                fail_sig = f"FAIL({ver.failed_stage}) {ver.message}"
                last_saw = f"{tag}: {fail_sig}"
                tried.append(last_saw)
                dead_ends.append(last_saw)
                print(f"[{tag}] {fail_sig}", flush=True)
                append_tsv(results_path, [ts, profile.name, op.OP_NAME, used_model, gen, cand,
                                          f"FAIL:{ver.failed_stage}", "NA", _fmt(eager_ms), _fmt(compile_ms),
                                          _fmt(floor_ms), "NA", "NA", _fmt(ver.max_abs_err, 6)])
                best_line = f"{best_ms:.4f} ms -> {winner_path}" if best_code else "none"
                save_progress(progress_path, op.OP_NAME, f"{profile.name}, {profile.arch}", goal, best_line, tried, dead_ends, f"fix {ver.failed_stage}")
                if fail_sig == prev_fail_sig:
                    exit_reason = f"same SAW repeated twice ({fail_sig}) — escalate"
                    print(f"EXIT: {exit_reason}", flush=True)
                    break
                prev_fail_sig = fail_sig
                continue

            prev_fail_sig = None
            ms = ver.latency_ms
            gbps = achieved_bw_gbps(nbytes, ms)
            pct_bw = (100.0 * gbps / profile.peak_hbm_bw_gbps) if profile.peak_hbm_bw_gbps else None
            summary = f"PASS {ms:.4f} ms | {gbps:.1f} GB/s ({_fmt(pct_bw, 1)}% peak)"
            last_saw = f"{tag}: {summary}"
            print(f"[{tag}] {summary} | err={ver.max_abs_err:.2e} ({used_model})", flush=True)
            append_tsv(results_path, [ts, profile.name, op.OP_NAME, used_model, gen, cand, "PASS",
                                      _fmt(ms), _fmt(eager_ms), _fmt(compile_ms), _fmt(floor_ms),
                                      _fmt(gbps, 1), _fmt(pct_bw, 1), _fmt(ver.max_abs_err, 6)])

            if ms < best_ms:
                best_ms, best_code = ms, code
                winner_path.write_text(code, encoding="utf-8")
                tried.append(f"{last_saw} -> NEW BEST")
                print(f"  -> New winner saved to {winner_path} ({eager_ms / best_ms:.2f}x vs eager)", flush=True)
            else:
                tried.append(f"{last_saw} (slower than best {best_ms:.4f} ms)")
                dead_ends.append(f"{tag}: {ms:.4f} ms slower than best {best_ms:.4f} ms")

            best_line = f"{best_ms:.4f} ms ({_fmt(100.0 * achieved_bw_gbps(nbytes, best_ms) / profile.peak_hbm_bw_gbps if profile.peak_hbm_bw_gbps else None, 1)}% peak) -> {winner_path}"
            save_progress(progress_path, op.OP_NAME, f"{profile.name}, {profile.arch}", goal, best_line, tried, dead_ends, f"beat {best_ms:.4f} ms toward {_fmt(floor_ms)} ms")

            if pct_bw is not None and pct_bw >= args.target_bw:
                exit_reason = f"target reached ({pct_bw:.1f}% >= {args.target_bw:.0f}% peak HBM BW)"
                print(f"EXIT: {exit_reason}", flush=True)
                break
        else:
            continue
        break

    print("-" * 60 + f"\nDone ({exit_reason}). State saved to {progress_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Silicon-aware Level 4 evolutionary Triton harness.")
    p.add_argument("--op", required=True, choices=AVAILABLE_OPS, help="Target decode op")
    p.add_argument("--gens", type=int, default=3, help="Number of generations")
    p.add_argument("--cands", type=int, default=2, help="Candidates per generation")
    p.add_argument("--model", default="gemini-4-hydrogen", help="Primary Gemini model ID")
    p.add_argument("--thinking", default="MEDIUM", choices=("LOW", "MEDIUM", "HIGH"), help="Gemini 4 thinking level")
    p.add_argument("--api-timeout", type=int, default=90, help="Per-API-request timeout (seconds)")
    p.add_argument("--fallback-model", default=None, help="Optional fallback model on persistent 503/429")
    p.add_argument("--vertexai", action="store_true", help="Use Vertex AI Express Mode backend")
    p.add_argument("--seed", default=None, help="Optional path to seed kernel .py")
    p.add_argument("--progress", default=None, help="Progress disk memory path (default: PROGRESS_<op>.md)")
    p.add_argument("--fresh", action="store_true", help="Ignore existing PROGRESS_<op>.md and winner")
    p.add_argument("--timeout", type=int, default=60, help="Per-candidate subprocess timeout (seconds)")
    p.add_argument("--target-bw", type=float, default=85.0, help="Early-exit % of peak HBM bandwidth")
    p.add_argument("--results", default="results.tsv", help="Output TSV log path")
    evolve(p.parse_args())
