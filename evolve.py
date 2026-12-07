"""Silicon-agnostic Level 4 evolutionary kernel harness (GPU Triton + TPU Pallas + extensible ASICs)."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import tempfile
import time
from google import genai

from silicon import BACKENDS, SiliconTarget, detect_backend, diagnose, run_baseline, run_verify

AVAILABLE_OPS = ("rmsnorm", "swiglu", "w4a16")
TSV_HEADER = (
    "timestamp\tbackend\tchip\top\tmodel\tgen\tcand\tstatus\tlatency_ms\t"
    "eager_ms\tcompiler_ms\troofline_ms\tachieved_gbps\tpct_peak_bw\tmax_abs_err\tdiagnosis\n"
)


def extract_code(text: str, markers: tuple[str, ...]) -> str:
    """Extract candidate module from markdown fences (prefer block matching backend DSL markers)."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if not blocks:
        return text.strip() + "\n"
    matching = [b for b in blocks if any(m in b for m in markers)]
    return max(matching or blocks, key=len).strip() + "\n"


def _fmt(val: float | None, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None else "NA"


def load_progress(path: Path) -> tuple[list[str], list[str]]:
    """Load TRIED and DEAD ENDS lists from silicon-scoped PROGRESS markdown if present."""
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
    path: Path, op_name: str, chip: str, goal: str, best_line: str,
    tried: list[str], dead: list[str], nxt: str, never_rules: str,
) -> None:
    """Persist Level 2 external disk memory."""
    tried_blk = "\n".join(f"- {t}" for t in tried[-15:]) or "- (none yet)"
    dead_blk = "\n".join(f"- {d}" for d in dead[-10:]) or "- (none yet)"
    text = (
        f"# PROGRESS: {op_name} ({chip})\n"
        f"GOAL: {goal}\n"
        f"BEST: {best_line}\n"
        f"TRIED:\n{tried_blk}\n"
        f"DEAD ENDS:\n{dead_blk}\n"
        f"NEXT: {nxt}\n"
        f"NEVER: {never_rules}\n"
    )
    path.write_text(text, encoding="utf-8")


def build_prompt(
    target: SiliconTarget, baseline: dict, expected: str, last_saw: str,
    last_diag: str, best_code: str | None, dead_ends: list[str],
) -> str:
    """Build Level 4 silicon-aware convergent prompt with hardware bottleneck diagnosis."""
    dead_blk = "\n".join(f"- {d}" for d in dead_ends[-6:]) or "- (none)"
    parts = [
        f"You are an expert inference-chip kernel engineer writing a high-bandwidth {target.dsl_name} kernel.",
        baseline["hw_block"],
        f"EXPECTED: {expected}\nSAW: {last_saw}\nDIAGNOSIS: {last_diag}\n"
        f"FENCE: Single self-contained ```python``` module.\n"
        f"NEVER: {target.never_rules}\nDEAD ENDS:\n{dead_blk}",
        f"Required API:\n{baseline['signature_doc']}",
        f"Rules: {target.dsl_rules}",
    ]
    if best_code:
        parts.append(
            f"Mutate and optimize the current BEST kernel targeting the DIAGNOSIS above ({target.opt_hints}):\n"
            f"```python\n{best_code}\n```"
        )
    return "\n\n".join(parts)


def _generate_with_retry(client, models: list[str], prompt: str, thinking: str, markers: tuple[str, ...]) -> tuple[str, str]:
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
                return extract_code(resp.text or "", markers), model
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

    target = detect_backend(args.backend)
    print(f"Detected backend: {target.name} ({target.dsl_name}) — probing baselines in subprocess...", flush=True)
    base = run_baseline(target, args.op, scale=args.scale)

    nbytes = base["nbytes"]
    peak_bw = base["peak_hbm_bw_gbps"]
    floor_ms = base["roofline_ms"]
    eager_ms = base["eager_ms"]
    comp_ms = base["compiler_ms"]
    comp_name = base["compiler_name"]
    eff_scale = base["scale"]
    chip = base["chip_name"]
    goal = (
        f"beat eager ({eager_ms:.4f} ms) & {comp_name} ({_fmt(comp_ms)} ms) "
        f"toward roofline ({_fmt(floor_ms)} ms, >= {args.target_bw:.0f}% peak BW)"
    )
    print(f"{base['hw_block']}\nGOAL: {goal}\n" + "-" * 60, flush=True)

    winner_path = target.winner_path(args.op)
    winner_path.parent.mkdir(parents=True, exist_ok=True)
    default_prog = f"PROGRESS_{args.op}.md" if target.name == "triton_gpu" else f"PROGRESS_{args.op}_{base['chip_slug']}.md"
    progress_path = Path(args.progress or default_prog)
    results_path = Path(args.results)

    tried, dead_ends = ([], []) if args.fresh else load_progress(progress_path)
    seed_path = Path(args.seed) if args.seed else (winner_path if (not args.fresh and winner_path.exists()) else None)
    best_code, best_ms, last_diag = None, float("inf"), "No baseline candidate evaluated yet."
    if seed_path and seed_path.exists():
        seed_res = run_verify(target, args.op, seed_path, eff_scale, args.timeout)
        if seed_res.passed and seed_res.latency_ms is not None:
            best_code, best_ms = seed_path.read_text(encoding="utf-8"), seed_res.latency_ms
            last_diag = diagnose(target, base, seed_res)
            print(f"Resumed BEST from {seed_path}: {best_ms:.4f} ms | {last_diag}", flush=True)

    last_saw = f"Resumed BEST {best_ms:.4f} ms" if best_code else f"No passing kernel yet (eager {eager_ms:.4f} ms)"
    prev_fail_sig: str | None = None
    exit_reason = "budget spent"

    for gen in range(1, args.gens + 1):
        for cand in range(1, args.cands + 1):
            tag = f"G{gen}C{cand}"
            prompt = build_prompt(target, base, goal, last_saw, last_diag, best_code, dead_ends)
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            print(f"[{tag}] Generating ({args.model}, thinking={args.thinking})...", flush=True)
            try:
                code, used_model = _generate_with_retry(client, models, prompt, args.thinking, target.code_markers)
            except Exception as exc:
                print(f"[{tag}] API error: {exc}", flush=True)
                append_tsv(results_path, [
                    ts, target.name, chip, args.op, args.model, gen, cand, "API_ERR",
                    "NA", _fmt(eager_ms), _fmt(comp_ms), _fmt(floor_ms), "NA", "NA", "NA", str(exc)[:80],
                ])
                continue

            print(f"[{tag}] Verifying & benchmarking on {target.name} in sandbox...", flush=True)
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
                f.write(code)
                tmp = Path(f.name)
            try:
                ver = run_verify(target, args.op, tmp, eff_scale, args.timeout)
            finally:
                tmp.unlink(missing_ok=True)

            diag = diagnose(target, base, ver)
            if not ver.passed or ver.latency_ms is None:
                fail_sig = f"FAIL({ver.failed_stage}) {ver.message}"
                last_saw, last_diag = f"{tag}: {fail_sig}", diag
                tried.append(last_saw)
                dead_ends.append(f"{tag}: {diag}")
                print(f"[{tag}] {fail_sig}\n  [diag] {diag}", flush=True)
                append_tsv(results_path, [
                    ts, target.name, chip, args.op, used_model, gen, cand, f"FAIL:{ver.failed_stage}",
                    "NA", _fmt(eager_ms), _fmt(comp_ms), _fmt(floor_ms), "NA", "NA", _fmt(ver.max_abs_err, 6), diag[:100],
                ])
                best_line = f"{best_ms:.4f} ms -> {winner_path}" if best_code else "none"
                save_progress(progress_path, args.op, chip, goal, best_line, tried, dead_ends, f"fix {ver.failed_stage}", target.never_rules)
                if fail_sig == prev_fail_sig:
                    exit_reason = f"same SAW repeated twice ({fail_sig}) — escalate"
                    print(f"EXIT: {exit_reason}", flush=True)
                    break
                prev_fail_sig = fail_sig
                continue

            prev_fail_sig = None
            ms = ver.latency_ms
            gbps = (nbytes / (ms * 1e-3)) / 1e9
            pct_bw = (100.0 * gbps / peak_bw) if peak_bw else None
            vs_comp = f"{comp_ms / ms:.2f}x vs {comp_name}" if comp_ms else "NA"
            summary = f"PASS {ms:.4f} ms ({vs_comp}) | {gbps:.1f} GB/s ({_fmt(pct_bw, 1)}% peak)"
            last_saw, last_diag = f"{tag}: {summary}", diag
            print(f"[{tag}] {summary} | err={ver.max_abs_err:.2e} ({used_model})\n  [diag] {diag}", flush=True)
            append_tsv(results_path, [
                ts, target.name, chip, args.op, used_model, gen, cand, "PASS",
                _fmt(ms), _fmt(eager_ms), _fmt(comp_ms), _fmt(floor_ms),
                _fmt(gbps, 1), _fmt(pct_bw, 1), _fmt(ver.max_abs_err, 6), diag[:100],
            ])

            if ms < best_ms:
                best_ms, best_code = ms, code
                winner_path.write_text(code, encoding="utf-8")
                tried.append(f"{last_saw} -> NEW BEST")
                print(f"  -> New winner saved to {winner_path} ({eager_ms / best_ms:.2f}x vs eager)", flush=True)
            else:
                tried.append(f"{last_saw} (slower than best {best_ms:.4f} ms)")
                dead_ends.append(f"{tag}: {ms:.4f} ms slower than best {best_ms:.4f} ms")

            best_gbps = (nbytes / (best_ms * 1e-3)) / 1e9
            best_pct = (100.0 * best_gbps / peak_bw) if peak_bw else None
            best_line = f"{best_ms:.4f} ms ({_fmt(best_pct, 1)}% peak) -> {winner_path}"
            save_progress(progress_path, args.op, chip, goal, best_line, tried, dead_ends, f"beat {best_ms:.4f} ms toward {_fmt(floor_ms)} ms", target.never_rules)

            if pct_bw is not None and pct_bw >= args.target_bw:
                exit_reason = f"target reached ({pct_bw:.1f}% >= {args.target_bw:.0f}% peak HBM BW)"
                print(f"EXIT: {exit_reason}", flush=True)
                break
        else:
            continue
        break

    print("-" * 60 + f"\nDone ({exit_reason}). State saved to {progress_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Silicon-agnostic Level 4 evolutionary kernel harness.")
    p.add_argument("--op", required=True, choices=AVAILABLE_OPS, help="Target decode op")
    p.add_argument("--backend", default="auto", choices=("auto", *BACKENDS), help="Target silicon backend")
    p.add_argument("--scale", default="auto", choices=("auto", "70b", "8b"), help="Shape scale (auto clears dispatch floor)")
    p.add_argument("--gens", type=int, default=3, help="Number of generations")
    p.add_argument("--cands", type=int, default=2, help="Candidates per generation")
    p.add_argument("--model", default="gemini-4-hydrogen", help="Primary Gemini model ID")
    p.add_argument("--thinking", default="MEDIUM", choices=("LOW", "MEDIUM", "HIGH"), help="Gemini 4 thinking level")
    p.add_argument("--api-timeout", type=int, default=90, help="Per-API-request timeout (seconds)")
    p.add_argument("--fallback-model", default=None, help="Optional fallback model on persistent 503/429")
    p.add_argument("--vertexai", action="store_true", help="Use Vertex AI Express Mode backend")
    p.add_argument("--seed", default=None, help="Optional path to seed kernel .py")
    p.add_argument("--progress", default=None, help="Progress disk memory path")
    p.add_argument("--fresh", action="store_true", help="Ignore existing PROGRESS and winner")
    p.add_argument("--timeout", type=int, default=90, help="Per-candidate subprocess timeout (seconds)")
    p.add_argument("--target-bw", type=float, default=85.0, help="Early-exit % of peak HBM bandwidth")
    p.add_argument("--results", default="results.tsv", help="Output TSV log path")
    evolve(p.parse_args())
