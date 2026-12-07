"""Phase-1 Silicon-Agnostic Empirical Chip Prober (never imports torch, triton, or jax).

Runs the active chip's blind micro-probe suite in an isolated subprocess, saves
chips/<chip_slug>.json + chips/<chip_slug>.md, and prints a clean summary.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from silicon import detect_backend

ROOT = Path(__file__).resolve().parent
PROBE_SCRIPTS = {
    "pallas_tpu": ROOT / "tpu" / "probe_tpu.py",
    "triton_gpu": ROOT / "probe_cuda.py",
}


def format_chip_spec_md(r: dict) -> str:
    """Render an empirical CHIP_SPEC markdown document from raw probe measurements."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    disp = r["dispatch"]
    hbm = r["hbm"]
    casts = r["casts"]
    regs = r["registers"]
    spec_bw = r.get("spec_hbm_bw_gbps")
    ceil_bw = hbm["measured_hbm_ceiling_gbps"]
    ceil_pct = f" ({100.0 * ceil_bw / spec_bw:.1f}% of {spec_bw:.0f} GB/s spec)" if spec_bw else ""

    lines = [
        f"# Empirical CHIP_SPEC: {r['chip_name']}",
        f"_Auto-probed on {ts} via `probe_chip.py` ({r['backend']}) — zero hardcoded chip answers._",
        "",
        "## 1. Key Discovered Cliffs",
        f"- **Host Dispatch Floor:** `{disp['dispatch_us']} us` (`{disp['dispatch_ms']} ms`) -> size benchmarks so roofline `>= {disp['min_bench_ms']} ms`.",
        f"- **Measured Sustained HBM Ceiling:** **`{ceil_bw} GB/s`**{ceil_pct} — use THIS as the primary `% of measured ceiling` denominator.",
        f"- **DMA / Burst Saturation Knee:** `{hbm['burst_knee_kb']} KB` (`{hbm['burst_knee_label']}`, >=90% of ceiling).",
    ]
    if hbm.get("strided_penalty_ratio"):
        lines.append(f"- **Uncoalesced Strided Penalty:** `{hbm['strided_penalty_ratio']}x` slower than coalesced streaming.")

    if casts["emulated_traps"]:
        trap_s = ", ".join(f"`{t['cast']}` ({t['ratio']}x slower vs fastest same-width peer)" for t in casts["emulated_traps"])
        lines.append(f"- **Emulated / Slow Cast Traps:** {trap_s}")
    else:
        lines.append("- **Emulated / Slow Cast Traps:** none detected (`>= 1.40x` threshold).")
    if casts["unsupported_casts"]:
        lines.append(f"- **Unsupported Direct Casts:** {', '.join(f'`{c}`' for c in casts['unsupported_casts'])}")

    cliff = regs.get("spill_cliff")
    if cliff:
        lines.append(f"- **Register / VREG Spill Cliff:** starts around **`{cliff['spill_cliff_kb']} KB`** live accumulators (`{cliff['ratio']}x` per-acc cost jump).")
    else:
        lines.append("- **Register / VREG Spill Cliff:** no `>= 1.35x` cliff triggered within tested range.")

    # HBM table
    lines += [
        "",
        f"## 2. HBM Copy Sweep ({hbm['tensor_mb_rw']} MB R+W)",
        "| Config | Tile KB | Time (ms) | Achieved GB/s | % Measured Ceiling |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in hbm["sweep"]:
        if "gbps" in row:
            pct = 100.0 * row["gbps"] / ceil_bw if ceil_bw else 0.0
            lines.append(f"| `{row['label']}` | {row['tile_kb']} | {row['ms']:.4f} | **{row['gbps']:.1f}** | {pct:.1f}% |")
        else:
            lines.append(f"| `{row['label']}` | {row['tile_kb']} | ERR | — | `{row['error']}` |")

    # Cast table
    lines += [
        "",
        f"## 3. Dtype Cast Matrix ({casts['reps']} chained casts/elem)",
        "| Cast | Status | Time (ms) | ns / 1M casts | vs Fastest Peer |",
        "|---|---|---:|---:|---:|",
    ]
    for row in casts["sweep"]:
        c = f"`{row['src']}->{row['dst']}`"
        if row["status"] == "OK":
            ratio = row.get("ratio_vs_fastest_peer", 1.0)
            flag = " **TRAP**" if ratio >= 1.40 else ""
            lines.append(f"| {c} | OK | {row['ms']:.4f} | {row['ns_per_M_casts']:.1f} | {ratio:.2f}x{flag} |")
        else:
            lines.append(f"| {c} | UNSUPPORTED | — | — | `{row['error'][:60]}` |")

    # Register spill table
    lines += [
        "",
        "## 4. Register / VREG Live Accumulator Sweep",
        "| Live Footprint (KB) | Time (ms) | ns / acc-step | vs Baseline | Notes |",
        "|---:|---:|---:|---:|---|",
    ]
    for row in regs["sweep"]:
        cost_key = "ns_per_vreg_step" if "ns_per_vreg_step" in row else "ns_per_acc_step"
        if cost_key in row:
            extra = []
            if row.get("n_vregs") is not None:
                extra.append(f"{row['n_vregs']} VREGs")
            if row.get("n_regs") is not None:
                extra.append(f"{row['n_regs']} regs/thr")
            if row.get("n_spills"):
                extra.append(f"**{row['n_spills']} spills**")
            lines.append(
                f"| {row['live_kb']} | {row['ms']:.4f} | {row[cost_key]:.2f} | {row.get('ratio_vs_base', 1.0):.2f}x | {', '.join(extra)} |"
            )
        else:
            lines.append(f"| {row['live_kb']} | ERR | — | — | `{row['error'][:60]}` |")

    return "\n".join(lines) + "\n"


def run_probe(backend_choice: str, timeout: int) -> dict:
    target = detect_backend(backend_choice)
    script = PROBE_SCRIPTS[target.name]
    print(f"Probing {target.name} via {script.name} (isolated subprocess)...", flush=True)
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=timeout)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("PROBE_JSON:"):
            return json.loads(line.removeprefix("PROBE_JSON:"))
    tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-12:])
    raise RuntimeError(f"Probe subprocess failed ({proc.returncode}):\n{tail}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Empirical Phase-1 silicon prober (auto-generates chips/<chip>.md).")
    ap.add_argument("--backend", default="auto", choices=("auto", *PROBE_SCRIPTS))
    ap.add_argument("--out-dir", default="chips", help="Directory for generated chip spec files")
    ap.add_argument("--timeout", type=int, default=300, help="Subprocess timeout in seconds")
    args = ap.parse_args()

    report = run_probe(args.backend, args.timeout)
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = report["chip_slug"]
    json_path = out_dir / f"{slug}.json"
    md_path = out_dir / f"{slug}.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = format_chip_spec_md(report)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
