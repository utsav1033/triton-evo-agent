"""Silicon-agnostic backend registry, subprocess wall, and roofline bottleneck diagnoser.

To target any new custom inference chip (e.g., Trainium, Groq, AMD ROCm, custom NPU):
  1. Write a standalone verifier script emitting BASELINE_JSON:{...} and VERIFY_JSON:{...}.
  2. Add one SiliconTarget entry to BACKENDS below.
The core evolutionary loop (evolve.py) never imports torch, triton, jax, or any vendor SDK.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class VerifyOutcome:
    passed: bool
    failed_stage: str | None
    message: str
    max_abs_err: float = 0.0
    latency_ms: float | None = None


@dataclass(frozen=True)
class SiliconTarget:
    name: str
    dsl_name: str
    verifier_script: Path
    code_markers: tuple[str, ...]
    never_rules: str
    dsl_rules: str
    opt_hints: str
    supports_scale: bool = False

    def baseline_cmd(self, op_name: str, scale: str = "auto") -> list[str]:
        cmd = [sys.executable, str(self.verifier_script), "--op", op_name, "--baseline-json"]
        if self.supports_scale:
            cmd += ["--scale", scale]
        return cmd

    def verify_cmd(self, op_name: str, kernel_path: Path, scale: str = "auto") -> list[str]:
        cmd = [
            sys.executable, str(self.verifier_script),
            "--op", op_name, "--kernel", str(kernel_path), "--bench", "--json",
        ]
        if self.supports_scale and scale in ("70b", "8b"):
            cmd += ["--scale", scale]
        return cmd

    def winner_path(self, op_name: str) -> Path:
        if self.name == "triton_gpu":
            return ROOT / "winners" / f"winning_{op_name}.py"
        return ROOT / "winners" / self.name / f"winning_{op_name}.py"


BACKENDS: dict[str, SiliconTarget] = {
    "triton_gpu": SiliconTarget(
        name="triton_gpu",
        dsl_name="OpenAI Triton (NVIDIA CUDA GPU)",
        verifier_script=ROOT / "verify.py",
        code_markers=("@triton", "triton.jit"),
        never_rules="torch.nn.functional, torch.matmul, @, mean/rsqrt/silu host fallbacks, in-place input mutation",
        dsl_rules=(
            "Use @triton.jit / @triton.autotune launched via kernel[grid](...), mask non-pow2 dims, "
            "accumulate in tl.float32, output ONLY one ```python``` code block."
        ),
        opt_hints=(
            "tiling, 128-byte coalesced loads, L2 eviction_policy ('evict_first' streaming / 'evict_last' weights), "
            "register reuse, @triton.autotune configs, or Split-K for GEMV"
        ),
        supports_scale=False,
    ),
    "pallas_tpu": SiliconTarget(
        name="pallas_tpu",
        dsl_name="JAX Pallas (Mosaic TPU)",
        verifier_script=ROOT / "tpu" / "verify_tpu.py",
        code_markers=("pallas_call", "jax.experimental.pallas"),
        never_rules="host-side jax.nn.silu/sigmoid/lax.dot/lax.rsqrt/@ fallbacks outside Pallas kernel, importing tpu.pallas_kernels",
        dsl_rules=(
            "Use pl.pallas_call(...) with explicit pl.BlockSpec and pltpu.CompilerParams(dimension_semantics=...). "
            "Every 2D BlockSpec last-2 dims must be divisible by (8, 128) or equal to the array dim. "
            "Pad inputs to tile multiples before pallas_call and slice [:orig_m, :orig_n] after. "
            "Accumulate in jnp.float32, return bfloat16, output ONLY one ```python``` code block."
        ),
        opt_hints=(
            "512 KB–1 MB VMEM DMA tiles, dimension_semantics=('parallel',...) double-buffering, "
            "keeping accumulators <= 32-64 KB inside the 128 KB VREG file (avoid spills), "
            "native signed int32->float32 (V_CVT_S32_F32) instead of emulated uint32->float32, "
            "and hoisting constant zero-point offsets out of inner K-loops"
        ),
        supports_scale=True,
    ),
}


def detect_backend(choice: str = "auto") -> SiliconTarget:
    """Detect active accelerator without importing vendor SDKs in the parent process."""
    if choice != "auto":
        if choice not in BACKENDS:
            raise ValueError(f"Unknown backend '{choice}'. Available: {sorted(BACKENDS)}")
        return BACKENDS[choice]

    # Fast device-node / env checks (zero SDK import, never locks single-client accelerators like TPU).
    if Path("/dev/nvidia0").exists() or shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and "GPU " in r.stdout:
                return BACKENDS["triton_gpu"]
        except Exception:
            pass
    if (
        Path("/dev/accel0").exists()
        or any(Path("/dev/vfio").glob("[0-9]*"))
        or os.environ.get("COLAB_TPU_ADDR")
        or os.environ.get("TPU_NAME")
        or os.environ.get("PJRT_DEVICE", "").upper() == "TPU"
    ):
        return BACKENDS["pallas_tpu"]

    # Subprocess fallback probe (exits cleanly so device locks are immediately released).
    probe = subprocess.run(
        [sys.executable, "-c", "import jax; print(jax.default_backend())"],
        capture_output=True, text=True, timeout=15,
    )
    if probe.returncode == 0 and "tpu" in probe.stdout.lower():
        return BACKENDS["pallas_tpu"]
    return BACKENDS["triton_gpu"]


def run_baseline(target: SiliconTarget, op_name: str, scale: str = "auto", timeout: int = 120) -> dict:
    """Collect hardware profile + baselines in a short-lived subprocess (never locks device in parent)."""
    proc = subprocess.run(target.baseline_cmd(op_name, scale), capture_output=True, text=True, timeout=timeout)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("BASELINE_JSON:"):
            return json.loads(line.removeprefix("BASELINE_JSON:"))
    tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-8:])
    raise RuntimeError(f"Baseline probe failed for {target.name}/{op_name}:\n{tail}")


def run_verify(target: SiliconTarget, op_name: str, kernel_path: Path, scale: str, timeout: int) -> VerifyOutcome:
    """Run 5-stage anti-cheat verification + benchmark behind an isolated subprocess wall."""
    try:
        proc = subprocess.run(
            target.verify_cmd(op_name, kernel_path, scale),
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return VerifyOutcome(False, "timeout", f"Subprocess exceeded {timeout}s timeout")

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("VERIFY_JSON:"):
            return VerifyOutcome(**json.loads(line.removeprefix("VERIFY_JSON:")))
    err = (proc.stderr or proc.stdout).strip().splitlines()
    tail = " | ".join(err[-3:]) if err else f"exit code {proc.returncode}"
    return VerifyOutcome(False, "crash", f"Subprocess crashed: {tail}")


def diagnose(target: SiliconTarget, baseline: dict, outcome: VerifyOutcome) -> str:
    """Classify WHY a candidate failed or stalled using roofline + hardware profile."""
    if not outcome.passed or outcome.latency_ms is None:
        msg = outcome.message
        if outcome.failed_stage == "1_static_ast":
            return f"ANTI_CHEAT_VIOLATION: {msg}"
        if any(k in msg for k in ("divisible by 8", "divisible by 128", "Mosaic", "LOWERING", "BlockSpec")):
            return f"LOWERING_CONSTRAINT ({target.name}): {msg} — enforce native tile alignment & valid BlockSpecs."
        if any(k in msg.lower() for k in ("out of memory", "vmem", "shared memory", "register")):
            return f"SRAM_OR_REG_OVERFLOW: {msg} — shrink tile dimensions to fit on-chip scratchpad/registers."
        if "allclose" in msg.lower() or "nan" in msg.lower() or "inf" in msg.lower():
            return f"NUMERICAL_BUG: {msg} — check fp32 accumulation, masking/padding bounds, or zero-point offset."
        return f"EXECUTION_FAIL ({outcome.failed_stage}): {msg}"

    ms = outcome.latency_ms
    dispatch = baseline.get("dispatch_ms") or 0.0
    peak_bw = baseline.get("peak_hbm_bw_gbps")
    nbytes = baseline.get("nbytes") or 0
    gbps = (nbytes / (ms * 1e-3)) / 1e9 if ms > 0 else 0.0
    pct_bw = (100.0 * gbps / peak_bw) if peak_bw else None

    if dispatch > 0 and ms <= 1.35 * dispatch:
        return (
            f"DISPATCH_BOUND ({ms:.4f} ms vs {dispatch:.4f} ms host floor): "
            "kernel is masked by host dispatch overhead; upscale problem size."
        )
    if pct_bw is not None and pct_bw >= 75.0:
        return (
            f"HBM_WALL ({pct_bw:.1f}% peak BW = {gbps:.1f} GB/s): near memory ceiling — "
            "ALU micro-tweaks won't help; only better DMA/L2 pipelining or cross-op fusion moves the needle."
        )
    if pct_bw is not None and pct_bw < 50.0:
        return (
            f"COMPUTE_OR_SPILL_BOUND ({pct_bw:.1f}% peak BW = {gbps:.1f} GB/s): HBM is >50% idle — "
            f"bottleneck is unpack/compute overhead or register spills; focus on {target.opt_hints}."
        )
    return (
        f"PIPELINE_OR_TILE_BOUND ({pct_bw:.1f}% peak BW = {gbps:.1f} GB/s): "
        f"moderate BW — tune {target.opt_hints}."
    )
