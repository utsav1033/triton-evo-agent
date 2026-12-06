"""GPU hardware profiler and memory-bandwidth roofline calculator."""

from dataclasses import dataclass
import torch

# Ordered most-specific first; peak theoretical HBM/GDDR bandwidth in GB/s (decimal).
KNOWN_GPU_BW_GBPS: list[tuple[tuple[str, ...], float]] = [
    (("H100", "PCIE"), 2000.0),
    (("H100",), 3350.0),
    (("A100", "80GB", "SXM"), 2039.0),
    (("A100", "80GB"), 1935.0),
    (("A100",), 1555.0),
    (("RTX PRO 6000",), 1597.0),
    (("RTX 4090",), 1008.0),
    (("L4",), 300.0),
    (("T4",), 320.0),
]

# Fallback opt-in shared memory per block (KB) by (major, minor) compute capability.
ARCH_SRAM_KB: dict[tuple[int, int], int] = {
    (7, 5): 64,   # Turing (T4)
    (8, 0): 164,  # Ampere (A100)
    (8, 6): 100,  # Ampere (RTX 30xx / A10)
    (8, 9): 100,  # Ada (L4 / RTX 4090)
    (9, 0): 228,  # Hopper (H100)
    (12, 0): 100, # Blackwell (RTX PRO 6000 / G4)
}


@dataclass(frozen=True)
class GPUProfile:
    name: str
    arch: str
    sm_count: int
    sram_per_block_kb: int
    vram_gb: float
    peak_hbm_bw_gbps: float | None


def lookup_peak_bw_gbps(gpu_name: str) -> float | None:
    """Map a CUDA device name to its datasheet peak HBM bandwidth (GB/s)."""
    upper = gpu_name.upper()
    for tokens, bw in KNOWN_GPU_BW_GBPS:
        if all(tok in upper for tok in tokens):
            return bw
    return None


def _query_sram_per_block_kb(props, device: int) -> int:
    sram = getattr(props, "shared_memory_per_block_optin", 0) or getattr(
        props, "shared_memory_per_block", 0
    )
    if sram:
        return int(sram // 1024)
    try:
        import triton

        sram = triton.runtime.driver.active.utils.get_device_properties(device).get(
            "max_shared_mem", 0
        )
        if sram:
            return int(sram // 1024)
    except Exception:
        pass
    return ARCH_SRAM_KB.get((props.major, props.minor), 48)


def get_gpu_profile(device: int = 0) -> GPUProfile:
    """Query CUDA device properties and build a silicon profile."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to profile hardware.")
    props = torch.cuda.get_device_properties(device)
    return GPUProfile(
        name=props.name,
        arch=f"sm_{props.major}{props.minor}",
        sm_count=props.multi_processor_count,
        sram_per_block_kb=_query_sram_per_block_kb(props, device),
        vram_gb=props.total_memory / (1024**3),
        peak_hbm_bw_gbps=lookup_peak_bw_gbps(props.name),
    )


def roofline_ms(total_bytes: int, peak_bw_gbps: float | None) -> float | None:
    """Theoretical minimum latency (ms) for a memory-bound kernel."""
    if not peak_bw_gbps:
        return None
    return total_bytes / (peak_bw_gbps * 1e6)


def achieved_bw_gbps(total_bytes: int, latency_ms: float) -> float:
    """Effective memory bandwidth (GB/s) from bytes moved and latency (ms)."""
    return total_bytes / (latency_ms * 1e6)


def format_hw_prompt(profile: GPUProfile, op_name: str, total_bytes: int) -> str:
    """Format a compact hardware spec + roofline latency block for LLM prompts."""
    bw_str = f"{profile.peak_hbm_bw_gbps:.0f} GB/s" if profile.peak_hbm_bw_gbps else "Unknown"
    floor = roofline_ms(total_bytes, profile.peak_hbm_bw_gbps)
    floor_str = f"{floor:.4f} ms" if floor is not None else "Unknown"
    return (
        f"Target Hardware: {profile.name} ({profile.arch})\n"
        f"- SMs: {profile.sm_count} | SRAM/block: {profile.sram_per_block_kb} KB"
        f" | VRAM: {profile.vram_gb:.1f} GB | Peak HBM BW: {bw_str}\n"
        f"- Op: {op_name} | Min HBM traffic: {total_bytes / 1e6:.2f} MB"
        f" | Roofline floor: {floor_str}\n"
        f"- Optimization target: coalesce global loads/stores, maximize occupancy across "
        f"{profile.sm_count} SMs, stay within {profile.sram_per_block_kb} KB SRAM/block."
    )


if __name__ == "__main__":
    prof = get_gpu_profile(0)
    print(format_hw_prompt(prof, op_name="rmsnorm", total_bytes=16_785_408))
