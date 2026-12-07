"""TPU hardware profiler and HBM memory-bandwidth roofline calculator."""

from dataclasses import dataclass
import jax

# Ordered most-specific first; peak per-chip HBM bandwidth (GB/s), VMEM (MB), MXU dims.
KNOWN_TPU_SPECS: list[tuple[str, tuple[float, int, str]]] = [
    ("V6E", (1638.0, 128, "256x256")),
    ("V5P", (2765.0, 128, "128x128")),
    ("V5E", (819.0, 128, "128x128")),
    ("V5 LITE", (819.0, 128, "128x128")),  # Colab reports TPU v5e as "TPU v5 lite"
    ("V4", (1200.0, 128, "128x128")),
    ("V3", (900.0, 32, "128x128")),
    ("V2", (600.0, 32, "128x128")),
]


@dataclass(frozen=True)
class TPUProfile:
    name: str
    chip_count: int
    mxu_dims: str
    vmem_mb: int
    peak_hbm_bw_gbps: float | None


def lookup_tpu_spec(device_kind: str) -> tuple[float | None, int, str]:
    upper = device_kind.upper()
    for token, spec in KNOWN_TPU_SPECS:
        if token in upper:
            return spec
    return None, 128, "128x128"


def get_tpu_profile() -> TPUProfile:
    """Query JAX TPU runtime and build a silicon profile."""
    devs = jax.devices()
    if not devs or devs[0].platform != "tpu":
        raise RuntimeError(f"TPU runtime required; detected platform: {devs[0].platform if devs else 'none'}")
    kind = getattr(devs[0], "device_kind", str(devs[0]))
    bw, vmem, mxu = lookup_tpu_spec(kind)
    return TPUProfile(
        name=kind,
        chip_count=len(devs),
        mxu_dims=mxu,
        vmem_mb=vmem,
        peak_hbm_bw_gbps=bw,
    )


def roofline_ms(total_bytes: int, peak_bw_gbps: float | None) -> float | None:
    if not peak_bw_gbps:
        return None
    return total_bytes / (peak_bw_gbps * 1e6)


def achieved_bw_gbps(total_bytes: int, latency_ms: float) -> float:
    return total_bytes / (latency_ms * 1e6)


if __name__ == "__main__":
    p = get_tpu_profile()
    bw = f"{p.peak_hbm_bw_gbps:.0f} GB/s" if p.peak_hbm_bw_gbps else "Unknown"
    print(f"TPU: {p.name} (x{p.chip_count}) | MXU: {p.mxu_dims} | VMEM: {p.vmem_mb} MB | Peak HBM BW: {bw}")
