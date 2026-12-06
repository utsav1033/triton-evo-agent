"""SwiGLU reference implementation, roofline byte calculator, and test cases."""

import torch
import torch.nn.functional as F

OP_NAME = "swiglu"
ENTRYPOINT = "swiglu"
DEFAULT_DTYPE = torch.float16
RTOL = 1e-2
ATOL = 1e-2
BENCH_SHAPE = (256, 14336)  # 22.02 MB fp16 traffic (~0.0688 ms roofline on T4)

SIGNATURE_DOC = (
    "def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor\n"
    "- gate: 2D contiguous CUDA tensor of shape (M, N), dtype float16 (or bfloat16/float32)\n"
    "- up: 2D contiguous CUDA tensor of shape (M, N), matching gate.dtype and gate.device\n"
    "- Computes: silu(gate) * up = (gate * sigmoid(gate)) * up\n"
    "- Returns: tensor of shape (M, N), matching gate.dtype and gate.device\n"
    "- Requirement: compute sigmoid/silu and product in float32 to prevent fp16 overflow."
)


def reference(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Ground-truth SwiGLU with float32 accumulation."""
    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    return (F.silu(g) * u).to(gate.dtype)


def total_bytes(gate: torch.Tensor, up: torch.Tensor) -> int:
    """Minimum HBM bytes moved: read gate + read up + write output."""
    return 3 * gate.numel() * gate.element_size()


def make_inputs(
    rows: int,
    hidden: int,
    device: str = "cuda",
    dtype: torch.dtype = DEFAULT_DTYPE,
    seed: int = 0,
) -> tuple[tuple[torch.Tensor, torch.Tensor], dict]:
    gen = torch.Generator(device=device).manual_seed(seed)
    gate = torch.randn((rows, hidden), device=device, dtype=dtype, generator=gen)
    up = torch.randn((rows, hidden), device=device, dtype=dtype, generator=gen)
    return (gate, up), {}


def bench_inputs(device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE):
    return make_inputs(*BENCH_SHAPE, device=device, dtype=dtype, seed=42)


def smoke_inputs(device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE):
    return make_inputs(16, 4096, device=device, dtype=dtype, seed=1)


def sweep_inputs(
    device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE
) -> list[tuple[str, tuple, dict]]:
    """Multi-shape sweep covering single-token decode, batched decode, and non-pow2 dims."""
    shapes = [
        (1, 14336),    # single-token decode (Llama-3 8B FFN)
        (1, 11008),    # single-token decode (Llama-2 7B FFN)
        (17, 6144),    # prime rows + non-pow2 dim
        (64, 4097),    # odd hidden dim (masking edge case)
        (128, 11008),  # batched decode
        (256, 16384),  # wide power-of-two FFN
    ]
    return [
        (f"shape_{m}x{n}", *make_inputs(m, n, device=device, dtype=dtype, seed=i + 10))
        for i, (m, n) in enumerate(shapes)
    ]


def edge_inputs(
    device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE
) -> list[tuple[str, tuple, dict]]:
    """Numerical stability edge cases (zeros, fp16 exp overflow, extreme scales)."""
    shape = (8, 4096)
    gen = torch.Generator(device=device).manual_seed(99)

    zeros = torch.zeros(shape, device=device, dtype=dtype)
    # exp(50) overflows fp16 max (65504); catches kernels that omit fp32 upcasting.
    neg_large = torch.full(shape, -50.0, device=device, dtype=dtype)
    pos_large = torch.full(shape, 50.0, device=device, dtype=dtype)
    ones = torch.ones(shape, device=device, dtype=dtype)

    mixed_g = torch.randn(shape, device=device, dtype=dtype, generator=gen) * 15.0
    mixed_u = torch.randn(shape, device=device, dtype=dtype, generator=gen)
    mixed_u[:4] *= 1e-4
    mixed_u[4:] *= 5.0

    return [
        ("all_zeros", (zeros, zeros), {}),
        ("large_negative_gate", (neg_large, ones), {}),
        ("large_positive_gate", (pos_large, ones), {}),
        ("mixed_extreme_scales", (mixed_g, mixed_u), {}),
    ]
