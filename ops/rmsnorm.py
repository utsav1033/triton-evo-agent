"""RMSNorm reference implementation, roofline byte calculator, and test cases."""

import torch

OP_NAME = "rmsnorm"
ENTRYPOINT = "rmsnorm"
DEFAULT_DTYPE = torch.float16
RTOL = 1e-2
ATOL = 1e-2
BENCH_SHAPE = (1024, 4096)  # 16.79 MB fp16 traffic (~0.0525 ms roofline on T4)

SIGNATURE_DOC = (
    "def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor\n"
    "- x: 2D contiguous CUDA tensor of shape (M, N), dtype float16 (or bfloat16/float32)\n"
    "- weight: 1D contiguous CUDA tensor of shape (N,), matching x.dtype\n"
    "- Returns: tensor of shape (M, N), matching x.dtype and x.device\n"
    "- Requirement: accumulate mean(x^2) and rsqrt in float32 to prevent fp16 overflow."
)


def reference(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Ground-truth RMSNorm with float32 accumulation."""
    x_fp32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * inv_rms * weight.to(torch.float32)).to(x.dtype)


def total_bytes(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> int:
    """Minimum HBM bytes moved: read x + read weight + write output."""
    return (2 * x.numel() * x.element_size()) + (weight.numel() * weight.element_size())


def make_inputs(
    rows: int,
    hidden: int,
    device: str = "cuda",
    dtype: torch.dtype = DEFAULT_DTYPE,
    eps: float = 1e-6,
    seed: int = 0,
) -> tuple[tuple[torch.Tensor, torch.Tensor], dict]:
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((rows, hidden), device=device, dtype=dtype, generator=gen)
    w = torch.randn((hidden,), device=device, dtype=dtype, generator=gen) * 0.5 + 1.0
    return (x, w), {"eps": eps}


def bench_inputs(device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE):
    return make_inputs(*BENCH_SHAPE, device=device, dtype=dtype, seed=42)


def smoke_inputs(device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE):
    return make_inputs(16, 4096, device=device, dtype=dtype, seed=1)


def sweep_inputs(
    device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE
) -> list[tuple[str, tuple, dict]]:
    """Multi-shape sweep covering decode M=1, batched decode, and non-pow2 hidden dims."""
    shapes = [
        (1, 4096),     # single-token decode (Llama-3 8B)
        (1, 1536),     # non-pow2 decode hidden dim
        (17, 3072),    # prime rows + non-pow2 hidden dim
        (64, 4097),    # odd hidden dim (masking edge case)
        (128, 5120),   # Llama-2 13B hidden dim
        (512, 8192),   # Llama-3 70B hidden dim
    ]
    return [
        (f"shape_{m}x{n}", *make_inputs(m, n, device=device, dtype=dtype, seed=i + 10))
        for i, (m, n) in enumerate(shapes)
    ]


def edge_inputs(
    device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE
) -> list[tuple[str, tuple, dict]]:
    """Numerical stability edge cases (zero variance, fp16 overflow, mixed scales)."""
    hidden = 4096
    w_ones = torch.ones((hidden,), device=device, dtype=dtype)
    gen = torch.Generator(device=device).manual_seed(99)

    zeros = torch.zeros((8, hidden), device=device, dtype=dtype)
    near_zero = torch.full((8, hidden), 1e-4, device=device, dtype=dtype)
    near_zero += torch.randn((8, hidden), device=device, dtype=dtype, generator=gen) * 1e-5

    # 500^2 = 250,000 > fp16 max (65,504); catches kernels that omit fp32 accumulation.
    large = (torch.randn((8, hidden), device=device, dtype=dtype, generator=gen).sign() * 500.0).to(
        dtype
    )

    mixed = torch.randn((8, hidden), device=device, dtype=dtype, generator=gen)
    mixed[:4] *= 1e-3
    mixed[4:] *= 300.0
    w_mixed = (torch.randn((hidden,), device=device, dtype=dtype, generator=gen) * 0.25 + 1.0).to(
        dtype
    )

    return [
        ("all_zeros", (zeros, w_ones), {"eps": 1e-6}),
        ("near_zero_variance", (near_zero, w_ones), {"eps": 1e-6}),
        ("large_fp16_overflow", (large, w_ones), {"eps": 1e-6}),
        ("mixed_extreme_scales", (mixed, w_mixed), {"eps": 1e-5}),
    ]
