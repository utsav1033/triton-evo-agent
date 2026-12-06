"""W4A16 GEMV reference implementation, roofline byte calculator, and test cases."""

import torch

OP_NAME = "w4a16"
ENTRYPOINT = "w4a16"
DEFAULT_DTYPE = torch.float16
RTOL = 2e-2
ATOL = 2e-2
BENCH_SHAPE = (1, 4096, 4096)  # 8.41 MB traffic (~0.0263 ms roofline on T4)

SIGNATURE_DOC = (
    "def w4a16(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor\n"
    "- x: 2D contiguous CUDA tensor of shape (M, K), dtype float16\n"
    "- qweight: 2D contiguous CUDA tensor of shape (K, N // 8), dtype int32;\n"
    "  packs 8 unsigned 4-bit weights [0..15] LSB-first along N (shifts 0,4,8,12,16,20,24,28)\n"
    "- scales: 2D contiguous CUDA tensor of shape (1, N), dtype float16\n"
    "- Dequantize: w = (unpacked_u4 - 8.0) * scales; output = x @ w\n"
    "- Returns: 2D CUDA tensor of shape (M, N), dtype float16, on x.device\n"
    "- Requirement: unpack 4-bit weights inside Triton registers and accumulate in float32."
)


def reference(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Ground-truth W4A16 GEMV/GEMM with float32 accumulation."""
    k, n_packed = qweight.shape
    n = n_packed * 8
    shifts = torch.arange(0, 32, 4, device=x.device, dtype=torch.int32)
    unpacked = ((qweight.unsqueeze(-1) >> shifts) & 0xF).reshape(k, n)
    w = (unpacked.to(torch.float32) - 8.0) * scales.to(torch.float32)
    return (x.to(torch.float32) @ w).to(x.dtype)


def total_bytes(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor) -> int:
    """Minimum HBM bytes moved: read x + read qweight + read scales + write output."""
    m = x.shape[0]
    n = qweight.shape[1] * 8
    return (
        x.numel() * x.element_size()
        + qweight.numel() * qweight.element_size()
        + scales.numel() * scales.element_size()
        + m * n * x.element_size()
    )


def make_inputs(
    m: int,
    k: int,
    n: int,
    device: str = "cuda",
    dtype: torch.dtype = DEFAULT_DTYPE,
    seed: int = 0,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], dict]:
    assert n % 8 == 0, f"N must be divisible by 8 for 4-bit int32 packing, got {n}"
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((m, k), device=device, dtype=dtype, generator=gen)
    qweight = torch.randint(-(2**31), 2**31 - 1, (k, n // 8), device=device, dtype=torch.int32, generator=gen)
    scales = torch.randn((1, n), device=device, dtype=dtype, generator=gen) * 0.01
    return (x, qweight, scales), {}


def bench_inputs(device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE):
    return make_inputs(*BENCH_SHAPE, device=device, dtype=dtype, seed=42)


def smoke_inputs(device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE):
    return make_inputs(1, 1024, 1024, device=device, dtype=dtype, seed=1)


def sweep_inputs(
    device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE
) -> list[tuple[str, tuple, dict]]:
    """Multi-shape sweep covering decode M=1, batched decode, and non-pow2 K/N."""
    shapes = [
        (1, 4096, 4096),   # single-token decode (Llama 8B square proj)
        (1, 4096, 14336),  # single-token decode (FFN up-proj, non-pow2 N)
        (1, 1536, 3072),   # non-pow2 K and N
        (1, 4096, 1032),   # N % 8 == 0, not multiple of 128 (masking edge case)
        (4, 2048, 2048),   # small batched decode
        (16, 4096, 4096),  # batched decode
    ]
    return [
        (f"shape_{m}x{k}x{n}", *make_inputs(m, k, n, device=device, dtype=dtype, seed=i + 10))
        for i, (m, k, n) in enumerate(shapes)
    ]


def edge_inputs(
    device: str = "cuda", dtype: torch.dtype = DEFAULT_DTYPE
) -> list[tuple[str, tuple, dict]]:
    """Numerical & bit-unpacking edge cases (zero x, centered 8s, min/max nibbles)."""
    m, k, n = 1, 1024, 1024
    gen = torch.Generator(device=device).manual_seed(99)
    x_rand = torch.randn((m, k), device=device, dtype=dtype, generator=gen)
    x_zero = torch.zeros((m, k), device=device, dtype=dtype)
    s_small = torch.full((1, n), 1e-3, device=device, dtype=dtype)

    # Signed int32 representations of 0x88888888 (all 8s -> 0), 0x00000000 (-8), 0xFFFFFFFF (+7).
    q_center = torch.full((k, n // 8), -2004318072, device=device, dtype=torch.int32)
    q_min = torch.zeros((k, n // 8), device=device, dtype=torch.int32)
    q_max = torch.full((k, n // 8), -1, device=device, dtype=torch.int32)

    return [
        ("zero_activations", (x_zero, q_max, s_small), {}),
        ("centered_zero_weights", (x_rand, q_center, s_small), {}),
        ("all_min_nibbles", (x_rand, q_min, s_small), {}),
        ("all_max_nibbles", (x_rand, q_max, s_small), {}),
    ]
