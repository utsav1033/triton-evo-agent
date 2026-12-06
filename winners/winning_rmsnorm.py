"""Gen 3 silicon-aware Triton RMSNorm (L2 evict_first on x, evict_last on weight, minimal launch overhead)."""

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=16, num_stages=1),
    ],
    key=["N"],
)
@triton.jit
def _rmsnorm_single_pass_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    stride_x,
    stride_y,
    N,
    inv_N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * inv_N + eps)
    tl.store(Y_ptr + row * stride_y + cols, (x * (inv_rms * w)).to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_chunked_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    stride_x,
    stride_y,
    N,
    inv_N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = X_ptr + row * stride_x
    y_row = Y_ptr + row * stride_y

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    inv_rms = tl.rsqrt(tl.sum(acc, axis=0) * inv_N + eps)

    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        tl.store(y_row + cols, (x * (inv_rms * w)).to(Y_ptr.dtype.element_ty), mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    M, N = x.shape
    y = torch.empty_like(x)
    inv_n = 1.0 / float(N)

    block_n = triton.next_power_of_2(N)
    if block_n <= 8192:
        _rmsnorm_single_pass_kernel[(M,)](
            x, weight, y, x.stride(0), y.stride(0), N, inv_n, eps, BLOCK_N=block_n
        )
    else:
        _rmsnorm_chunked_kernel[(M,)](
            x, weight, y, x.stride(0), y.stride(0), N, inv_n, eps, BLOCK_N=4096, num_warps=8
        )
    return y
