"""Silicon-aware single-pass Triton RMSNorm kernel (tuned for T4 sm_75 + general CUDA)."""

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
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Stream each row once (evict_first) while pinning shared weights in L2 (evict_last).
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

    var = tl.sum(x * x, axis=0) / N
    inv_rms = tl.rsqrt(var + eps)
    y = (x * inv_rms) * w
    tl.store(Y_ptr + row * stride_y + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_chunked_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    stride_x,
    stride_y,
    N,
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
    inv_rms = tl.rsqrt(tl.sum(acc, axis=0) / N + eps)

    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        tl.store(y_row + cols, ((x * inv_rms) * w).to(Y_ptr.dtype.element_ty), mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    assert x.ndim == 2 and weight.ndim == 1 and x.shape[1] == weight.shape[0]
    x_c = x.contiguous()
    w_c = weight.contiguous()
    M, N = x_c.shape
    y = torch.empty_like(x_c)

    block_n = triton.next_power_of_2(N)
    if block_n <= 8192:
        _rmsnorm_single_pass_kernel[(M,)](
            x_c, w_c, y, x_c.stride(0), y.stride(0), N, eps, BLOCK_N=block_n
        )
    else:
        _rmsnorm_chunked_kernel[(M,)](
            x_c, w_c, y, x_c.stride(0), y.stride(0), N, eps, BLOCK_N=4096, num_warps=8
        )
    return y
