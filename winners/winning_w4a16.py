"""Gen 4 Split-K W4A16 GEMV/GEMM: zero-barrier epilogue, BLOCK_K=128/256, full-SM reducer."""

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_K": 64, "BLOCK_NP": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_K": 128, "BLOCK_NP": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_K": 128, "BLOCK_NP": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_K": 256, "BLOCK_NP": 8}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_K": 256, "BLOCK_NP": 16}, num_warps=8, num_stages=1),
    ],
    key=["K", "N_packed"],
)
@triton.jit
def _w4a16_splitk_kernel(
    X_ptr,
    QW_ptr,
    Partial_ptr,
    M,
    K,
    N_packed,
    N,
    stride_xm,
    stride_qk,
    stride_pk,
    stride_pm,
    SPLIT_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_NP: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)

    np_offs = pid_n * BLOCK_NP + tl.arange(0, BLOCK_NP)
    np_mask = np_offs < N_packed

    k_per_split = (K + SPLIT_K - 1) // SPLIT_K
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc0 = tl.zeros([BLOCK_NP], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_NP], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_NP], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_NP], dtype=tl.float32)
    acc4 = tl.zeros([BLOCK_NP], dtype=tl.float32)
    acc5 = tl.zeros([BLOCK_NP], dtype=tl.float32)
    acc6 = tl.zeros([BLOCK_NP], dtype=tl.float32)
    acc7 = tl.zeros([BLOCK_NP], dtype=tl.float32)
    sum_x = 0.0

    x_base = X_ptr + pid_m * stride_xm
    for k in range(k_start, k_end, BLOCK_K):
        k_offs = k + tl.arange(0, BLOCK_K)
        k_mask = k_offs < k_end

        x_tile = tl.load(x_base + k_offs, mask=k_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        qw = tl.load(
            QW_ptr + k_offs[:, None] * stride_qk + np_offs[None, :],
            mask=k_mask[:, None] & np_mask[None, :],
            other=0,
            eviction_policy="evict_first",
        ).to(tl.uint32, bitcast=True)
        sum_x += tl.sum(x_tile, axis=0)
        x_col = x_tile[:, None]

        acc0 += tl.sum((qw & 0xF).to(tl.float32) * x_col, axis=0)
        acc1 += tl.sum(((qw >> 4) & 0xF).to(tl.float32) * x_col, axis=0)
        acc2 += tl.sum(((qw >> 8) & 0xF).to(tl.float32) * x_col, axis=0)
        acc3 += tl.sum(((qw >> 12) & 0xF).to(tl.float32) * x_col, axis=0)
        acc4 += tl.sum(((qw >> 16) & 0xF).to(tl.float32) * x_col, axis=0)
        acc5 += tl.sum(((qw >> 20) & 0xF).to(tl.float32) * x_col, axis=0)
        acc6 += tl.sum(((qw >> 24) & 0xF).to(tl.float32) * x_col, axis=0)
        acc7 += tl.sum((qw >> 28).to(tl.float32) * x_col, axis=0)

    zp_bias = 8.0 * sum_x
    p_base = Partial_ptr + pid_k * stride_pk + pid_m * stride_pm + np_offs * 8
    tl.store(p_base + 0, acc0 - zp_bias, mask=np_mask)
    tl.store(p_base + 1, acc1 - zp_bias, mask=np_mask)
    tl.store(p_base + 2, acc2 - zp_bias, mask=np_mask)
    tl.store(p_base + 3, acc3 - zp_bias, mask=np_mask)
    tl.store(p_base + 4, acc4 - zp_bias, mask=np_mask)
    tl.store(p_base + 5, acc5 - zp_bias, mask=np_mask)
    tl.store(p_base + 6, acc6 - zp_bias, mask=np_mask)
    tl.store(p_base + 7, acc7 - zp_bias, mask=np_mask)


@triton.jit
def _w4a16_reduce_kernel(
    Partial_ptr,
    Scales_ptr,
    Out_ptr,
    N,
    stride_pk,
    stride_pm,
    stride_om,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_offs < N

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    base = Partial_ptr + pid_m * stride_pm + n_offs
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(base + sk * stride_pk, mask=mask, other=0.0)

    scales = tl.load(Scales_ptr + n_offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out_ptr + pid_m * stride_om + n_offs, (acc * scales).to(Out_ptr.dtype.element_ty), mask=mask)


def w4a16(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    if not qweight.is_contiguous():
        qweight = qweight.contiguous()
    if not scales.is_contiguous():
        scales = scales.contiguous()
    M, K = x.shape
    N_packed = qweight.shape[1]
    N = N_packed * 8

    split_k = 16 if M <= 2 else (8 if M <= 8 else 4)
    partial = torch.empty((split_k, M, N), device=x.device, dtype=torch.float32)
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)

    _w4a16_splitk_kernel[lambda meta: (triton.cdiv(N_packed, meta["BLOCK_NP"]), split_k, M)](
        x, qweight, partial, M, K, N_packed, N,
        x.stride(0), qweight.stride(0), partial.stride(0), partial.stride(1),
        SPLIT_K=split_k,
    )
    # BLOCK_N=64 -> 64 blocks on N=4096, keeping all 40 T4 SMs active during reduction.
    _w4a16_reduce_kernel[(triton.cdiv(N, 64), M)](
        partial, scales, out, N,
        partial.stride(0), partial.stride(1), out.stride(0),
        SPLIT_K=split_k, BLOCK_N=64, num_warps=2,
    )
    return out
