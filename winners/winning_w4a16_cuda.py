"""Raw CUDA C++ + inline PTX (lop3.b32 Marlin fast-unpack) single-launch W4A16 GEMV kernel."""

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ float2 unpack_two_u4(uint32_t q_shifted, half2 zp) {
    uint32_t bits;
    // lop3.b32 (0xEA = (A & B) | C): packs 2x 4-bit nibbles into IEEE-754 fp16 (1024 + u).
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
        : "=r"(bits)
        : "r"(q_shifted), "r"(0x000F000Fu), "r"(0x64006400u));
    half2 h = __hsub2(*reinterpret_cast<const half2*>(&bits), zp);
    return __half22float2(h);
}

__global__ void w4a16_gemv_ptx_kernel(
    const half* __restrict__ X,
    const int32_t* __restrict__ QW,
    const half* __restrict__ Scales,
    half* __restrict__ Out,
    int K,
    int N_packed,
    int N
) {
    const int tx = threadIdx.x;  // 0..7  (8 packed int32 = 32B exact memory sector)
    const int ty = threadIdx.y;  // 0..31 (32 threads split K in parallel)
    const int np = blockIdx.x * 8 + tx;
    const int m = blockIdx.y;

    const uint32_t kZpBits = 0x64086408u;  // half2(1032.0, 1032.0) = 1024 + 8
    const half2 zp = *reinterpret_cast<const half2*>(&kZpBits);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    const half* x_row = X + m * K;
    if (np < N_packed) {
        int k = ty;
        // 4x unrolled K-loop for high memory-level parallelism on GDDR6/HBM.
        for (; k + 96 < K; k += 128) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int ku = k + u * 32;
                float xv = __half2float(__ldg(x_row + ku));
                uint32_t q = static_cast<uint32_t>(__ldg(QW + ku * N_packed + np));

                float2 w04 = unpack_two_u4(q, zp);
                float2 w15 = unpack_two_u4(q >> 4, zp);
                float2 w26 = unpack_two_u4(q >> 8, zp);
                float2 w37 = unpack_two_u4(q >> 12, zp);

                acc0 = fmaf(w04.x, xv, acc0);
                acc4 = fmaf(w04.y, xv, acc4);
                acc1 = fmaf(w15.x, xv, acc1);
                acc5 = fmaf(w15.y, xv, acc5);
                acc2 = fmaf(w26.x, xv, acc2);
                acc6 = fmaf(w26.y, xv, acc6);
                acc3 = fmaf(w37.x, xv, acc3);
                acc7 = fmaf(w37.y, xv, acc7);
            }
        }
        for (; k < K; k += 32) {
            float xv = __half2float(__ldg(x_row + k));
            uint32_t q = static_cast<uint32_t>(__ldg(QW + k * N_packed + np));

            float2 w04 = unpack_two_u4(q, zp);
            float2 w15 = unpack_two_u4(q >> 4, zp);
            float2 w26 = unpack_two_u4(q >> 8, zp);
            float2 w37 = unpack_two_u4(q >> 12, zp);

            acc0 = fmaf(w04.x, xv, acc0);
            acc4 = fmaf(w04.y, xv, acc4);
            acc1 = fmaf(w15.x, xv, acc1);
            acc5 = fmaf(w15.y, xv, acc5);
            acc2 = fmaf(w26.x, xv, acc2);
            acc6 = fmaf(w26.y, xv, acc6);
            acc3 = fmaf(w37.x, xv, acc3);
            acc7 = fmaf(w37.y, xv, acc7);
        }
    }

    // Intra-warp reduction across 4 ty rows (same tx) using warp shuffles (zero smem).
    #pragma unroll
    for (int offset = 16; offset >= 8; offset >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, offset);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, offset);
        acc2 += __shfl_down_sync(0xffffffffu, acc2, offset);
        acc3 += __shfl_down_sync(0xffffffffu, acc3, offset);
        acc4 += __shfl_down_sync(0xffffffffu, acc4, offset);
        acc5 += __shfl_down_sync(0xffffffffu, acc5, offset);
        acc6 += __shfl_down_sync(0xffffffffu, acc6, offset);
        acc7 += __shfl_down_sync(0xffffffffu, acc7, offset);
    }

    // Inter-warp deterministic reduction across 8 warps via bank-conflict-free 2 KB smem.
    __shared__ float smem[8][8][9];
    const int warp_id = ty >> 2;
    const int sub_y = ty & 3;
    if (sub_y == 0) {
        smem[warp_id][tx][0] = acc0;
        smem[warp_id][tx][1] = acc1;
        smem[warp_id][tx][2] = acc2;
        smem[warp_id][tx][3] = acc3;
        smem[warp_id][tx][4] = acc4;
        smem[warp_id][tx][5] = acc5;
        smem[warp_id][tx][6] = acc6;
        smem[warp_id][tx][7] = acc7;
    }
    __syncthreads();

    if (ty < 8 && np < N_packed) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += smem[w][tx][ty];
        }
        const int col = np * 8 + ty;
        Out[m * N + col] = __float2half(total * __half2float(__ldg(Scales + col)));
    }
}

torch::Tensor w4a16_cuda_forward(torch::Tensor x, torch::Tensor qweight, torch::Tensor scales) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda(), "All tensors must be CUDA");
    auto x_c = x.contiguous();
    auto qw_c = qweight.contiguous();
    auto s_c = scales.contiguous();

    const int M = x_c.size(0);
    const int K = x_c.size(1);
    const int N_packed = qw_c.size(1);
    const int N = N_packed * 8;

    auto out = torch::empty({M, N}, x_c.options());
    dim3 block(8, 32);
    dim3 grid((N_packed + 7) / 8, M);

    w4a16_gemv_ptx_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x_c.data_ptr<at::Half>()),
        qw_c.data_ptr<int32_t>(),
        reinterpret_cast<const half*>(s_c.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        K, N_packed, N
    );
    return out;
}
"""

CPP_SRC = "torch::Tensor w4a16_cuda_forward(torch::Tensor x, torch::Tensor qweight, torch::Tensor scales);"

_MOD = None


def _get_mod():
    global _MOD
    if _MOD is None:
        _MOD = load_inline(
            name="w4a16_ptx_ext",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["w4a16_cuda_forward"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _MOD


def w4a16(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return _get_mod().w4a16_cuda_forward(x, qweight, scales)
