"""Gen 3 Raw CUDA C++ + inline PTX: 100%-occupancy dim3(32,8), lop3.b32 + HFMA2 SIMD, cached workspace."""

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ half2 unpack_h2(uint32_t q_shifted, half2 zp) {
    uint32_t bits;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
        : "=r"(bits)
        : "r"(q_shifted), "r"(0x000F000Fu), "r"(0x64006400u));
    return __hsub2(*reinterpret_cast<const half2*>(&bits), zp);
}

// 32 threads along N_packed = 128B exact cache line; 8 warps along K = 100% Turing occupancy.
__global__ void __launch_bounds__(256, 4) w4a16_splitk_hfma2_kernel(
    const half* __restrict__ X,
    const int32_t* __restrict__ QW,
    float* __restrict__ Partial,
    int M,
    int K,
    int N_packed,
    int N,
    int split_k
) {
    const int tx = threadIdx.x;  // 0..31 (full warp = 128B coalesced load)
    const int ty = threadIdx.y;  // 0..7  (8 warps split K)
    const int np = blockIdx.x * 32 + tx;
    const int pid_k = blockIdx.y;
    const int m = blockIdx.z;

    const int k_per = (K + split_k - 1) / split_k;
    const int k_start = pid_k * k_per;
    const int k_end = min(k_start + k_per, K);

    const uint32_t kZpBits = 0x64086408u;  // half2(1032.0, 1032.0)
    const half2 zp = *reinterpret_cast<const half2*>(&kZpBits);
    const uint32_t kZeroBits = 0x00000000u;
    const half2 zero2 = *reinterpret_cast<const half2*>(&kZeroBits);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    const half* x_row = X + m * K;
    if (np < N_packed) {
        int k = k_start + ty;
        // Process 8 K-steps per chunk in native FP16x2 (HFMA2 = 2x Turing throughput), then flush to FP32.
        for (; k + 56 < k_end; k += 64) {
            half2 h04 = zero2, h15 = zero2, h26 = zero2, h37 = zero2;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int ku = k + u * 8;
                half xh = __ldg(x_row + ku);
                half2 xv2 = __halves2half2(xh, xh);
                uint32_t q = static_cast<uint32_t>(__ldg(QW + ku * N_packed + np));

                h04 = __hfma2(unpack_h2(q, zp), xv2, h04);
                h15 = __hfma2(unpack_h2(q >> 4, zp), xv2, h15);
                h26 = __hfma2(unpack_h2(q >> 8, zp), xv2, h26);
                h37 = __hfma2(unpack_h2(q >> 12, zp), xv2, h37);
            }
            float2 f04 = __half22float2(h04); acc0 += f04.x; acc4 += f04.y;
            float2 f15 = __half22float2(h15); acc1 += f15.x; acc5 += f15.y;
            float2 f26 = __half22float2(h26); acc2 += f26.x; acc6 += f26.y;
            float2 f37 = __half22float2(h37); acc3 += f37.x; acc7 += f37.y;
        }
        if (k < k_end) {
            half2 h04 = zero2, h15 = zero2, h26 = zero2, h37 = zero2;
            for (; k < k_end; k += 8) {
                half xh = __ldg(x_row + k);
                half2 xv2 = __halves2half2(xh, xh);
                uint32_t q = static_cast<uint32_t>(__ldg(QW + k * N_packed + np));

                h04 = __hfma2(unpack_h2(q, zp), xv2, h04);
                h15 = __hfma2(unpack_h2(q >> 4, zp), xv2, h15);
                h26 = __hfma2(unpack_h2(q >> 8, zp), xv2, h26);
                h37 = __hfma2(unpack_h2(q >> 12, zp), xv2, h37);
            }
            float2 f04 = __half22float2(h04); acc0 += f04.x; acc4 += f04.y;
            float2 f15 = __half22float2(h15); acc1 += f15.x; acc5 += f15.y;
            float2 f26 = __half22float2(h26); acc2 += f26.x; acc6 += f26.y;
            float2 f37 = __half22float2(h37); acc3 += f37.x; acc7 += f37.y;
        }
    }

    // Bank-conflict-free 8 KB shared-memory reduction across 8 warps.
    __shared__ float smem[8][8][32];
    smem[ty][0][tx] = acc0;
    smem[ty][1][tx] = acc1;
    smem[ty][2][tx] = acc2;
    smem[ty][3][tx] = acc3;
    smem[ty][4][tx] = acc4;
    smem[ty][5][tx] = acc5;
    smem[ty][6][tx] = acc6;
    smem[ty][7][tx] = acc7;
    __syncthreads();

    // All 256 threads write 256 contiguous floats (100% coalesced).
    const int tid = ty * 32 + tx;
    const int col = blockIdx.x * 256 + tid;
    if (col < N) {
        const int t = tid >> 3;
        const int j = tid & 7;
        float s = smem[0][j][t] + smem[1][j][t] + smem[2][j][t] + smem[3][j][t]
                + smem[4][j][t] + smem[5][j][t] + smem[6][j][t] + smem[7][j][t];
        Partial[(pid_k * M + m) * N + col] = s;
    }
}

__global__ void w4a16_reduce_kernel(
    const float* __restrict__ Partial,
    const half* __restrict__ Scales,
    half* __restrict__ Out,
    int M,
    int N,
    int split_k
) {
    const int col = blockIdx.x * 128 + threadIdx.x;
    const int m = blockIdx.y;
    if (col >= N) return;

    float total = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        total += Partial[(sk * M + m) * N + col];
    }
    Out[m * N + col] = __float2half(total * __half2float(__ldg(Scales + col)));
}

static torch::Tensor g_partial;

torch::Tensor w4a16_cuda_forward(torch::Tensor x, torch::Tensor qweight, torch::Tensor scales) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda(), "All tensors must be CUDA");
    auto x_c = x.is_contiguous() ? x : x.contiguous();
    auto qw_c = qweight.is_contiguous() ? qweight : qweight.contiguous();
    auto s_c = scales.is_contiguous() ? scales : scales.contiguous();

    const int M = x_c.size(0);
    const int K = x_c.size(1);
    const int N_packed = qw_c.size(1);
    const int N = N_packed * 8;

    // 16 N-blocks x 10 Split-K = 160 blocks (4.0 exact waves @ 100% occupancy on T4's 40 SMs).
    const int split_k = (M <= 2) ? 10 : ((M <= 8) ? 4 : 2);
    const int64_t need = static_cast<int64_t>(split_k) * M * N;
    if (!g_partial.defined() || g_partial.device() != x_c.device() || g_partial.numel() < need) {
        g_partial = torch::empty({need}, x_c.options().dtype(torch::kFloat32));
    }

    auto out = torch::empty({M, N}, x_c.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    dim3 block(32, 8);
    dim3 grid((N_packed + 31) / 32, split_k, M);
    w4a16_splitk_hfma2_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const half*>(x_c.data_ptr<at::Half>()),
        qw_c.data_ptr<int32_t>(),
        g_partial.data_ptr<float>(),
        M, K, N_packed, N, split_k
    );

    dim3 rgrid((N + 127) / 128, M);
    w4a16_reduce_kernel<<<rgrid, 128, 0, stream>>>(
        g_partial.data_ptr<float>(),
        reinterpret_cast<const half*>(s_c.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        M, N, split_k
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
            name="w4a16_ptx_v3_ext",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["w4a16_cuda_forward"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _MOD


def w4a16(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return _get_mod().w4a16_cuda_forward(x, qweight, scales)
