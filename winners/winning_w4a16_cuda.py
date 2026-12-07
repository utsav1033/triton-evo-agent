"""Gen 2 Raw CUDA C++ + inline PTX: 128-bit uint4 LDG.E.128 + lop3.b32 Marlin unpack + Split-K."""

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ float2 unpack_two_u4(uint32_t q_shifted, half2 zp) {
    uint32_t bits;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
        : "=r"(bits)
        : "r"(q_shifted), "r"(0x000F000Fu), "r"(0x64006400u));
    half2 h = __hsub2(*reinterpret_cast<const half2*>(&bits), zp);
    return __half22float2(h);
}

__device__ __forceinline__ void mac8(uint32_t q, float xv, half2 zp, float* a) {
    float2 w04 = unpack_two_u4(q, zp);
    float2 w15 = unpack_two_u4(q >> 4, zp);
    float2 w26 = unpack_two_u4(q >> 8, zp);
    float2 w37 = unpack_two_u4(q >> 12, zp);
    a[0] = fmaf(w04.x, xv, a[0]);
    a[4] = fmaf(w04.y, xv, a[4]);
    a[1] = fmaf(w15.x, xv, a[1]);
    a[5] = fmaf(w15.y, xv, a[5]);
    a[2] = fmaf(w26.x, xv, a[2]);
    a[6] = fmaf(w26.y, xv, a[6]);
    a[3] = fmaf(w37.x, xv, a[3]);
    a[7] = fmaf(w37.y, xv, a[7]);
}

// Fast path: 128-bit uint4 loads (8 threads x 16B = 128B full cache line), 32x x-reuse, exact SM waves.
__global__ void w4a16_splitk_uint4_kernel(
    const half* __restrict__ X,
    const uint4* __restrict__ QW4,
    float* __restrict__ Partial,
    int M,
    int K,
    int N_vec4,
    int N,
    int split_k
) {
    const int tx = threadIdx.x;  // 0..7  (8 x uint4 = 128B full cache line = 256 outputs/block)
    const int ty = threadIdx.y;  // 0..15 (16 threads split K slice)
    const int np4 = blockIdx.x * 8 + tx;
    const int pid_k = blockIdx.y;
    const int m = blockIdx.z;

    const int k_per = (K + split_k - 1) / split_k;
    const int k_start = pid_k * k_per;
    const int k_end = min(k_start + k_per, K);

    const uint32_t kZpBits = 0x64086408u;
    const half2 zp = *reinterpret_cast<const half2*>(&kZpBits);

    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    const half* x_row = X + m * K;
    if (np4 < N_vec4) {
        #pragma unroll 4
        for (int k = k_start + ty; k < k_end; k += 16) {
            float xv = __half2float(__ldg(x_row + k));
            uint4 v = __ldg(QW4 + k * N_vec4 + np4);
            mac8(v.x, xv, zp, &acc[0]);
            mac8(v.y, xv, zp, &acc[8]);
            mac8(v.z, xv, zp, &acc[16]);
            mac8(v.w, xv, zp, &acc[24]);
        }
    }

    // Intra-warp reduction across 4 ty rows (same tx).
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc[i] += __shfl_down_sync(0xffffffffu, acc[i], 16);
        acc[i] += __shfl_down_sync(0xffffffffu, acc[i], 8);
    }

    // 4 warps write to bank-conflict-free 4.2 KB shared memory.
    __shared__ float smem[4][8][33];
    const int warp_id = ty >> 2;
    const int sub_y = ty & 3;
    if (sub_y == 0) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) smem[warp_id][tx][i] = acc[i];
    }
    __syncthreads();

    // Coalesced reduction & write of 256 contiguous floats by 128 threads.
    const int tid = ty * 8 + tx;
    float* p_out = Partial + (pid_k * M + m) * N + blockIdx.x * 256;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int c = tid + pass * 128;
        const int col = blockIdx.x * 256 + c;
        if (col < N) {
            const int t = c >> 5;
            const int j = c & 31;
            p_out[c] = smem[0][t][j] + smem[1][t][j] + smem[2][t][j] + smem[3][t][j];
        }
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

// Fallback path for non-4-aligned N_packed (e.g., N=1032 -> N_packed=129).
__global__ void w4a16_gemv_scalar_kernel(
    const half* __restrict__ X,
    const int32_t* __restrict__ QW,
    const half* __restrict__ Scales,
    half* __restrict__ Out,
    int K,
    int N_packed,
    int N
) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int np = blockIdx.x * 8 + tx;
    const int m = blockIdx.y;
    const uint32_t kZpBits = 0x64086408u;
    const half2 zp = *reinterpret_cast<const half2*>(&kZpBits);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const half* x_row = X + m * K;
    if (np < N_packed) {
        for (int k = ty; k < K; k += 32) {
            float xv = __half2float(__ldg(x_row + k));
            uint32_t q = static_cast<uint32_t>(__ldg(QW + k * N_packed + np));
            mac8(q, xv, zp, acc);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_down_sync(0xffffffffu, acc[i], 16);
        acc[i] += __shfl_down_sync(0xffffffffu, acc[i], 8);
    }
    __shared__ float smem[8][8][9];
    const int warp_id = ty >> 2;
    if ((ty & 3) == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) smem[warp_id][tx][i] = acc[i];
    }
    __syncthreads();
    if (ty < 8 && np < N_packed) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += smem[w][tx][ty];
        const int col = np * 8 + ty;
        Out[m * N + col] = __float2half(total * __half2float(__ldg(Scales + col)));
    }
}

torch::Tensor w4a16_cuda_forward(torch::Tensor x, torch::Tensor qweight, torch::Tensor scales) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda(), "All tensors must be CUDA");
    auto x_c = x.is_contiguous() ? x : x.contiguous();
    auto qw_c = qweight.is_contiguous() ? qweight : qweight.contiguous();
    auto s_c = scales.is_contiguous() ? scales : scales.contiguous();

    const int M = x_c.size(0);
    const int K = x_c.size(1);
    const int N_packed = qw_c.size(1);
    const int N = N_packed * 8;

    auto out = torch::empty({M, N}, x_c.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    if ((N_packed % 4) == 0) {
        const int N_vec4 = N_packed / 4;
        const int split_k = (M <= 2) ? 10 : ((M <= 8) ? 4 : 2);
        auto partial = torch::empty({split_k, M, N}, x_c.options().dtype(torch::kFloat32));
        dim3 block(8, 16);
        dim3 grid((N_vec4 + 7) / 8, split_k, M);
        w4a16_splitk_uint4_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const half*>(x_c.data_ptr<at::Half>()),
            reinterpret_cast<const uint4*>(qw_c.data_ptr<int32_t>()),
            partial.data_ptr<float>(),
            M, K, N_vec4, N, split_k
        );
        dim3 rgrid((N + 127) / 128, M);
        w4a16_reduce_kernel<<<rgrid, 128, 0, stream>>>(
            partial.data_ptr<float>(),
            reinterpret_cast<const half*>(s_c.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            M, N, split_k
        );
    } else {
        dim3 block(8, 32);
        dim3 grid((N_packed + 7) / 8, M);
        w4a16_gemv_scalar_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const half*>(x_c.data_ptr<at::Half>()),
            qw_c.data_ptr<int32_t>(),
            reinterpret_cast<const half*>(s_c.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            K, N_packed, N
        );
    }
    return out;
}
"""

CPP_SRC = "torch::Tensor w4a16_cuda_forward(torch::Tensor x, torch::Tensor qweight, torch::Tensor scales);"
_MOD = None


def _get_mod():
    global _MOD
    if _MOD is None:
        _MOD = load_inline(
            name="w4a16_ptx_v2_ext",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["w4a16_cuda_forward"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _MOD


def w4a16(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return _get_mod().w4a16_cuda_forward(x, qweight, scales)
