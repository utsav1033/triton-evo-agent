"""Silicon-aware vectorized Triton SwiGLU kernel (fp32 accumulation, 128-bit coalesced loads)."""

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=1),
    ],
    key=["n_elements"],
)
@triton.jit
def _swiglu_kernel(
    Gate_ptr,
    Up_ptr,
    Out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    g = tl.load(Gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    u = tl.load(Up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    out = (g * tl.sigmoid(g)) * u
    tl.store(Out_ptr + offs, out.to(Out_ptr.dtype.element_ty), mask=mask)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    assert gate.shape == up.shape
    g_c = gate.contiguous()
    u_c = up.contiguous()
    out = torch.empty_like(g_c)
    n_elements = g_c.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _swiglu_kernel[grid](g_c, u_c, out, n_elements)
    return out
