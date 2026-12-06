"""Gen 3 silicon-aware SwiGLU (multi-element vectorized thread blocks, minimal launch overhead)."""

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=1),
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

    g = tl.load(Gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(Up_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    out = (g * tl.sigmoid(g)) * u
    tl.store(Out_ptr + offs, out.to(Out_ptr.dtype.element_ty), mask=mask)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if not gate.is_contiguous():
        gate = gate.contiguous()
    if not up.is_contiguous():
        up = up.contiguous()
    out = torch.empty_like(gate)
    n_elements = gate.numel()
    _swiglu_kernel[lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)](
        gate, up, out, n_elements
    )
    return out
