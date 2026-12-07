"""Gen 3 JAX Pallas (Mosaic TPU) kernels: contiguous full-width HBM DMA bursts + epilogue-hoisted W4A16."""

from functools import partial
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


def _pad_to(x: jax.Array, mult_m: int, mult_n: int) -> tuple[jax.Array, int, int]:
    m, n = x.shape
    pm = (mult_m - (m % mult_m)) % mult_m
    pn = (mult_n - (n % mult_n)) % mult_n
    if pm or pn:
        x = jnp.pad(x, ((0, pm), (0, pn)))
    return x, m, n


# --- 1. RMSNorm (bf16 I/O, fp32 accum, 512 KB contiguous tiles, 16-step DMA pipeline) ---

def ref_rmsnorm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms * weight.astype(jnp.float32)).astype(x.dtype)


def bytes_rmsnorm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> int:
    return (2 * x.size * x.dtype.itemsize) + (weight.size * weight.dtype.itemsize)


@partial(jax.jit, static_argnames=("eps",))
def pallas_rmsnorm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    orig_m, orig_n = x.shape
    bm = 64 if orig_m >= 64 else 8
    x_pad, _, _ = _pad_to(x, bm, 128)
    m_pad, n_pad = x_pad.shape
    pn = n_pad - orig_n
    w_pad = jnp.pad(weight, (0, pn)) if pn else weight
    w_2d = w_pad[None, :]  # (1, n_pad) — zero copy, matches overall array dim 0

    def _kernel(x_ref, w_ref, o_ref):
        xf = x_ref[...].astype(jnp.float32)
        wf = w_ref[...].astype(jnp.float32)
        var = jnp.sum(xf * xf, axis=-1, keepdims=True) * (1.0 / float(orig_n))
        o_ref[...] = (xf * lax.rsqrt(var + eps) * wf).astype(x_ref.dtype)

    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m_pad, n_pad), x.dtype),
        grid=(m_pad // bm,),
        in_specs=[
            pl.BlockSpec(block_shape=(bm, n_pad), index_map=lambda i: (i, 0)),
            pl.BlockSpec(block_shape=(1, n_pad), index_map=lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec(block_shape=(bm, n_pad), index_map=lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(x_pad, w_2d)
    return out[:orig_m, :orig_n]


# --- 2. SwiGLU (bf16 I/O, fp32 compute, 100% contiguous full-row HBM DMA bursts) ---

def ref_swiglu(gate: jax.Array, up: jax.Array) -> jax.Array:
    g = gate.astype(jnp.float32)
    u = up.astype(jnp.float32)
    return (g * jax.nn.sigmoid(g) * u).astype(gate.dtype)


def bytes_swiglu(gate: jax.Array, up: jax.Array) -> int:
    return 3 * gate.size * gate.dtype.itemsize


@jax.jit
def pallas_swiglu(gate: jax.Array, up: jax.Array) -> jax.Array:
    orig_m, orig_n = gate.shape
    bm = 16 if orig_m >= 64 else 8
    n_align = 128 if orig_n <= 16384 else 2048
    g_pad, _, _ = _pad_to(gate, bm, n_align)
    u_pad, _, _ = _pad_to(up, bm, n_align)
    m_pad, n_pad = g_pad.shape
    # Keep full row contiguous when N <= 16384 to eliminate strided 2D HBM DMAs.
    bn = n_pad if orig_n <= 16384 else 2048

    def _kernel(g_ref, u_ref, o_ref):
        g = g_ref[...].astype(jnp.float32)
        u = u_ref[...].astype(jnp.float32)
        o_ref[...] = (g * jax.nn.sigmoid(g) * u).astype(g_ref.dtype)

    spec = pl.BlockSpec(block_shape=(bm, bn), index_map=lambda i, j: (i, j))
    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m_pad, n_pad), gate.dtype),
        grid=(m_pad // bm, n_pad // bn),
        in_specs=[spec, spec],
        out_specs=spec,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
    )(g_pad, u_pad)
    return out[:orig_m, :orig_n]


# --- 3. W4A16 GEMV (100% contiguous 512 KB HBM bursts + epilogue-hoisted -8.0 zero-point) ---

def ref_w4a16(x: jax.Array, qweight: jax.Array, scales: jax.Array) -> jax.Array:
    k, n_packed = qweight.shape
    shifts = jnp.arange(0, 32, 4, dtype=jnp.uint32)
    unpacked = ((qweight[:, :, None] >> shifts[None, None, :]) & jnp.uint32(0xF)).reshape(k, n_packed * 8)
    w = (unpacked.astype(jnp.float32) - 8.0) * scales.astype(jnp.float32)
    return lax.dot(x.astype(jnp.float32), w, preferred_element_type=jnp.float32).astype(x.dtype)


def bytes_w4a16(x: jax.Array, qweight: jax.Array, scales: jax.Array) -> int:
    m = x.shape[0]
    n = qweight.shape[1] * 8
    return (
        x.size * x.dtype.itemsize
        + qweight.size * qweight.dtype.itemsize
        + scales.size * scales.dtype.itemsize
        + m * n * x.dtype.itemsize
    )


@jax.jit
def pallas_w4a16(x: jax.Array, qweight: jax.Array, scales: jax.Array) -> jax.Array:
    orig_m, orig_k = x.shape
    orig_np = qweight.shape[1]
    orig_n = orig_np * 8

    bm = 8 if orig_m <= 8 else 16
    bk = 256
    # Full minor-dim tile (<= 512) makes every (256, 512) uint32 DMA burst 100% contiguous in HBM.
    np_aligned = ((orig_np + 127) // 128) * 128
    bnp = np_aligned if np_aligned <= 512 else 512

    x_pad, _, _ = _pad_to(x, bm, bk)
    qw_pad, _, _ = _pad_to(qweight, bk, bnp)
    m_pad, k_pad = x_pad.shape
    _, np_pad = qw_pad.shape

    def _kernel(x_ref, qw_ref, o_ref):
        @pl.when(pl.program_id(2) == 0)
        def _init():
            o_ref[...] = jnp.zeros(o_ref.shape, dtype=jnp.float32)

        x_tile = x_ref[...]  # (bm, bk) bfloat16
        qw = qw_ref[...]     # (bk, bnp) uint32 (512 KB zero-stride HBM DMA burst @ 256x512)
        for j in range(8):
            u4 = (qw >> jnp.uint32(4 * j)) & jnp.uint32(0xF)
            w_j = u4.astype(jnp.float32).astype(jnp.bfloat16)
            o_ref[j, :, :] = o_ref[j, :, :] + lax.dot(
                x_tile, w_j, preferred_element_type=jnp.float32
            )

    out_raw = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((8, m_pad, np_pad), jnp.float32),
        grid=(m_pad // bm, np_pad // bnp, k_pad // bk),
        in_specs=[
            pl.BlockSpec(block_shape=(bm, bk), index_map=lambda m_i, n_i, k_i: (m_i, k_i)),
            pl.BlockSpec(block_shape=(bk, bnp), index_map=lambda m_i, n_i, k_i: (k_i, n_i)),
        ],
        out_specs=pl.BlockSpec(block_shape=(8, bm, bnp), index_map=lambda m_i, n_i, k_i: (0, m_i, n_i)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
    )(x_pad, qw_pad)

    out = jnp.transpose(out_raw, (1, 2, 0)).reshape(m_pad, np_pad * 8)[:orig_m, :orig_n]
    # Exact algebraic zero-point subtraction once in epilogue: sum(x*(u-8)) = sum(x*u) - 8*sum(x).
    zp_total = 8.0 * jnp.sum(x.astype(jnp.float32), axis=1, keepdims=True)
    return ((out - zp_total) * scales.astype(jnp.float32)).astype(x.dtype)
