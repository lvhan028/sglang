"""Inference-only gated RMSNorm with a context-parallel rank-major output."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["tokens", "rank_rows"])
def _cp_gate_norm(
    X,
    G,
    W,
    Y,
    eps,
    tokens,
    rank_rows,
    stride_g,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    CP: tl.constexpr,
    BT: tl.constexpr,
    EXACT: tl.constexpr,
):
    # Row numbers are (token, head) in sequence order, as produced by KDA.
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    tok, head = row // HEADS, row % HEADS
    col = tl.arange(0, D)
    offset = row[:, None] * D + col[None, :]
    gate_offset = tok[:, None] * stride_g + head[:, None] * D + col[None, :]
    if EXACT:
        x = tl.load(X + offset).to(tl.float32)
        g = tl.load(G + gate_offset).to(tl.float32)
    else:
        x = tl.load(X + offset, mask=tok[:, None] < tokens, other=0).to(tl.float32)
        g = tl.load(G + gate_offset, mask=tok[:, None] < tokens, other=0).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    inv = 1 / tl.sqrt(tl.sum(x * x, axis=1) / D + eps)
    y = x * inv[:, None] * w[None, :] * tl.sigmoid(g)
    # A projection is row-wise. Place output at the final RS input row now.
    dest = (tok % CP * rank_rows + tok // CP) * HEADS + head
    out = Y + dest[:, None] * D + col[None, :]
    if EXACT:
        tl.store(out, y)
    else:
        # Virtual input rows above are zero, including partial final CP groups.
        tl.store(out, y, mask=tok[:, None] < rank_rows * CP)


def cp_gate_norm(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    cp_size: int,
    output_rows: int,
) -> torch.Tensor | None:
    """Return [padded rows, heads*D], or None when the reference path is needed.

    Handles a gate sliced from a wider QKVG tensor. No statistic or intermediate
    tensor is written back. Only regular round-robin CP order is supported.
    """
    if (
        x.ndim not in (3, 4)
        or gate.ndim not in (3, 4)
        or (x.ndim == 4 and x.shape[0] != 1)
        or (gate.ndim == 4 and gate.shape[0] != 1)
        or x.shape[-3:] != gate.shape[-3:]
        or not x.is_cuda
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or gate.dtype != x.dtype
        or gate.device != x.device
        or gate.stride(-1) != 1
        or gate.stride(-2) != x.shape[-1]
        or weight is None
        or not weight.is_contiguous()
        or weight.device != x.device
        or weight.shape != (x.shape[-1],)
        or x.shape[-1] not in (64, 128, 256)
        or cp_size not in (2, 4, 8, 16)
        or output_rows % cp_size
    ):
        return None
    tokens, heads, width = x.shape[-3:]
    if (
        tokens == 0
        or heads == 0
        or output_rows < tokens
        or output_rows * max(heads * width, gate.stride(-3)) >= 2**31
    ):
        return None
    bt, warps = (8, 2) if width == 128 else (32, 4)
    output = x.new_empty((output_rows, heads * width))
    _cp_gate_norm[(triton.cdiv(output_rows * heads, bt),)](
        x,
        gate,
        weight,
        output,
        eps,
        tokens,
        output_rows // cp_size,
        gate.stride(-3),
        heads,
        width,
        cp_size,
        bt,
        tokens == output_rows and tokens * heads % bt == 0,
        num_warps=warps,
    )
    return output
