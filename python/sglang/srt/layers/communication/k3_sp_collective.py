"""K3 SP-MoE MNNVL reduce-scatter/all-gather dispatch.

The reduce-scatter folds the pending attention residual into its reduction
epilogue.  The matching all-gather reassembles the token shards after MoE.
Both reuse the group's symmetric workspace and fall back as a pair outside
the checked-in GB200/GB300 tuning envelope.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.communication import k3_ar_fusion
from sglang.srt.runtime_context import get_exec, get_parallel

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        WorkspaceLease,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

_HIDDEN_SIZE = 7168
_SUPPORTED_WORLD_SIZES = (4, 8, 16)

# Named persistent symmetric buffers, one per NVLS-aliased tensor. Every rank
# must resolve the same (buffer, offset) for these, which a per-forward
# allocation does not give -- see k3_ar_fusion.symm_buffer.
_O_PROJ = "sp_o_proj"  # TP-partial o_proj output, read by the pull RS
_ALL_GATHER = "sp_all_gather"  # full-batch output of the direct AG
_ATTN_RES_AG = "sp_attn_res_ag"  # ... and of its attention-residual fusion


class _State:
    def __init__(
        self,
        group: GroupCoordinator,
        lease: WorkspaceLease,
        *,
        mode: str = "attn_tp",
    ):
        self.group = group
        self.lease = lease
        self.mode = mode

    @property
    def push_slot_bytes(self) -> int:
        return self.lease.request.push_slot_bytes


_STATE: Optional[_State] = None
_INITIALIZED = False
_O_PROJ_RESULT_BUFFERS: dict[int, torch.Tensor] = {}


def _select_group() -> tuple[GroupCoordinator, str]:
    parallel = get_parallel()
    group = parallel.attn_tp_group
    if (
        group.world_size == 1
        and getattr(parallel, "enable_cp_tp_group_sharing", False)
        and getattr(parallel, "attn_cp_group", None) is not None
        and parallel.attn_cp_group.world_size in _SUPPORTED_WORLD_SIZES
    ):
        return parallel.attn_cp_group, "attn_cp"
    return group, "attn_tp"


def _init_state() -> Optional[_State]:
    global _STATE, _INITIALIZED
    if _INITIALIZED:
        return _STATE
    _INITIALIZED = True

    explicit = envs.SGLANG_K3_SP_COLLECTIVE.is_set()
    if explicit and not envs.SGLANG_K3_SP_COLLECTIVE.get():
        return None

    from sglang.srt.distributed.device_communicators.symm_workspace import (
        V2_PUSH_SLOT,
        WorkspaceRequest,
        request_group_workspace,
    )
    from sglang.srt.utils.device import get_device_sm

    a2a = get_exec().moe.moe_a2a_backend
    group, mode = _select_group()
    device_sm = get_device_sm()
    lease = None
    if (
        device_sm in (100, 103)
        and group.world_size in _SUPPORTED_WORLD_SIZES
        and a2a in ("megamoe", "deepep")
    ):
        # pull barriers only; any request gets at least one semaphore per SM
        lease = request_group_workspace(
            group,
            WorkspaceRequest(
                owner="k3_sp_collective", push_slot_bytes=V2_PUSH_SLOT, semaphores=1
            ),
        )
    has_multicast = lease is not None and lease.has_multicast
    if not has_multicast:
        message = (
            "K3 SP collective requires SM100/SM103, TP4/TP8/TP16 (or CP-TP "
            "group sharing over CP4/CP8/CP16), MegaMoE/DeepEP, and a multicast "
            "symmetric workspace; using NCCL "
            "(sm=%s, mode=%s, world_size=%s, a2a=%s, workspace=%s, "
            "has_multicast=%s)."
            % (
                device_sm,
                mode,
                group.world_size,
                a2a,
                lease is not None,
                has_multicast,
            )
        )
        (logger.warning if explicit else logger.info)(message)
        return None

    from sglang.kernels.ops.communication import attn_res_collective, sp_collective

    # Refuse to enable without a checked-in table for this exact device.
    if (
        sp_collective.get_dispatch(
            "reduce_scatter",
            group.world_size,
            _HIDDEN_SIZE,
            1,
            torch.device("cuda"),
        )
        is None
    ):
        (logger.warning if explicit else logger.info)(
            "K3 SP collective has no tuning table for %s; using NCCL.",
            torch.cuda.get_device_name(),
        )
        return None

    sp_collective.register_comm(lease.get_communicator, world_size=lease.world_size)
    if mode == "attn_tp":
        attn_res_collective.register_comm(
            lease.get_communicator, world_size=lease.world_size
        )
    _STATE = _State(group, lease, mode=mode)
    if mode == "attn_cp":
        logger.info(
            "K3 SP collective enabled (CP%d, KDA / shared-expert AG + RS)",
            group.world_size,
        )
    else:
        logger.info(
            "K3 SP collective enabled (TP%d, fused RS residual + AG)",
            group.world_size,
        )
        if envs.SGLANG_K3_SP_ATTN_RES.get():
            logger.info(
                "K3 SP attention-residual carry enabled "
                "(local agg/bank write + normalized AG)"
            )
    _create_sp_symm_buffers(_STATE)
    return _STATE


def _create_sp_symm_buffers(state: _State) -> None:
    # Rendezvous (a collective) runs here on every rank, not on a buffer's first
    # use inside a forward or CUDA graph capture.
    names = [_O_PROJ, _ALL_GATHER]
    if state.mode == "attn_tp" and envs.SGLANG_K3_SP_ATTN_RES.get():
        names.append(_ATTN_RES_AG)
    for name in names:
        _symm_buffer(state, name, 1, _HIDDEN_SIZE, torch.bfloat16)


def enabled() -> bool:
    """Whether K3 SP collective is enabled for attention-TP SP-MoE stages."""
    state = _init_state()
    return state is not None and state.mode == "attn_tp"


def cp_enabled() -> bool:
    """Whether K3 SP collective is enabled for CP-TP shared interleave stages."""
    state = _init_state()
    return state is not None and state.mode == "attn_cp"


def _active_cp_state() -> Optional[_State]:
    """Return initialized CP state without triggering lazy init for non-K3 models."""
    if _STATE is not None and _STATE.mode == "attn_cp":
        return _STATE
    return None


def _fits_symm_buffer(rows: int) -> bool:
    max_rows = k3_ar_fusion._max_buffer_rows()
    return 0 < rows <= max_rows


def _same_group(group: GroupCoordinator, state_group: GroupCoordinator) -> bool:
    if group is state_group:
        return True
    return (
        group.world_size == state_group.world_size
        and list(group.ranks) == list(state_group.ranks)
    )


def _symm_buffer(
    state: _State, name: str, rows: int, width: int, dtype: torch.dtype
) -> torch.Tensor:
    """Named persistent symmetric buffer over the group this module reduces on."""
    return k3_ar_fusion.symm_buffer(
        name, rows, width, dtype, group_name=state.group.cpu_group.group_name
    )


def requires_symmetric_rs(
    num_tokens: int, device: torch.device, element_size: int
) -> bool:
    """Whether standalone or fused RS reads o_proj through its NVLS alias."""
    state = _init_state()
    if state is None or not _fits_symm_buffer(num_tokens):
        return False
    from sglang.kernels.ops.communication import sp_collective

    dispatch = sp_collective.get_dispatch(
        "reduce_scatter",
        state.group.world_size,
        _HIDDEN_SIZE,
        num_tokens,
        device,
        element_size=element_size,
        max_push_size=state.push_slot_bytes,
    )
    if dispatch is not None and dispatch.strategy == "pull":
        return True
    if state.mode != "attn_tp" or not envs.SGLANG_K3_SP_ATTN_RES.get():
        return False
    fusion = sp_collective.get_fusion_dispatch(
        "reduce_scatter_attn_res",
        state.group.world_size,
        _HIDDEN_SIZE,
        num_tokens,
        device,
    )
    return fusion is not None and fusion.strategy == "fused_pull"


def get_o_proj_output_buffer(
    num_tokens: int, dtype: torch.dtype, hidden_size: int = _HIDDEN_SIZE
) -> torch.Tensor:
    """Persistent symmetric storage for a TP-partial o_proj output."""
    state = _init_state()
    assert state is not None, "K3 SP collective is not initialized"
    return _symm_buffer(state, _O_PROJ, num_tokens, hidden_size, dtype)


def register_o_proj_output(result: torch.Tensor, output: torch.Tensor) -> None:
    """Associate a model-visible o_proj result/view with its symmetric backing."""
    if (
        result.ndim != output.ndim
        or result.shape[1:] != output.shape[1:]
        or result.shape[0] > output.shape[0]
        or result.dtype != output.dtype
    ):
        raise RuntimeError(
            "K3 o_proj result does not match its persistent symmetric output"
        )
    _O_PROJ_RESULT_BUFFERS[result.data_ptr()] = output


def _resolve_symmetric_o_proj_input(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Recover the persistent o_proj buffer if a model wrapper rebound its view.

    The second element is 0 when neither is symmetric, and the caller falls back.
    """
    input_mc_ptr = k3_ar_fusion.find_mc_ptr(tensor)
    if input_mc_ptr is not None:
        return tensor, input_mc_ptr
    output = _O_PROJ_RESULT_BUFFERS.get(tensor.data_ptr())
    if output is None:
        return tensor, 0
    return output, k3_ar_fusion.find_mc_ptr(output) or 0


def _eligible(
    state: _State,
    tensor: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> bool:
    if (
        tensor.dtype != torch.bfloat16
        or not tensor.is_contiguous()
        or tensor.ndim != 2
        or tensor.shape[1] != _HIDDEN_SIZE
        or tensor.shape[0] <= 0
        or tensor.shape[0] % state.group.world_size != 0
    ):
        return False
    if residual is not None:
        local_shape = (tensor.shape[0] // state.group.world_size, tensor.shape[1])
        if (
            residual.shape not in (tensor.shape, local_shape)
            or residual.dtype != tensor.dtype
            or not residual.is_contiguous()
        ):
            return False
    # Note(ajit283): Push capacity participates in dispatch selection so an
    # oversized push can advance to a tuned pull/direct configuration.
    return True


def _reduce_scatter_with_state(
    state: _State,
    tensor: torch.Tensor,
    residual: Optional[torch.Tensor],
    *,
    allow_pull: bool = True,
    interleaved: bool = False,
) -> Optional[torch.Tensor]:
    if not _eligible(state, tensor, residual):
        return None
    if interleaved and residual is not None:
        local_shape = (tensor.shape[0] // state.group.world_size, tensor.shape[1])
        if residual.shape != local_shape:
            return None
    from sglang.kernels.ops.communication import sp_collective

    dispatch = sp_collective.get_dispatch(
        "reduce_scatter",
        state.group.world_size,
        tensor.shape[1],
        tensor.shape[0],
        tensor.device,
        element_size=tensor.element_size(),
        max_push_size=state.push_slot_bytes,
    )
    if dispatch is None:
        return None
    output = torch.empty(
        (tensor.shape[0] // state.group.world_size, tensor.shape[1]),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    if dispatch.strategy == "push":
        return sp_collective.reduce_scatter_res(
            state.group.world_size,
            tensor,
            output,
            residual,
            tuning=dispatch.tuning,
            interleaved=interleaved,
        )
    if dispatch.strategy == "pull":
        if not allow_pull or not _fits_symm_buffer(tensor.shape[0]):
            return None
        tensor, input_mc_ptr = _resolve_symmetric_o_proj_input(tensor)
        if input_mc_ptr == 0:
            logger.warning("K3 pull RS input is not symmetric; using NCCL.")
            return None
        return sp_collective.reduce_scatter_pull(
            state.group.world_size,
            tensor,
            output,
            residual,
            input_mc_ptr=input_mc_ptr,
            tuning=dispatch.tuning,
            interleaved=interleaved,
        )
    raise AssertionError(f"unknown K3 reduce-scatter strategy: {dispatch.strategy}")


def reduce_scatter_res(
    tensor: torch.Tensor, residual: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """Return a fused local shard, or None when the NCCL fallback should run."""
    state = _init_state()
    if state is None or state.mode != "attn_tp":
        return None
    return _reduce_scatter_with_state(state, tensor, residual, allow_pull=True)


def can_cp_reduce_scatter(
    num_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int = _HIDDEN_SIZE,
    *,
    allow_pull: bool = True,
) -> bool:
    """Whether K3's initialized CP collective handles a reduce-scatter of this shape."""
    state = _active_cp_state()
    if (
        state is None
        or dtype != torch.bfloat16
        or hidden_size != _HIDDEN_SIZE
        or num_tokens <= 0
        or num_tokens % state.group.world_size != 0
    ):
        return False
    from sglang.kernels.ops.communication import sp_collective

    dispatch = sp_collective.get_dispatch(
        "reduce_scatter",
        state.group.world_size,
        hidden_size,
        num_tokens,
        device,
        element_size=2,
        max_push_size=state.push_slot_bytes,
    )
    if dispatch is None:
        return False
    if dispatch.strategy == "pull":
        return allow_pull and _fits_symm_buffer(num_tokens)
    return dispatch.strategy == "push"


def cp_reduce_scatter(
    tensor: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    *,
    interleaved: bool = False,
) -> Optional[torch.Tensor]:
    """CP-TP interleave reduce-scatter over K3's initialized CP collective."""
    state = _active_cp_state()
    if state is None:
        return None
    return _reduce_scatter_with_state(
        state, tensor, residual, allow_pull=True, interleaved=interleaved
    )


def group_reduce_scatter(
    group: GroupCoordinator,
    tensor: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    *,
    allow_pull: bool = False,
) -> Optional[torch.Tensor]:
    """Reduce-scatter over ``group`` when it matches K3's initialized SP group."""
    if _STATE is None or not _same_group(group, _STATE.group):
        return None
    return _reduce_scatter_with_state(_STATE, tensor, residual, allow_pull=allow_pull)


def reduce_scatter_attn_res(
    tensor: torch.Tensor,
    residual: Optional[torch.Tensor],
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    nvb: int,
    eps: float,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Fused NVLS pull RS + local residual + attention-residual aggregation."""
    state = _init_state()
    if (
        state is None
        or state.mode != "attn_tp"
        or not envs.SGLANG_K3_SP_ATTN_RES.get()
        or not _eligible(state, tensor, residual)
        or not _fits_symm_buffer(tensor.shape[0])
    ):
        return None
    local_tokens = tensor.shape[0] // state.group.world_size
    if (
        bank.shape[0] != local_tokens
        or bank.ndim != 3
        or bank.shape[2] != _HIDDEN_SIZE
        or not bank.is_contiguous()
        or cw.shape != (_HIDDEN_SIZE,)
        or ow.shape != (_HIDDEN_SIZE,)
    ):
        return None
    from sglang.kernels.ops.communication import attn_res_collective, sp_collective

    dispatch = sp_collective.get_fusion_dispatch(
        "reduce_scatter_attn_res",
        state.group.world_size,
        tensor.shape[1],
        tensor.shape[0],
        tensor.device,
    )
    if dispatch is None or dispatch.strategy != "fused_pull":
        return None
    tensor, input_mc_ptr = _resolve_symmetric_o_proj_input(tensor)
    if input_mc_ptr == 0:
        logger.warning("K3 fused pull RS input is not symmetric; using separate path.")
        return None
    normed = torch.empty(
        (local_tokens, tensor.shape[1]), dtype=tensor.dtype, device=tensor.device
    )
    prefix = torch.empty_like(normed)
    attn_res_collective.attn_res_fused_pull_rs(
        state.group.world_size,
        tensor,
        residual,
        bank,
        cw,
        ow,
        normed,
        prefix,
        nvb,
        eps,
        input_mc_ptr=input_mc_ptr,
        max_blocks=dispatch.max_blocks,
    )
    return normed, prefix


def _all_gather_with_state(
    state: _State,
    tensor: torch.Tensor,
    *,
    interleaved: bool = False,
    copy_output: bool = False,
) -> Optional[torch.Tensor]:
    global_tokens = tensor.shape[0] * state.group.world_size
    if (
        tensor.dtype != torch.bfloat16
        or not tensor.is_contiguous()
        or tensor.ndim != 2
        or tensor.shape[1] != _HIDDEN_SIZE
        or tensor.shape[0] <= 0
    ):
        return None
    from sglang.kernels.ops.communication import sp_collective

    dispatch = sp_collective.get_dispatch(
        "all_gather",
        state.group.world_size,
        tensor.shape[1],
        global_tokens,
        tensor.device,
        element_size=tensor.element_size(),
        max_push_size=state.push_slot_bytes,
    )
    if dispatch is None:
        return None
    output_shape = (global_tokens, tensor.shape[1])
    if dispatch.strategy == "push":
        output = torch.empty(output_shape, dtype=tensor.dtype, device=tensor.device)
        return sp_collective.all_gather(
            state.group.world_size,
            tensor,
            output,
            tuning=dispatch.tuning,
            interleaved=interleaved,
        )
    if dispatch.strategy == "direct":
        if not _fits_symm_buffer(global_tokens):
            return None
        output = _symm_buffer(
            state, _ALL_GATHER, global_tokens, tensor.shape[1], tensor.dtype
        )
        gathered = sp_collective.all_gather_direct(
            state.group.world_size,
            tensor,
            output,
            output_mc_ptr=k3_ar_fusion.get_mc_ptr(output),
            tuning=dispatch.tuning,
            interleaved=interleaved,
        )
        return gathered.clone() if copy_output else gathered
    raise AssertionError(f"unknown K3 all-gather strategy: {dispatch.strategy}")


def all_gather(tensor: torch.Tensor) -> Optional[torch.Tensor]:
    """Return the reassembled full batch, or None for the NCCL fallback."""
    state = _init_state()
    if state is None or state.mode != "attn_tp":
        return None
    return _all_gather_with_state(state, tensor)


def cp_all_gather(
    tensor: torch.Tensor,
    *,
    interleaved: bool = False,
    copy_output: bool = False,
) -> Optional[torch.Tensor]:
    """CP-TP interleave all-gather over K3's initialized CP collective.

    Pass ``copy_output=True`` when the caller keeps multiple gathered tensors
    alive simultaneously (e.g. DFlash aux hidden states), so the direct
    multicast path does not alias its persistent symmetric output buffer.
    Packed multi-layer tensors whose width is a multiple of ``_HIDDEN_SIZE``
    (e.g. 5-layer DFlash aux hidden states) are gathered slice-by-slice into a
    fresh output buffer so they stay on NVLS instead of falling back to NCCL.
    """
    state = _active_cp_state()
    if state is None:
        return None
    if (
        tensor.ndim == 2
        and tensor.shape[1] > _HIDDEN_SIZE
        and tensor.shape[1] % _HIDDEN_SIZE == 0
    ):
        num_slices = tensor.shape[1] // _HIDDEN_SIZE
        first = _all_gather_with_state(
            state,
            tensor[:, :_HIDDEN_SIZE].contiguous(),
            interleaved=interleaved,
            copy_output=False,
        )
        if first is None:
            return None
        out = tensor.new_empty((first.shape[0], tensor.shape[1]))
        out[:, :_HIDDEN_SIZE].copy_(first)
        for i in range(1, num_slices):
            start = i * _HIDDEN_SIZE
            end = start + _HIDDEN_SIZE
            gathered = _all_gather_with_state(
                state,
                tensor[:, start:end].contiguous(),
                interleaved=interleaved,
                copy_output=False,
            )
            if gathered is None:
                return None
            out[:, start:end].copy_(gathered)
        return out
    return _all_gather_with_state(
        state, tensor, interleaved=interleaved, copy_output=copy_output
    )


def group_all_gather(
    group: GroupCoordinator, tensor: torch.Tensor
) -> Optional[torch.Tensor]:
    """All-gather over ``group`` when it matches K3's initialized SP group."""
    if _STATE is None or not _same_group(group, _STATE.group):
        return None
    return _all_gather_with_state(_STATE, tensor)


def attn_res_all_gather(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    write_prefix: bool = False,
) -> Optional[torch.Tensor]:
    """Fused local attention-residual aggregation + direct multicast AG."""
    state = _init_state()
    if (
        state is None
        or state.mode != "attn_tp"
        or not envs.SGLANG_K3_SP_ATTN_RES.get()
        or prefix.dtype != torch.bfloat16
        or not prefix.is_contiguous()
        or prefix.ndim != 2
        or prefix.shape[1] != _HIDDEN_SIZE
        or prefix.shape[0] <= 0
        or bank.ndim != 3
        or bank.shape[0] != prefix.shape[0]
        or bank.shape[2] != _HIDDEN_SIZE
        or not bank.is_contiguous()
        or cw.shape != (_HIDDEN_SIZE,)
        or ow.shape != (_HIDDEN_SIZE,)
    ):
        return None
    from sglang.kernels.ops.communication import attn_res_collective, sp_collective

    global_tokens = prefix.shape[0] * state.group.world_size
    if not _fits_symm_buffer(global_tokens):
        return None
    dispatch = sp_collective.get_fusion_dispatch(
        "attn_res_all_gather",
        state.group.world_size,
        prefix.shape[1],
        global_tokens,
        prefix.device,
    )
    if dispatch is None or dispatch.strategy != "fused_direct":
        return None
    output = _symm_buffer(
        state, _ATTN_RES_AG, global_tokens, prefix.shape[1], prefix.dtype
    )
    attn_res_collective.attn_res_fused_direct_ag(
        state.group.world_size,
        prefix,
        bank,
        cw,
        ow,
        output,
        nvb,
        eps,
        output_mc_ptr=k3_ar_fusion.get_mc_ptr(output),
        max_blocks=dispatch.max_blocks,
        write_prefix=write_prefix,
    )
    return output
