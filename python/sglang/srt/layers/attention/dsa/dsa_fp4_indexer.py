from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple, Type

import torch

from sglang.kernels.ops.attention.dsa.head_gate import indexer_head_gate
from sglang.kernels.ops.attention.dsa.litetopk_prefill import (
    fp4_indexer_topk,
    is_fp4_indexer_supported,
)
from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp4_indexer import (
    FP4_INDEXER_HEAD_DIM,
)
from sglang.kernels.ops.attention.topk_page_table import topk_page_table_transform_
from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import store_fp4_index_k_cache
from sglang.kernels.ops.quantization.fp4_indexer_quant import (
    quantize_fp4_indexer_tensor,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_indexer import (
    Indexer,
    _index_k_dcp,
    _index_k_write_targets,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
        DSAIndexerMetadata,
    )
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class Fp4Indexer(Indexer):
    """DSA indexer scoring E2M1 queries against E2M1 index keys, each 32 values
    sharing a UE8M0 exponent (DeepGEMM fp8_fp4 MQA kernels, SM100).

    The query stays BF16 until a logits call quantizes the rows it scores, so
    no query scale reaches the head gates.
    """

    # 64 bytes of packed E2M1 values and four exponent bytes per token.
    _HEAD_DIM_WITH_SF = 68

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The CuTe DSL paged MQA kernel has no FP4 variant.
        self.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.DEEPGEMM
        # Prefill top-k from the sampled-threshold fp4 indexer
        # (kernels/ops/attention/dsa/litetopk_prefill): 32 or 64 index heads,
        # head_dim=128, a supported top-k, and no forced init / local tokens.
        self.use_prefill_lite_topk = (
            envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK.get()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and is_fp4_indexer_supported()
            and self.n_heads in (32, 64)
            and self.head_dim == FP4_INDEXER_HEAD_DIM
            and self.index_topk in (512, 1024, 2048)
            and self.num_init_tokens == 0
            and self.num_local_tokens == 0
        )

    def _can_use_dsa_indexer_fusion(self, config, is_neox_style: bool) -> bool:
        # The fused Q/K kernels write FP8.
        return False

    def _quantize_query(self, query: torch.Tensor, act_quant):
        return query, None

    def _fused_q_quant(
        self, q: torch.Tensor, weights_raw: torch.Tensor, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Reached from the merged no-RoPE K / head-gate GEMM only, whose gate is BF16.
        return q, indexer_head_gate(weights_raw, self.softmax_scale)
    @torch.compile(dynamic=True)
    def _get_logits_head_gate_fp32(self, x, q_scale):
        weights = self._project_head_gates(x)
        weights = weights * self.n_heads**-0.5
        return weights.unsqueeze(-1).float() * self.softmax_scale

    @torch.compile(dynamic=True)
    def _apply_q_scale_and_softmax_scale(self, weights: torch.Tensor, q_scale):
        return weights.unsqueeze(-1).float() * self.softmax_scale

    def _quantize_fp4(self, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q_fp4, q_sf = quantize_fp4_indexer_tensor(q, rne=True)
        return q_fp4.view(*q.shape[:-1], self.head_dim // 2), q_sf.view(q.shape[:-1])

    def _paged_mqa_logits(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_metadata: torch.Tensor,
        max_len: int,
        clean_logits: bool = False,
    ) -> torch.Tensor:
        from deep_gemm import fp8_fp4_paged_mqa_logits

        return fp8_fp4_paged_mqa_logits(
            self._quantize_fp4(q),
            kv_cache,
            weights,
            context_lens,
            block_table,
            schedule_metadata,
            max_len,
            clean_logits=clean_logits,
        )

    def _mqa_logits(
        self,
        q: torch.Tensor,
        kv: Tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
    ) -> torch.Tensor:
        from deep_gemm import fp8_fp4_mqa_logits

        q_fp4, q_sf = self._quantize_fp4(q)
        q_fp4, weights, num_heads = self._pad_heads_for_deep_gemm(q_fp4, weights)
        if q_fp4.shape[1] > num_heads:
            q_sf = torch.nn.functional.pad(q_sf, (0, q_fp4.shape[1] - num_heads))
        k, k_scale = kv
        return fp8_fp4_mqa_logits(
            (q_fp4, q_sf),
            (k.view(torch.int8), k_scale.view(torch.int32)),
            weights,
            ks,
            ke,
            clean_logits=False,
        )

    def _prefill_lite_topk(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        k_fp8: torch.Tensor,
        k_scale: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
        metadata: DSAIndexerMetadata,
        out: torch.Tensor,
    ) -> None:
        if q_fp8.shape[0] == 0 or k_fp8.shape[0] == 0:
            return
        q_fp4, q_sf = self._quantize_fp4(q_fp8)
        k_fp4 = k_fp8.view(torch.int8).contiguous()
        k_sf = k_scale.view(torch.int32).contiguous()
        # The FP4 TMA scale tensor map requires a multiple of 4 keys.
        # Tail padding sits past every row's ke and is never scored.
        pad = (-k_fp4.shape[0]) % 4
        if pad:
            k_fp4 = torch.nn.functional.pad(k_fp4, (0, 0, 0, pad))
            k_sf = torch.nn.functional.pad(k_sf, (0, pad))
        offsets = metadata.attn_metadata.topk_indices_offset
        fp4_indexer_topk(
            q_fp4,
            q_sf,
            weights.to(torch.bfloat16).contiguous(),
            k_fp4,
            k_sf,
            ks,
            ke,
            self.index_topk,
            out_offsets=None if offsets is None else offsets[: out.shape[0]],
            out=out,
        )
        if metadata.topk_transform_method == TopkTransformMethod.PAGED:
            topk_page_table_transform_(
                out,
                metadata.get_page_table_64(),
                metadata.get_token_to_batch_idx()[: out.shape[0]],
                metadata.attn_metadata.page_size,
            )

    def _write_index_k_cache(
        self,
        forward_batch: ForwardBatch,
        pool: DSATokenToKVPool,
        layer_id: int,
        key: torch.Tensor,
        act_quant,
        out_cache_loc: torch.Tensor,
        *,
        write_buf: Optional[torch.Tensor] = None,
    ) -> None:
        dcp_size, dcp_rank = _index_k_dcp()
        if dcp_size > 1:
            buf = (
                write_buf
                if write_buf is not None
                else pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            )
            store_fp4_index_k_cache(
                key,
                buf,
                out_cache_loc.contiguous(),
                page_size=pool.index_page_size,
                rne=True,
                dcp_size=dcp_size,
                dcp_rank=dcp_rank,
            )
            return
        if write_buf is not None:
            store_fp4_index_k_cache(
                key,
                write_buf,
                out_cache_loc.contiguous(),
                page_size=pool.index_page_size,
                rne=True,
            )
            return
        for buf, loc, rows in _index_k_write_targets(pool, layer_id, out_cache_loc):
            store_fp4_index_k_cache(
                key if rows is None else key.index_select(0, rows),
                buf,
                loc.contiguous(),
                page_size=pool.index_page_size,
                rne=True,
            )


def dsa_indexer_cls() -> Type[Indexer]:
    return Fp4Indexer if get_exec().kernel.enable_fp4_indexer else Indexer
