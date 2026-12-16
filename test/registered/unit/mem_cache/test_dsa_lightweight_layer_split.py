"""CPU byte-exact unit tests for lightweight DSA cache layer split.

Covers:
1. Active-page subset gather->broadcast->scatter for latent KV (cold 0-byte
   skip, warm partial-page prefix prefetch + local write merge, shared prefix
   deduplication, cross-batch invalidation, and full-buffer fallback) and
   FP8 / FP4 Index-K caches.
2. HybridLinearKVPool wrapping LayerSplitDSATokenToKVPool (ownership delegation,
   global layer ID alignment, no-broadcast get_v_head_dim, and indexer sizing).
3. Mooncake PD transfer from Kimi-K3.1 CP-TP group-sharing prefill topologies
   (P5: PP1xTP8xPCP8, P4: PP2xTP4xPCP4, P3: PP4xTP2xPCP2) to TP8xDCP8 decode
   using real ctypes.memmove transfers verified byte-for-byte.
"""

from __future__ import annotations

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager, PrefillServerInfo
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.layers.cp.utils import get_layer_owner, get_layer_shard_range
from sglang.srt.mem_cache.dsa_cache_layer_split import (
    LayerSplitDSATokenToKVPool,
    layer_split_active_pages_scope,
)
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_PAGE_SIZE = 64
_KV_LORA_RANK = 512
_QK_ROPE_DIM = 64
_KV_DIM = _KV_LORA_RANK + _QK_ROPE_DIM
_INDEX_HEAD_DIM = 128
_ROOM = 42


def _make_fake_extend_batch(
    req_pool_indices: list[int],
    seq_lens: list[int],
    prefix_lens: list[int],
):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: True, is_idle=lambda: False),
        req_pool_indices=torch.tensor(req_pool_indices, dtype=torch.int32),
        req_pool_indices_cpu=torch.tensor(req_pool_indices, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        extend_prefix_lens_cpu=list(prefix_lens),
    )


def _build_in_process_layer_split_ranks(
    *,
    world_size: int,
    layer_num: int,
    num_pool_pages: int,
    use_fp4_indexer: bool = False,
):
    """Create ``world_size`` CPU LayerSplitDSATokenToKVPool instances wired to a
    shared collective broadcast simulator that records bytes transferred."""
    pools: list[LayerSplitDSATokenToKVPool] = []
    size = num_pool_pages * _PAGE_SIZE
    fake_cp_group = SimpleNamespace(
        world_size=world_size,
        rank_in_group=0,
        cpu_group=None,
        device="cpu",
        get_available_pynccl_comm=lambda: None,
    )
    with get_parallel().override(
        attn_cp_size=world_size,
        attn_dcp_size=1,
        attn_dcp_rank=0,
        attn_cp_group=fake_cp_group,
    ):
        for rank in range(world_size):
            pool = LayerSplitDSATokenToKVPool(
                size,
                page_size=_PAGE_SIZE,
                kv_lora_rank=_KV_LORA_RANK,
                dtype=torch.bfloat16,
                qk_rope_head_dim=_QK_ROPE_DIM,
                layer_num=layer_num,
                device="cpu",
                index_head_dim=_INDEX_HEAD_DIM,
                enable_memory_saver=False,
                kv_cache_dim=_KV_DIM,
                use_fp4_indexer=use_fp4_indexer,
                layer_shard_rank=rank,
                layer_shard_size=world_size,
            )
            pools.append(pool)

    # Collective simulator: calls across all ranks lockstep-exchange via a FIFO
    # queue of owner payloads (owner runs first, enqueuing 1..N broadcasts in
    # order; each non-owner rank consumes them in the exact same order).
    recorded_bytes: list[int] = []
    in_flight: dict[str, object] = {"payloads": [], "recv_cursor": {}}

    def install_broadcast(pool: LayerSplitDSATokenToKVPool, rank: int):
        def _sim_broadcast(
            tensor: torch.Tensor,
            owner_rank: int,
            use_layer_broadcast_comm: bool = False,
        ) -> torch.Tensor:
            payloads = in_flight["payloads"]
            if rank == owner_rank:
                payloads.append(tensor.clone())
                recorded_bytes.append(tensor.numel() * tensor.element_size())
            else:
                cursors = in_flight["recv_cursor"]
                idx = cursors.get(rank, 0)
                assert idx < len(payloads), (
                    f"Rank {rank} received broadcast #{idx} but owner only sent "
                    f"{len(payloads)}"
                )
                payload = payloads[idx]
                cursors[rank] = idx + 1
                assert tensor.shape == payload.shape and tensor.dtype == payload.dtype, (
                    f"Collective shape/dtype mismatch at seq #{idx}: "
                    f"{tensor.shape}/{tensor.dtype} vs {payload.shape}/{payload.dtype}"
                )
                tensor.copy_(payload)
            return tensor

        pool._broadcast_raw_tensor = _sim_broadcast

    def _cpu_scatter_mla_rows(
        dst_buffer: torch.Tensor,
        loc: torch.Tensor,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
    ) -> None:
        nope_dim = cache_k_nope.shape[-1]
        idx = loc.long()
        dst_buffer[idx, :, :nope_dim] = cache_k_nope
        if cache_k_rope is not None and cache_k_rope.numel() > 0:
            dst_buffer[idx, :, nope_dim:] = cache_k_rope

    for rank, pool in enumerate(pools):
        install_broadcast(pool, rank)
        pool._scatter_mla_rows = _cpu_scatter_mla_rows

    def run_collective(layer_id: int, fn):
        owner = get_layer_owner(layer_id, world_size, layer_num)
        in_flight["payloads"] = []
        in_flight["recv_cursor"] = {}
        order = [owner] + [r for r in range(world_size) if r != owner]
        results = {}
        for r in order:
            results[r] = fn(r, pools[r])
        return results

    return pools, recorded_bytes, run_collective


class TestActivePageSubsetBroadcast(CustomTestCase):
    def test_cold_first_chunk_zero_kv_broadcast_and_bit_exact(self):
        world_size, layer_num, num_pages = 4, 8, 16
        pools, recorded_bytes, run_collective = _build_in_process_layer_split_ranks(
            world_size=world_size,
            layer_num=layer_num,
            num_pool_pages=num_pages,
        )

        # Request occupies physical pages [2, 5, 7] (seq_len=160, prefix_len=0).
        req_to_token = torch.full((2, 256), -1, dtype=torch.int32)
        slots = torch.cat(
            [
                torch.arange(2 * _PAGE_SIZE, 3 * _PAGE_SIZE, dtype=torch.int32),
                torch.arange(5 * _PAGE_SIZE, 6 * _PAGE_SIZE, dtype=torch.int32),
                torch.arange(7 * _PAGE_SIZE, 7 * _PAGE_SIZE + 32, dtype=torch.int32),
            ]
        )
        req_to_token[0, :160] = slots
        req_pool = SimpleNamespace(req_to_token=req_to_token)
        batch = _make_fake_extend_batch([0], [160], [0])

        # Enter active-page scope on every rank.
        scopes = [
            layer_split_active_pages_scope(p, req_pool, batch) for p in pools
        ]
        for s in scopes:
            s.__enter__()
        try:
            for layer_id in range(layer_num):
                # 1. Prefetch: cold chunk 1 must transfer 0 bytes!
                run_collective(
                    layer_id, lambda r, p, lid=layer_id: p.prefetch_kv_buffer(lid)
                )
                self.assertEqual(recorded_bytes, [])

                # 2. Every rank writes the newly computed chunk locally.
                torch.manual_seed(100 + layer_id)
                k_nope = torch.randn((160, 1, _KV_LORA_RANK), dtype=torch.bfloat16)
                k_rope = torch.randn((160, 1, _QK_ROPE_DIM), dtype=torch.bfloat16)
                fake_layer = SimpleNamespace(layer_id=layer_id)
                for p in pools:
                    p.set_mla_kv_buffer(fake_layer, slots, k_nope, k_rope)

                # 3. Every rank reads back: still 0 broadcast bytes & bit-exact!
                expected = torch.cat([k_nope, k_rope], dim=-1)
                bufs = run_collective(
                    layer_id, lambda r, p, lid=layer_id: p.get_key_buffer(lid)
                )
                self.assertEqual(recorded_bytes, [])
                for rank, buf in bufs.items():
                    self.assertTrue(
                        torch.equal(buf[slots.long()], expected),
                        f"rank={rank} layer={layer_id} mismatch on cold chunk 1",
                    )
        finally:
            for s in scopes:
                s.__exit__(None, None, None)

    def test_warm_partial_page_prefix_prefetch_plus_write_merge_and_dedup(self):
        world_size, layer_num, num_pages = 4, 8, 20
        pools, recorded_bytes, run_collective = _build_in_process_layer_split_ranks(
            world_size=world_size,
            layer_num=layer_num,
            num_pool_pages=num_pages,
        )

        # Two concurrent requests sharing cached prefix page 4:
        # Req 0: prefix=80 (full page 4 + partial page 9[0..15]), extend=112 ->
        #        completes page 9[16..63] + new page 12[0..63].
        # Req 1: prefix=64 (shared page 4), extend=32 -> new page 15[0..31].
        # Unique prefix pages = {4, 9} (2 pages, NOT 3!).
        req_to_token = torch.full((4, 256), -1, dtype=torch.int32)
        req0_prefix = torch.cat(
            [
                torch.arange(4 * _PAGE_SIZE, 5 * _PAGE_SIZE, dtype=torch.int32),
                torch.arange(9 * _PAGE_SIZE, 9 * _PAGE_SIZE + 16, dtype=torch.int32),
            ]
        )
        req0_extend = torch.cat(
            [
                torch.arange(
                    9 * _PAGE_SIZE + 16, 10 * _PAGE_SIZE, dtype=torch.int32
                ),
                torch.arange(12 * _PAGE_SIZE, 13 * _PAGE_SIZE, dtype=torch.int32),
            ]
        )
        req1_prefix = torch.arange(4 * _PAGE_SIZE, 5 * _PAGE_SIZE, dtype=torch.int32)
        req1_extend = torch.arange(
            15 * _PAGE_SIZE, 15 * _PAGE_SIZE + 32, dtype=torch.int32
        )
        req_to_token[0, :80] = req0_prefix
        req_to_token[0, 80:192] = req0_extend
        req_to_token[1, :64] = req1_prefix
        req_to_token[1, 64:96] = req1_extend

        # Pre-populate cached prefix on owning ranks; fill non-owners & untouched
        # pages with sentinel poison to prove untouched pages are never copied.
        poison = torch.tensor(-123.5, dtype=torch.bfloat16)
        prefix_truth = {}
        for layer_id in range(layer_num):
            torch.manual_seed(200 + layer_id)
            p4 = torch.randn((_PAGE_SIZE, 1, _KV_DIM), dtype=torch.bfloat16)
            p9 = torch.randn((_PAGE_SIZE, 1, _KV_DIM), dtype=torch.bfloat16)
            prefix_truth[layer_id] = (p4, p9)
            owner = get_layer_owner(layer_id, world_size, layer_num)
            pools[owner].kv_buffer[layer_id].fill_(poison)
            pools[owner].kv_buffer[layer_id][
                4 * _PAGE_SIZE : 5 * _PAGE_SIZE
            ] = p4
            pools[owner].kv_buffer[layer_id][
                9 * _PAGE_SIZE : 9 * _PAGE_SIZE + 16
            ] = p9[:16]
        for p in pools:
            p.remote_kv_buffer.fill_(poison)

        req_pool = SimpleNamespace(req_to_token=req_to_token)
        batch = _make_fake_extend_batch([0, 1], [192, 96], [80, 64])
        all_extend_loc = torch.cat([req0_extend, req1_extend])

        scopes = [
            layer_split_active_pages_scope(p, req_pool, batch) for p in pools
        ]
        for s in scopes:
            s.__enter__()
        try:
            expected_kv_bytes_per_layer = (
                2 * _PAGE_SIZE * _KV_DIM * torch.bfloat16.itemsize
            )
            expected_index_bytes_per_layer = (
                2 * pools[0].index_key_cache.remote_buffer.shape[1]
            )
            for layer_id in range(layer_num):
                recorded_bytes.clear()
                run_collective(
                    layer_id, lambda r, p, lid=layer_id: p.prefetch_kv_buffer(lid)
                )
                # Exactly 2 deduplicated prefix pages (4 and 9) transferred for
                # Index-K first, then latent KV!
                self.assertEqual(
                    recorded_bytes,
                    [expected_index_bytes_per_layer, expected_kv_bytes_per_layer],
                )

                torch.manual_seed(300 + layer_id)
                k_nope = torch.randn(
                    (all_extend_loc.numel(), 1, _KV_LORA_RANK), dtype=torch.bfloat16
                )
                k_rope = torch.randn(
                    (all_extend_loc.numel(), 1, _QK_ROPE_DIM), dtype=torch.bfloat16
                )
                fake_layer = SimpleNamespace(layer_id=layer_id)
                for p in pools:
                    p.set_mla_kv_buffer(fake_layer, all_extend_loc, k_nope, k_rope)

                bufs = run_collective(
                    layer_id, lambda r, p, lid=layer_id: p.get_key_buffer(lid)
                )
                # No extra broadcast at read time!
                self.assertEqual(len(recorded_bytes), 2)

                p4_ref, p9_ref = prefix_truth[layer_id]
                new_ref = torch.cat([k_nope, k_rope], dim=-1)
                for rank, buf in bufs.items():
                    # Cached prefix page 4 intact.
                    self.assertTrue(
                        torch.equal(buf[4 * _PAGE_SIZE : 5 * _PAGE_SIZE], p4_ref)
                    )
                    # Partial boundary page 9: prefix [0..15] intact AND
                    # newly written [16..63] intact!
                    self.assertTrue(
                        torch.equal(
                            buf[9 * _PAGE_SIZE : 9 * _PAGE_SIZE + 16], p9_ref[:16]
                        )
                    )
                    self.assertTrue(
                        torch.equal(buf[all_extend_loc.long()], new_ref)
                    )
                    # Untouched page 1 remains poison.
                    self.assertTrue(
                        torch.all(buf[1 * _PAGE_SIZE : 2 * _PAGE_SIZE] == poison)
                    )
        finally:
            for s in scopes:
                s.__exit__(None, None, None)

    def test_cross_batch_invalidation_prevents_stale_pages(self):
        world_size, layer_num, num_pages = 2, 2, 8
        pools, recorded_bytes, run_collective = _build_in_process_layer_split_ranks(
            world_size=world_size,
            layer_num=layer_num,
            num_pool_pages=num_pages,
        )
        # Rank 0 owns layer 0; write distinct values to page 1 and page 3.
        p1_val = torch.full((_PAGE_SIZE, 1, _KV_DIM), 3.0, dtype=torch.bfloat16)
        p3_val = torch.full((_PAGE_SIZE, 1, _KV_DIM), 7.0, dtype=torch.bfloat16)
        pools[0].kv_buffer[0][1 * _PAGE_SIZE : 2 * _PAGE_SIZE] = p1_val
        pools[0].kv_buffer[0][3 * _PAGE_SIZE : 4 * _PAGE_SIZE] = p3_val
        pools[1].remote_kv_buffer.zero_()

        req_to_token = torch.full((2, 128), -1, dtype=torch.int32)
        req_to_token[0, :_PAGE_SIZE] = torch.arange(
            1 * _PAGE_SIZE, 2 * _PAGE_SIZE, dtype=torch.int32
        )
        req_to_token[1, :_PAGE_SIZE] = torch.arange(
            3 * _PAGE_SIZE, 4 * _PAGE_SIZE, dtype=torch.int32
        )
        req_pool = SimpleNamespace(req_to_token=req_to_token)

        # Batch 1 reads page 1 of layer 0.
        b1 = _make_fake_extend_batch([0], [_PAGE_SIZE], [_PAGE_SIZE])
        s1 = [layer_split_active_pages_scope(p, req_pool, b1) for p in pools]
        for s in s1:
            s.__enter__()
        bufs1 = run_collective(0, lambda r, p: p.get_key_buffer(0))
        self.assertTrue(
            torch.equal(bufs1[1][1 * _PAGE_SIZE : 2 * _PAGE_SIZE], p1_val)
        )
        for s in s1:
            s.__exit__(None, None, None)

        # Batch 2 reads page 3 of the SAME layer 0: must re-broadcast page 3!
        b2 = _make_fake_extend_batch([1], [_PAGE_SIZE], [_PAGE_SIZE])
        s2 = [layer_split_active_pages_scope(p, req_pool, b2) for p in pools]
        for s in s2:
            s.__enter__()
        bufs2 = run_collective(0, lambda r, p: p.get_key_buffer(0))
        self.assertTrue(
            torch.equal(bufs2[1][3 * _PAGE_SIZE : 4 * _PAGE_SIZE], p3_val)
        )
        for s in s2:
            s.__exit__(None, None, None)

    def test_index_key_cache_active_page_subset_fp8_and_fp4(self):
        for use_fp4 in (False, True):
            with self.subTest(use_fp4_indexer=use_fp4):
                world_size, layer_num, num_pages = 4, 8, 12
                pools, recorded_bytes, run_collective = (
                    _build_in_process_layer_split_ranks(
                        world_size=world_size,
                        layer_num=layer_num,
                        num_pool_pages=num_pages,
                        use_fp4_indexer=use_fp4,
                    )
                )
                expected_row_bytes = _PAGE_SIZE * (68 if use_fp4 else 132)
                self.assertEqual(
                    pools[0].index_key_cache.remote_buffer.shape[1],
                    expected_row_bytes,
                )

                active_pages = [1, 4, 6]
                req_to_token = torch.full((1, 256), -1, dtype=torch.int32)
                for idx, pg in enumerate(active_pages):
                    req_to_token[0, idx * _PAGE_SIZE : (idx + 1) * _PAGE_SIZE] = (
                        torch.arange(
                            pg * _PAGE_SIZE, (pg + 1) * _PAGE_SIZE, dtype=torch.int32
                        )
                    )
                req_pool = SimpleNamespace(req_to_token=req_to_token)
                batch = _make_fake_extend_batch([0], [len(active_pages) * _PAGE_SIZE], [0])

                truth = {}
                for layer_id in range(layer_num):
                    owner = get_layer_owner(layer_id, world_size, layer_num)
                    g = torch.Generator().manual_seed(500 + layer_id)
                    data = torch.randint(
                        0,
                        256,
                        (len(active_pages), expected_row_bytes),
                        dtype=torch.uint8,
                        generator=g,
                    )
                    truth[layer_id] = data
                    pools[owner].index_key_cache.buffer[layer_id].fill_(0xEE)
                    for idx, pg in enumerate(active_pages):
                        pools[owner].index_key_cache.buffer[layer_id][pg] = data[idx]
                for p in pools:
                    p.index_key_cache.remote_buffer.fill_(0xEE)

                scopes = [
                    layer_split_active_pages_scope(p, req_pool, batch) for p in pools
                ]
                for s in scopes:
                    s.__enter__()
                try:
                    for layer_id in range(layer_num):
                        recorded_bytes.clear()
                        bufs = run_collective(
                            layer_id,
                            lambda r, p, lid=layer_id: p.get_broadcastable_index_k_with_scale_buffer(
                                lid
                            ),
                        )
                        self.assertEqual(
                            recorded_bytes, [len(active_pages) * expected_row_bytes]
                        )
                        for rank, buf in bufs.items():
                            for idx, pg in enumerate(active_pages):
                                self.assertTrue(
                                    torch.equal(buf[pg], truth[layer_id][idx]),
                                    f"fp4={use_fp4} rank={rank} layer={layer_id} page={pg}",
                                )
                            # Untouched page 0 stays untouched on non-owners.
                            self.assertTrue(torch.all(buf[0] == 0xEE))
                finally:
                    for s in scopes:
                        s.__exit__(None, None, None)

    def test_fallback_full_buffer_broadcast_without_active_pages(self):
        world_size, layer_num, num_pages = 2, 4, 6
        pools, recorded_bytes, run_collective = _build_in_process_layer_split_ranks(
            world_size=world_size,
            layer_num=layer_num,
            num_pool_pages=num_pages,
        )
        # Without entering layer_split_active_pages_scope, prefetch & index read
        # fall back to full-buffer broadcast for backward compatibility.
        expected_kv = torch.randn(
            ((num_pages + 1) * _PAGE_SIZE, 1, _KV_DIM), dtype=torch.bfloat16
        )
        expected_idx = torch.randint(
            0, 256, (num_pages + 1, _PAGE_SIZE * 132), dtype=torch.uint8
        )
        pools[0].kv_buffer[0].copy_(expected_kv)
        pools[0].index_key_cache.buffer[0].copy_(expected_idx)
        pools[1].remote_kv_buffer.zero_()
        pools[1].index_key_cache.remote_buffer.zero_()

        recorded_bytes.clear()
        run_collective(0, lambda r, p: p.prefetch_kv_buffer(0))
        self.assertEqual(recorded_bytes, [expected_kv.nbytes])
        kv_bufs = run_collective(0, lambda r, p: p.get_key_buffer(0))
        self.assertTrue(torch.equal(kv_bufs[1], expected_kv))

        recorded_bytes.clear()
        idx_bufs = run_collective(
            0, lambda r, p: p.get_broadcastable_index_k_with_scale_buffer(0)
        )
        self.assertEqual(recorded_bytes, [expected_idx.nbytes])
        self.assertTrue(torch.equal(idx_bufs[1], expected_idx))


class TestHybridLinearLayerSplitPool(CustomTestCase):
    def test_hybrid_pool_delegates_ownership_layer_ids_v_head_dim_and_prefetch(self):
        # Kimi-K3.1 style non-contiguous DSA layers (every 4th layer).
        full_attn_layer_ids = [3, 7, 11, 15, 19, 23, 27, 31]
        world_size = 4
        mamba_stub = SimpleNamespace()
        fake_cp_group = SimpleNamespace(
            world_size=world_size,
            rank_in_group=0,
            cpu_group=None,
            device="cpu",
            get_available_pynccl_comm=lambda: None,
        )

        hybrids: list[HybridLinearKVPool] = []
        with get_parallel().override(
            attn_cp_size=world_size,
            attn_dcp_size=1,
            attn_dcp_rank=0,
            attn_cp_group=fake_cp_group,
        ):
            for rank in range(world_size):
                from functools import partial

                hybrid = HybridLinearKVPool(
                    size=_PAGE_SIZE * 4,
                    dtype=torch.bfloat16,
                    page_size=_PAGE_SIZE,
                    head_num=1,
                    head_dim=_KV_DIM,
                    full_attention_layer_ids=full_attn_layer_ids,
                    device="cpu",
                    mamba_pool=mamba_stub,
                    use_mla=True,
                    kv_lora_rank=_KV_LORA_RANK,
                    qk_rope_head_dim=_QK_ROPE_DIM,
                    use_dsa=True,
                    index_head_dim=_INDEX_HEAD_DIM,
                    kv_cache_dim=_KV_DIM,
                    full_kv_pool_class=partial(
                        LayerSplitDSATokenToKVPool,
                        layer_shard_rank=rank,
                        layer_shard_size=world_size,
                    ),
                )
                hybrids.append(hybrid)

        # Verify ownership partition covers all 8 global DSA layers once.
        seen_global: list[int] = []
        for rank, h in enumerate(hybrids):
            self.assertTrue(h.layer_shard_enabled)
            self.assertEqual(h.layer_shard_rank, rank)
            self.assertEqual(h.layer_shard_size, world_size)

            owned = [lid for lid in full_attn_layer_ids if h._is_layer_owned(lid)]
            self.assertEqual(h.get_kv_layer_ids(), owned)
            ptrs, lens, item_lens = h.get_contiguous_buf_infos()
            idx_ptrs, idx_lens, idx_item_lens = h.full_kv_pool.get_state_buf_infos()
            self.assertEqual(len(ptrs), len(owned))
            self.assertEqual(len(idx_ptrs), len(owned))
            seen_global.extend(owned)

            # get_v_head_dim() must NOT trigger a broadcast!
            h.full_kv_pool._broadcast_raw_tensor = lambda *a, **kw: self.fail(
                "get_v_head_dim unexpectedly triggered broadcast"
            )
            self.assertEqual(h.get_v_head_dim(), _KV_LORA_RANK)

        self.assertEqual(sorted(seen_global), full_attn_layer_ids)

    def test_pool_configurator_indexer_sizing_counts_sharded_layers_for_kimi_k31(self):
        # Kimi-K3.1 has 23 DSA layers and no skip_topk_layers.
        # Under cp_size=8 layer split, indexer cell size should budget
        # ceil(23/8) + 1 = 4 layers, NOT 23.
        hf_config = SimpleNamespace(
            index_head_dim=128,
            index_topk=2048,
            mla_use_dsa=True,
            model_type="kimi_linear",
        )
        kvc = SimpleNamespace(
            is_draft_worker=False,
            use_mla_backend=True,
            kv_cache_dtype=torch.float8_e4m3fn,
            server_args=SimpleNamespace(
                enable_hisparse=False, indexer_kv_cache_dtype="auto"
            ),
            model_config=SimpleNamespace(hf_config=hf_config),
            layer_info=SimpleNamespace(start_layer=0, end_layer=92),
        )
        cfg = DefaultPoolConfigurator.__new__(DefaultPoolConfigurator)
        with (
            get_context().override_server_args(
                tp_size=8,
                enable_prefill_cp=True,
                attn_cp_size=8,
                enable_dsa_cache_layer_split=True,
                enable_fp4_indexer=False,
            ),
            get_parallel().override(
                tp_size=8,
                attn_tp_size=1,
                attn_dp_size=1,
                attn_cp_size=8,
                attn_cp_rank=0,
                moe_tp_size=8,
                moe_ep_size=1,
                moe_dp_size=1,
            ),
            patch(
                "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator._should_elide_dsa_index_k",
                return_value=False,
            ),
        ):
            sharded_bytes = cfg._compute_dsa_indexer_cell_size(
                kvc=kvc, num_layers=23
            )
        self.assertEqual(sharded_bytes, 132 * 4)


class TestKimiK31LayerSplitMooncakePDTransfer(CustomTestCase):
    def _build_decode_conn_mgr(self, attn_tp_size: int = 8, dcp_size: int = 8):
        mgr = CommonKVManager.__new__(CommonKVManager)
        mgr.attn_tp_size = attn_tp_size
        mgr.attn_cp_size = 1
        mgr.attn_cp_rank = 0
        mgr.pp_size = 1
        mgr.pp_rank = 0
        mgr.dcp_size = dcp_size
        mgr.is_mla_backend = False
        mgr.is_hybrid_mla_backend = True
        mgr.enable_all_cp_ranks_for_transfer = False
        mgr.kv_args = SimpleNamespace(engine_rank=0)
        return mgr

    def test_all_three_kimi_topologies_byte_exact_to_tp8_dcp8_decode(self):
        # 23 DSA layers at [3, 7, ..., 91] + 69 KDA layers (all others in 0..91).
        total_layers = 92
        dsa_layers = list(range(3, total_layers, 4))
        kda_layers = [l for l in range(total_layers) if l not in set(dsa_layers)]
        self.assertEqual(len(dsa_layers), 23)
        self.assertEqual(len(kda_layers), 69)

        decode_tp = 8
        decode_dcp = 8
        kv_tok_bytes = 32  # compact token bytes for fast CPU verification
        idx_k_bytes = 16
        idx_s_bytes = 4
        idx_tok_bytes = idx_k_bytes + idx_s_bytes
        idx_page_bytes = _PAGE_SIZE * idx_tok_bytes
        mamba_total_heads = 16
        mamba_head_bytes = 8  # bytes per head per layer

        # 2 pages = 128 tokens (divisible by dcp_size=8 -> 16 tokens/decode rank)
        num_tokens = 2 * _PAGE_SIZE
        prefill_pages = np.array([3, 1], dtype=np.int32)
        decode_dst_pages = np.array([2, 0], dtype=np.int32)

        rng = np.random.default_rng(2026)
        canonical_kv = {
            lid: rng.integers(0, 256, (6 * _PAGE_SIZE, kv_tok_bytes), dtype=np.uint8)
            for lid in dsa_layers
        }
        canonical_idx = {
            lid: rng.integers(0, 256, (6, idx_page_bytes), dtype=np.uint8)
            for lid in dsa_layers
        }
        # Canonical Mamba state per KDA layer: [num_slots=2, total_heads, head_bytes]
        canonical_mamba = {
            lid: rng.integers(
                0, 256, (2, mamba_total_heads, mamba_head_bytes), dtype=np.uint8
            )
            for lid in kda_layers
        }

        # Test P5 (PP1xTP8xPCP8), P4 (PP2xTP4xPCP4), P3 (PP4xTP2xPCP2)
        for pp_size, cp_tp_size in ((1, 8), (2, 4), (4, 2)):
            with self.subTest(pp_size=pp_size, cp_tp_size=cp_tp_size):
                # 1. Verify Decode rank-mapping fan-in.
                decode_mgr = self._build_decode_conn_mgr(
                    attn_tp_size=decode_tp, dcp_size=decode_dcp
                )
                # Prefill CP-TP sharing registers attn_tp_size=cp_tp_size, attn_cp_size=1.
                info = PrefillServerInfo(
                    attn_tp_size=cp_tp_size,
                    attn_cp_size=1,
                    dp_size=1,
                    pp_size=pp_size,
                    page_size=_PAGE_SIZE,
                    kv_cache_dtype="fp8_e4m3",
                    follow_bootstrap_room=True,
                    enable_dsa_cache_layer_split=True,
                )
                decode_mgr._resolve_rank_mapping(info)
                self.assertIsNone(info.target_tp_rank)
                self.assertEqual(info.target_tp_ranks, list(range(cp_tp_size)))
                self.assertEqual(info.target_cp_ranks, [0])
                self.assertEqual(info.target_pp_ranks, list(range(pp_size)))
                self.assertEqual(info.required_dst_info_num, decode_tp)
                self.assertEqual(
                    info.required_prefill_response_num, cp_tp_size * pp_size
                )

                # 2. Allocate clean Decode destination buffers for all 8 Decode ranks.
                decode_kv_dst = {
                    d: [
                        np.full((4 * _PAGE_SIZE, kv_tok_bytes), 0xA5, dtype=np.uint8)
                        for _ in dsa_layers
                    ]
                    for d in range(decode_tp)
                }
                decode_idx_dst = {
                    d: [
                        np.full((4, idx_page_bytes), 0xA5, dtype=np.uint8)
                        for _ in dsa_layers
                    ]
                    for d in range(decode_tp)
                }
                decode_mamba_heads = mamba_total_heads // decode_tp
                decode_mamba_dst = {
                    d: [
                        np.full(
                            (2, decode_mamba_heads, mamba_head_bytes),
                            0xA5,
                            dtype=np.uint8,
                        )
                        for _ in kda_layers
                    ]
                    for d in range(decode_tp)
                }
                aux_writes = {d: 0 for d in range(decode_tp)}

                # 3. Simulate every Prefill rank (pp_rank, tp_rank) transferring
                #    to every Decode rank d in 0..7.
                for pp_rank in range(pp_size):
                    st_l, ed_l = get_layer_shard_range(pp_rank, pp_size, total_layers)
                    stage_dsa = [l for l in dsa_layers if st_l <= l < ed_l]
                    stage_kda = [l for l in kda_layers if st_l <= l < ed_l]

                    for tp_rank in range(cp_tp_size):
                        own_st, own_ed = get_layer_shard_range(
                            tp_rank, cp_tp_size, len(stage_dsa)
                        )
                        owned_dsa = stage_dsa[own_st:own_ed]

                        src_kv = [canonical_kv[l] for l in owned_dsa]
                        src_idx = [canonical_idx[l] for l in owned_dsa]
                        prefill_mamba_heads = mamba_total_heads // cp_tp_size
                        h0 = tp_rank * prefill_mamba_heads
                        h1 = h0 + prefill_mamba_heads
                        src_mamba = [
                            np.ascontiguousarray(canonical_mamba[l][:, h0:h1, :])
                            for l in stage_kda
                        ]

                        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
                        mgr.attn_tp_size = 1
                        mgr.state_tp_size = cp_tp_size
                        mgr.attn_cp_size = cp_tp_size
                        mgr.attn_cp_rank = tp_rank
                        mgr.dcp_size = 1
                        mgr.dcp_rank = 0
                        mgr.pp_size = pp_size
                        mgr.pp_rank = pp_rank
                        mgr.kv_shard_size = 1
                        mgr.kv_shard_rank = 0
                        mgr.is_mla_backend = False
                        mgr.is_hybrid_mla_backend = True
                        mgr.layer_split_state_peer_only = True
                        mgr.enable_custom_mem_pool = False
                        mgr.max_transfer_batch_indices = 0
                        mgr.state_strides_validated = set()
                        mgr.request_status = {_ROOM: KVPoll.Transferring}
                        mgr.kv_args = SimpleNamespace(
                            engine_rank=tp_rank,
                            page_size=_PAGE_SIZE,
                            num_draft_entries=0,
                            prefill_start_layer=st_l,
                            prefill_end_layer=ed_l,
                            kv_data_ptrs=[x.ctypes.data for x in src_kv],
                            kv_item_lens=[_PAGE_SIZE * kv_tok_bytes for _ in src_kv],
                            kv_layer_ids=list(owned_dsa),
                            dsa_index_k_token_bytes=(idx_k_bytes, idx_s_bytes),
                            state_types=[StateType.MAMBA, StateType.DSA],
                            state_data_ptrs=[
                                [x.ctypes.data for x in src_mamba],
                                [x.ctypes.data for x in src_idx],
                            ],
                            state_item_lens=[
                                [prefill_mamba_heads * mamba_head_bytes for _ in src_mamba],
                                [idx_page_bytes for _ in src_idx],
                            ],
                            state_dim_per_tensor=[
                                [prefill_mamba_heads for _ in src_mamba],
                                [],
                            ],
                            state_conv_shard_groups=[
                                [None for _ in src_mamba],
                                [],
                            ],
                            state_slice_outer_counts=[
                                [1 for _ in src_mamba],
                                [],
                            ],
                            state_layer_ids=[list(stage_kda), list(owned_dsa)],
                            state_window_tails=[None, None],
                        )

                        def _memmove_transfer(session_id, blocks):
                            for src_addr, dst_addr, length in blocks:
                                ctypes.memmove(dst_addr, src_addr, length)
                            return 0

                        mgr._transfer_data = _memmove_transfer

                        with (
                            patch(
                                "sglang.srt.disaggregation.mooncake.conn.get_parallel",
                                return_value=SimpleNamespace(
                                    enable_dsa_cache_layer_split=True,
                                    enable_kv_cache_sharding=False,
                                ),
                            ),
                            patch(
                                "sglang.srt.disaggregation.common.conn.get_parallel",
                                return_value=SimpleNamespace(
                                    enable_dsa_cache_layer_split=True,
                                    enable_cp_tp_group_sharing=True,
                                ),
                            ),
                            patch(
                                "sglang.srt.disaggregation.mooncake.conn.get_memory",
                                return_value=SimpleNamespace(enable_unified_memory=False),
                            ),
                        ):
                            for d in range(decode_tp):
                                reg = SimpleNamespace(
                                    dst_kv_ptrs=[x.ctypes.data for x in decode_kv_dst[d]],
                                    dst_kv_item_lens=[
                                        _PAGE_SIZE * kv_tok_bytes for _ in dsa_layers
                                    ],
                                    dst_kv_layer_ids=list(dsa_layers),
                                    dst_state_data_ptrs=[
                                        [x.ctypes.data for x in decode_mamba_dst[d]],
                                        [x.ctypes.data for x in decode_idx_dst[d]],
                                    ],
                                    dst_state_item_lens=[
                                        [
                                            decode_mamba_heads * mamba_head_bytes
                                            for _ in kda_layers
                                        ],
                                        [idx_page_bytes for _ in dsa_layers],
                                    ],
                                    dst_state_dim_per_tensor=[
                                        [decode_mamba_heads for _ in kda_layers],
                                        [],
                                    ],
                                    dst_state_layer_ids=[
                                        list(kda_layers),
                                        list(dsa_layers),
                                    ],
                                    dst_tp_rank=d,
                                    dst_attn_tp_size=decode_tp,
                                    dst_dcp_size=decode_dcp,
                                    dst_dcp_rank=d,
                                    requires_dcp_relayout=True,
                                )

                                # Verify skip flags never drop owned DSA KV!
                                self.assertEqual(
                                    mgr._get_dsa_cache_transfer_skip_flags(reg),
                                    (False, False),
                                )

                                # A) Send owned DSA KV + owned DSA Index-K via DCP relayout.
                                dsa_idx_entries = mgr.dsa_index_k_dcp_entries(reg)
                                rc = mgr.send_kvcache_dcp(
                                    mooncake_session_id=f"d{d}",
                                    prefill_kv_indices=prefill_pages,
                                    dst_kv_ptrs=reg.dst_kv_ptrs,
                                    dst_kv_indices=decode_dst_pages,
                                    dcp_token_item_lens=[kv_tok_bytes for _ in owned_dsa],
                                    dst_dcp_size=decode_dcp,
                                    dst_dcp_rank=d,
                                    src_page_offset=0,
                                    decode_prefix_len=0,
                                    num_kv_tokens=num_tokens,
                                    executor=None,
                                    dst_layer_ids=reg.dst_kv_layer_ids,
                                    dst_kv_item_lens=reg.dst_kv_item_lens,
                                    dsa_index_k=dsa_idx_entries,
                                )
                                self.assertEqual(rc, 0)

                                # B) Send Mamba state (gated to peer TP shard!).
                                req_info = SimpleNamespace(
                                    room=_ROOM,
                                    mooncake_session_id=f"d{d}",
                                    dst_state_indices=[[1], decode_dst_pages],
                                )
                                rc_extra = mgr.maybe_send_extra(
                                    req_info,
                                    [[1], prefill_pages],
                                    executor=None,
                                    target_rank_registration_info=reg,
                                )
                                self.assertEqual(rc_extra, 0)

                                # C) Track aux peer election.
                                if mgr._is_layer_split_aux_peer(d, decode_tp):
                                    aux_writes[d] += 1

                # 4. Assert BYTE-EXACT correctness on EVERY Decode rank d in 0..7!
                src_token_slots = np.concatenate(
                    [
                        np.arange(pg * _PAGE_SIZE, (pg + 1) * _PAGE_SIZE)
                        for pg in prefill_pages
                    ]
                )
                dst_token_slots = np.concatenate(
                    [
                        np.arange(pg * _PAGE_SIZE, (pg + 1) * _PAGE_SIZE)
                        for pg in decode_dst_pages
                    ]
                )
                for d in range(decode_tp):
                    # Each Decode rank receives aux from exactly 1 TP peer per PP stage.
                    self.assertEqual(aux_writes[d], pp_size)

                    # DCP rank d receives logical tokens d, d+8, d+16, ...
                    expected_src_rows = src_token_slots[d::decode_dcp]
                    expected_dst_rows = dst_token_slots[: len(expected_src_rows)]

                    # All 23 DSA KV layers byte-exact!
                    for l_idx, lid in enumerate(dsa_layers):
                        np.testing.assert_array_equal(
                            decode_kv_dst[d][l_idx][expected_dst_rows],
                            canonical_kv[lid][expected_src_rows],
                            err_msg=f"KV mismatch pp={pp_size} tp={cp_tp_size} d={d} layer={lid}",
                        )
                        # All 23 DSA Index-K layers (keys AND scales) byte-exact!
                        src_page_view = canonical_idx[lid]
                        dst_page_view = decode_idx_dst[d][l_idx]
                        for s_row, t_row in zip(expected_src_rows, expected_dst_rows):
                            sp, so = divmod(int(s_row), _PAGE_SIZE)
                            tp_pg, to = divmod(int(t_row), _PAGE_SIZE)
                            # Key slice
                            np.testing.assert_array_equal(
                                dst_page_view[
                                    tp_pg, to * idx_k_bytes : (to + 1) * idx_k_bytes
                                ],
                                src_page_view[
                                    sp, so * idx_k_bytes : (so + 1) * idx_k_bytes
                                ],
                            )
                            # Scale slice
                            s_base = _PAGE_SIZE * idx_k_bytes
                            np.testing.assert_array_equal(
                                dst_page_view[
                                    tp_pg,
                                    s_base + to * idx_s_bytes : s_base
                                    + (to + 1) * idx_s_bytes,
                                ],
                                src_page_view[
                                    sp,
                                    s_base + so * idx_s_bytes : s_base
                                    + (so + 1) * idx_s_bytes,
                                ],
                            )

                    # All 69 KDA Mamba layers byte-exact on slot 1 (and slot 0 untouched)!
                    dh0 = d * decode_mamba_heads
                    dh1 = dh0 + decode_mamba_heads
                    for l_idx, lid in enumerate(kda_layers):
                        np.testing.assert_array_equal(
                            decode_mamba_dst[d][l_idx][1],
                            canonical_mamba[lid][1, dh0:dh1, :],
                            err_msg=f"Mamba mismatch pp={pp_size} tp={cp_tp_size} d={d} layer={lid}",
                        )
                        self.assertTrue(np.all(decode_mamba_dst[d][l_idx][0] == 0xA5))


class TestKimiK31LayerSplitConfigHooks(CustomTestCase):
    def _make_fake_model(self, arch: str):
        hf_config = SimpleNamespace(
            architectures=[arch],
            linear_attn_config={"num_heads": 96},
            is_kimi_k3=True,
        )
        return SimpleNamespace(hf_config=hf_config)

    def test_cp_tp_sharing_allows_layer_split_for_kimi_k31_prefill_mooncake(self):
        from sglang.srt.arg_groups.cp_tp_group_sharing_hook import (
            resolve_cp_tp_group_sharing,
        )
        from sglang.srt.arg_groups.model_override_base import resolved_view
        from sglang.srt.server_args import ServerArgs

        for pp_size, tp_size in ((1, 8), (2, 4), (4, 2)):
            with self.subTest(pp_size=pp_size, tp_size=tp_size):
                sa = ServerArgs(
                    model_path="dummy",
                    tp_size=tp_size,
                    pp_size=pp_size,
                    enable_prefill_cp=True,
                    attn_cp_size=tp_size,
                    cp_strategy="interleave",
                    disaggregation_mode="prefill",
                    disaggregation_transfer_backend="mooncake",
                    enable_dsa_cache_layer_split=True,
                )
                model = self._make_fake_model("KimiK31ForConditionalGeneration")
                with patch(
                    "sglang.srt.arg_groups.cp_tp_group_sharing_hook.mambaish_config",
                    return_value=model.hf_config,
                ):
                    resolve_cp_tp_group_sharing(sa, model)
                self.assertTrue(resolved_view(sa).enable_cp_tp_group_sharing)

    def test_cp_tp_sharing_rejects_layer_split_on_unified_memory_or_other_arch(self):
        from sglang.srt.arg_groups.cp_tp_group_sharing_hook import (
            resolve_cp_tp_group_sharing,
        )
        from sglang.srt.server_args import ServerArgs

        # Unified memory is rejected for Kimi-K3.1 layer split.
        sa_unified = ServerArgs(
            model_path="dummy",
            tp_size=8,
            enable_prefill_cp=True,
            attn_cp_size=8,
            cp_strategy="interleave",
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            enable_dsa_cache_layer_split=True,
            enable_unified_memory=True,
        )
        model_k31 = self._make_fake_model("KimiK31ForConditionalGeneration")
        with patch(
            "sglang.srt.arg_groups.cp_tp_group_sharing_hook.mambaish_config",
            return_value=model_k31.hf_config,
        ):
            with self.assertRaisesRegex(ValueError, "enable-dsa-cache-layer-split"):
                resolve_cp_tp_group_sharing(sa_unified, model_k31)

        # Non-K3.1 hybrid architectures still reject layer split.
        sa_glm = ServerArgs(
            model_path="dummy",
            tp_size=8,
            enable_prefill_cp=True,
            attn_cp_size=8,
            cp_strategy="interleave",
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            enable_dsa_cache_layer_split=True,
        )
        model_glm = self._make_fake_model("Glm5NextForConditionalGeneration")
        with patch(
            "sglang.srt.arg_groups.cp_tp_group_sharing_hook.mambaish_config",
            return_value=model_glm.hf_config,
        ):
            with self.assertRaisesRegex(ValueError, "enable-dsa-cache-layer-split"):
                resolve_cp_tp_group_sharing(sa_glm, model_glm)


class TestIndexKeyAsyncPrefetchAndLocalWrite(unittest.TestCase):
    """Verify LayerSplit Index-K async prefix prefetch and local non-owner write."""

    def test_cold_chunk_index_k_prefetch_and_local_write_zero_broadcast(self):
        world_size, layer_num, num_pages = 4, 4, 8
        pools, recorded_bytes, run_collective = _build_in_process_layer_split_ranks(
            world_size=world_size,
            layer_num=layer_num,
            num_pool_pages=num_pages,
        )
        req_to_token = torch.full((1, 128), -1, dtype=torch.int32)
        new_loc = torch.arange(2 * _PAGE_SIZE, 3 * _PAGE_SIZE, dtype=torch.int32)
        req_to_token[0, :_PAGE_SIZE] = new_loc
        req_pool = SimpleNamespace(req_to_token=req_to_token)
        batch = _make_fake_extend_batch([0], [_PAGE_SIZE], [0])

        row_bytes = pools[0].index_key_cache.remote_buffer.shape[1]
        for p in pools:
            p.index_key_cache.remote_buffer.fill_(0xCC)

        scopes = [layer_split_active_pages_scope(p, req_pool, batch) for p in pools]
        for s in scopes:
            s.__enter__()
        try:
            for layer_id in range(layer_num):
                recorded_bytes.clear()
                run_collective(
                    layer_id, lambda r, p, lid=layer_id: p.prefetch_kv_buffer(lid)
                )
                # Cold chunk: 0 bytes broadcast for BOTH Index-K and latent KV!
                self.assertEqual(recorded_bytes, [])

                g = torch.Generator().manual_seed(900 + layer_id)
                new_page_bytes = torch.randint(
                    0, 256, (row_bytes,), dtype=torch.uint8, generator=g
                )
                for p in pools:
                    write_buf = p.prepare_index_k_write_buffer(layer_id)
                    self.assertIsNotNone(write_buf)
                    write_buf[2] = new_page_bytes

                bufs = run_collective(
                    layer_id,
                    lambda r, p, lid=layer_id: p.get_broadcastable_index_k_with_scale_buffer(
                        lid
                    ),
                )
                # Zero broadcasts at read time too!
                self.assertEqual(recorded_bytes, [])
                for rank, buf in bufs.items():
                    self.assertTrue(
                        torch.equal(buf[2], new_page_bytes),
                        f"rank={rank} layer={layer_id}",
                    )
        finally:
            for s in scopes:
                s.__exit__(None, None, None)

    def test_warm_chunk_index_k_async_event_and_local_write(self):
        world_size, layer_num, num_pages = 4, 4, 10
        pools, recorded_bytes, run_collective = _build_in_process_layer_split_ranks(
            world_size=world_size,
            layer_num=layer_num,
            num_pool_pages=num_pages,
        )

        # Install fake broadcast stream + Event to prove Index-K uses async
        # event wait instead of blocking on latent-KV stream.
        events_recorded = []
        events_waited = []

        class _FakeEvent:
            def __init__(self):
                self.recorded_streams = []

            def record(self, stream):
                self.recorded_streams.append(stream)
                events_recorded.append(self)

        class _FakeStream:
            def __init__(self, name):
                self.name = name

            def wait_stream(self, other):
                pass

            def wait_event(self, ev):
                events_waited.append(ev)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _FakeDeviceModule:
            Event = _FakeEvent

            def __init__(self):
                self._cur = _FakeStream("main")

            def current_stream(self):
                return self._cur

            def stream(self, s):
                return s

        for p in pools:
            p.device_module = _FakeDeviceModule()
            p.kv_broadcast_stream = _FakeStream("kv_bcast")
            p.layer_broadcast_comm = object()

        # Prefix page 1 (64 tok) + newly extended page 5 (64 tok).
        req_to_token = torch.full((1, 256), -1, dtype=torch.int32)
        req_to_token[0, :_PAGE_SIZE] = torch.arange(
            1 * _PAGE_SIZE, 2 * _PAGE_SIZE, dtype=torch.int32
        )
        req_to_token[0, _PAGE_SIZE : 2 * _PAGE_SIZE] = torch.arange(
            5 * _PAGE_SIZE, 6 * _PAGE_SIZE, dtype=torch.int32
        )
        req_pool = SimpleNamespace(req_to_token=req_to_token)
        batch = _make_fake_extend_batch([0], [2 * _PAGE_SIZE], [_PAGE_SIZE])

        row_bytes = pools[0].index_key_cache.remote_buffer.shape[1]
        prefix_truth = {}
        for layer_id in range(layer_num):
            owner = get_layer_owner(layer_id, world_size, layer_num)
            g = torch.Generator().manual_seed(1100 + layer_id)
            p1 = torch.randint(0, 256, (row_bytes,), dtype=torch.uint8, generator=g)
            prefix_truth[layer_id] = p1
            pools[owner].index_key_cache.buffer[layer_id].fill_(0xAA)
            pools[owner].index_key_cache.buffer[layer_id][1] = p1
        for p in pools:
            p.index_key_cache.remote_buffer.fill_(0xAA)

        scopes = [layer_split_active_pages_scope(p, req_pool, batch) for p in pools]
        for s in scopes:
            s.__enter__()
        try:
            expected_kv_bytes = _PAGE_SIZE * _KV_DIM * torch.bfloat16.itemsize
            for layer_id in range(layer_num):
                recorded_bytes.clear()
                events_recorded.clear()
                events_waited.clear()

                run_collective(
                    layer_id, lambda r, p, lid=layer_id: p.prefetch_kv_buffer(lid)
                )
                # Only prefix page 1 broadcast (1 page, not 2 active pages!).
                self.assertEqual(recorded_bytes, [row_bytes, expected_kv_bytes])
                self.assertEqual(len(events_recorded), world_size)
                for p in pools:
                    self.assertTrue(p.index_key_cache.pending_remote_broadcast)
                    self.assertEqual(
                        p.index_key_cache.pending_remote_layer_id, layer_id
                    )

                # Local write finalizes ONLY the Index-K event while latent KV
                # remains pending in parallel!
                g = torch.Generator().manual_seed(1200 + layer_id)
                p5 = torch.randint(0, 256, (row_bytes,), dtype=torch.uint8, generator=g)
                for p in pools:
                    write_buf = p.prepare_index_k_write_buffer(layer_id)
                    self.assertIsNotNone(write_buf)
                    self.assertFalse(p.index_key_cache.pending_remote_broadcast)
                    # Latent KV prefetch is still pending (overlaps with Indexer).
                    self.assertTrue(p.pending_remote_kv_broadcast)
                    write_buf[5] = p5
                self.assertEqual(len(events_waited), world_size)

                bufs = run_collective(
                    layer_id,
                    lambda r, p, lid=layer_id: p.get_broadcastable_index_k_with_scale_buffer(
                        lid
                    ),
                )
                # Still NO post-store broadcast!
                self.assertEqual(len(recorded_bytes), 2)
                for rank, buf in bufs.items():
                    self.assertTrue(torch.equal(buf[1], prefix_truth[layer_id]))
                    self.assertTrue(torch.equal(buf[5], p5))
                    self.assertTrue(torch.all(buf[0] == 0xAA))
        finally:
            for s in scopes:
                s.__exit__(None, None, None)

    def test_unscoped_prepare_write_buffer_invalidates_and_skips_non_owner(self):
        world_size, layer_num, num_pages = 2, 2, 4
        pools, _, _ = _build_in_process_layer_split_ranks(
            world_size=world_size,
            layer_num=layer_num,
            num_pool_pages=num_pages,
        )
        # Rank 0 owns layer 0, rank 1 does not.
        pools[0].index_key_cache.remote_layer_id = 0
        pools[1].index_key_cache.remote_layer_id = 0
        self.assertIsNotNone(pools[0].prepare_index_k_write_buffer(0))
        self.assertIsNone(pools[1].prepare_index_k_write_buffer(0))
        self.assertIsNone(pools[0].index_key_cache.remote_layer_id)
        self.assertIsNone(pools[1].index_key_cache.remote_layer_id)

    def test_fp4_indexer_store_index_k_cache_non_sharded_and_layer_split(self):
        from sglang.srt.layers.attention.dsa.dsa_fp4_indexer import Fp4Indexer

        indexer = Fp4Indexer.__new__(Fp4Indexer)
        key = torch.randn(4, _INDEX_HEAD_DIM)
        out_loc = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        fb = SimpleNamespace(out_cache_loc=out_loc)

        # Case 1: non-sharded pool (layer_shard_enabled=False) must NOT raise
        # TypeError on write_buf=None and must write to the owned buffer.
        plain_buf = torch.zeros((2, _PAGE_SIZE * 68), dtype=torch.uint8)
        plain_pool = SimpleNamespace(
            layer_shard_enabled=False,
            index_page_size=_PAGE_SIZE,
            get_index_k_with_scale_buffer=lambda layer_id: plain_buf,
        )
        recorded = []

        def fake_store_fp4(k, buf, loc, *, page_size, rne):
            recorded.append((k, buf, loc, page_size, rne))

        with (
            patch(
                "sglang.srt.layers.attention.dsa.dsa_indexer.get_token_to_kv_pool",
                return_value=plain_pool,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.dsa_fp4_indexer.store_fp4_index_k_cache",
                side_effect=fake_store_fp4,
            ),
        ):
            indexer._store_index_k_cache(fb, layer_id=0, key=key)
        self.assertEqual(len(recorded), 1)
        self.assertIs(recorded[0][1], plain_buf)

        # Case 2: LayerSplit pool in active-page scope after prefetch: both
        # owner and non-owner write directly into their respective buffers.
        pools, _, run_collective = _build_in_process_layer_split_ranks(
            world_size=2,
            layer_num=2,
            num_pool_pages=4,
            use_fp4_indexer=True,
        )
        req_to_token = torch.full((1, 128), -1, dtype=torch.int32)
        req_to_token[0, :_PAGE_SIZE] = torch.arange(
            2 * _PAGE_SIZE, 3 * _PAGE_SIZE, dtype=torch.int32
        )
        req_pool = SimpleNamespace(req_to_token=req_to_token)
        batch = _make_fake_extend_batch([0], [_PAGE_SIZE], [0])

        scopes = [layer_split_active_pages_scope(p, req_pool, batch) for p in pools]
        for s in scopes:
            s.__enter__()
        try:
            run_collective(0, lambda r, p: p.prefetch_kv_buffer(0))
            for rank, pool in enumerate(pools):
                recorded.clear()
                with (
                    patch(
                        "sglang.srt.layers.attention.dsa.dsa_indexer.get_token_to_kv_pool",
                        return_value=pool,
                    ),
                    patch(
                        "sglang.srt.layers.attention.dsa.dsa_fp4_indexer.store_fp4_index_k_cache",
                        side_effect=fake_store_fp4,
                    ),
                ):
                    indexer._store_index_k_cache(fb, layer_id=0, key=key)
                self.assertEqual(len(recorded), 1, f"rank={rank}")
                expected_buf = (
                    pool.index_key_cache._kernel_view(pool.index_key_cache.buffer[0])
                    if rank == 0
                    else pool.index_key_cache._kernel_view(
                        pool.index_key_cache.remote_buffer
                    )
                )
                self.assertEqual(
                    recorded[0][1].data_ptr(), expected_buf.data_ptr(), f"rank={rank}"
                )
        finally:
            for s in scopes:
                s.__exit__(None, None, None)

        # Case 3: LayerSplit unscoped -> owner writes, non-owner skips cleanly.
        for rank, pool in enumerate(pools):
            recorded.clear()
            with (
                patch(
                    "sglang.srt.layers.attention.dsa.dsa_indexer.get_token_to_kv_pool",
                    return_value=pool,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.dsa_fp4_indexer.store_fp4_index_k_cache",
                    side_effect=fake_store_fp4,
                ),
            ):
                indexer._store_index_k_cache(fb, layer_id=0, key=key)
            self.assertEqual(len(recorded), 1 if rank == 0 else 0)

    def test_maybe_prefetch_breakable_cuda_graph_capture_and_replay(self):
        from sglang.srt.layers.attention.dsa.utils import (
            maybe_prefetch_next_full_attention_kv,
        )
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
            use_breakable_capture_recorder,
        )
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
            enable_breakable_cuda_graph,
        )
        from sglang.srt.model_executor.runner_utils.forward_batch import (
            set_forward_batch,
        )

        class _MockRecorder:
            def __init__(self):
                self.segments_ended = 0
                self.segments_begun = 0
                self.eager_calls = []

            def end_current_segment(self):
                self.segments_ended += 1

            def begin_next_segment(self):
                self.segments_begun += 1

            def retain_for_replay(self, val):
                return val

            def register_eager_call(self, fn):
                self.eager_calls.append(fn)

        capture_batch = SimpleNamespace(
            tag="capture",
            attn_cp_metadata=object(),
            forward_mode=SimpleNamespace(is_context_parallel_extend=lambda: True),
        )
        live_batch = SimpleNamespace(
            tag="live",
            attn_cp_metadata=object(),
            forward_mode=SimpleNamespace(is_context_parallel_extend=lambda: True),
        )

        prefetched = []
        seen_batches = []
        sharded_pool = SimpleNamespace(
            layer_shard_enabled=True,
            prefetch_kv_buffer=lambda lid: prefetched.append(lid),
        )
        non_sharded_pool = SimpleNamespace(
            layer_shard_enabled=False,
            prefetch_kv_buffer=lambda lid: prefetched.append(lid),
        )

        def fake_dsa_use_prefill_cp(fb):
            seen_batches.append(fb.tag)
            return True

        # Non-sharded pool must NOT insert a BCG graph break at all.
        recorder = _MockRecorder()
        with (
            patch(
                "sglang.srt.layers.attention.dsa.utils.get_token_to_kv_pool",
                return_value=non_sharded_pool,
            ),
            enable_breakable_cuda_graph(),
            use_breakable_capture_recorder(recorder),
        ):
            maybe_prefetch_next_full_attention_kv(capture_batch, 7)
        self.assertEqual(recorder.eager_calls, [])
        self.assertEqual(prefetched, [])

        # Layer-sharded pool: capture registers an eager break without running
        # prefetch; replay resolves the live batch via get_forward_batch().
        recorder = _MockRecorder()
        with (
            patch(
                "sglang.srt.layers.attention.dsa.utils.get_token_to_kv_pool",
                return_value=sharded_pool,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.utils.dsa_use_prefill_cp",
                side_effect=fake_dsa_use_prefill_cp,
            ),
        ):
            with enable_breakable_cuda_graph():
                with use_breakable_capture_recorder(recorder):
                    maybe_prefetch_next_full_attention_kv(capture_batch, 7)
                # Nothing prefetched during capture!
                self.assertEqual(prefetched, [])
                self.assertEqual(len(recorder.eager_calls), 1)
                # Replay runs with live_batch, NOT capture_batch.
                with set_forward_batch(live_batch):
                    recorder.eager_calls[0]()
        self.assertEqual(prefetched, [7])
        self.assertEqual(seen_batches, ["live"])

        # Outside BCG, a capturing stream must skip prefetch cleanly.
        prefetched.clear()
        with (
            patch(
                "sglang.srt.layers.attention.dsa.utils.get_token_to_kv_pool",
                return_value=sharded_pool,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.utils.dsa_use_prefill_cp",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.utils._is_stream_capturing",
                return_value=True,
            ),
        ):
            maybe_prefetch_next_full_attention_kv(live_batch, 7)
        self.assertEqual(prefetched, [])

    def test_prefetch_kv_buffer_finalizes_stale_kv_before_new_index_prefetch(self):
        pools, _, run_collective = _build_in_process_layer_split_ranks(
            world_size=2,
            layer_num=2,
            num_pool_pages=4,
        )
        timelines = {r: [] for r in range(2)}

        def make_dev_mod(rank: int):
            log = timelines[rank]

            class _Event:
                def record(self, stream):
                    log.append(("event.record", stream.name))

            class _Stream:
                def __init__(self, name):
                    self.name = name

                def wait_stream(self, other):
                    log.append((f"{self.name}.wait_stream", other.name))

                def wait_event(self, ev):
                    log.append((f"{self.name}.wait_event",))

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            class _DevMod:
                Event = _Event

                def __init__(self):
                    self._cur = _Stream("main")

                def current_stream(self):
                    return self._cur

                def stream(self, s):
                    return s

            return _DevMod(), _Stream("kv_bcast")

        for rank, p in enumerate(pools):
            dev_mod, bcast_stream = make_dev_mod(rank)
            p.device_module = dev_mod
            p.kv_broadcast_stream = bcast_stream
            p.layer_broadcast_comm = object()

        req_to_token = torch.full((1, 128), -1, dtype=torch.int32)
        req_to_token[0, :_PAGE_SIZE] = torch.arange(0, _PAGE_SIZE, dtype=torch.int32)
        req_to_token[0, _PAGE_SIZE : 2 * _PAGE_SIZE] = torch.arange(
            _PAGE_SIZE, 2 * _PAGE_SIZE, dtype=torch.int32
        )
        req_pool = SimpleNamespace(req_to_token=req_to_token)
        batch = _make_fake_extend_batch([0], [2 * _PAGE_SIZE], [_PAGE_SIZE])

        scopes = [layer_split_active_pages_scope(p, req_pool, batch) for p in pools]
        for s in scopes:
            s.__enter__()
        try:
            run_collective(0, lambda r, p: p.prefetch_kv_buffer(0))
            # Leave layer 0 KV pending (only finalize Index-K), then prefetch layer 1.
            for p in pools:
                p.prepare_index_k_write_buffer(0)
            for log in timelines.values():
                log.clear()
            run_collective(1, lambda r, p: p.prefetch_kv_buffer(1))
            # On every rank, stale layer-0 KV wait_stream(kv_bcast) MUST happen
            # before layer-1 Index-K records its event on kv_bcast.
            for rank, log in timelines.items():
                first_wait = log.index(("main.wait_stream", "kv_bcast"))
                first_record = log.index(("event.record", "kv_bcast"))
                self.assertLess(
                    first_wait, first_record, f"rank={rank} timeline={log}"
                )
        finally:
            for s in scopes:
                s.__exit__(None, None, None)

    def test_index_page_size_mismatch_falls_back_safely(self):
        pools, recorded_bytes, run_collective = _build_in_process_layer_split_ranks(
            world_size=2,
            layer_num=2,
            num_pool_pages=4,
        )
        for p in pools:
            p.index_page_size = _PAGE_SIZE // 2
        req_to_token = torch.full((1, 128), -1, dtype=torch.int32)
        req_to_token[0, :_PAGE_SIZE] = torch.arange(0, _PAGE_SIZE, dtype=torch.int32)
        req_pool = SimpleNamespace(req_to_token=req_to_token)
        batch = _make_fake_extend_batch([0], [_PAGE_SIZE], [_PAGE_SIZE])

        scopes = [layer_split_active_pages_scope(p, req_pool, batch) for p in pools]
        for s in scopes:
            s.__enter__()
        try:
            recorded_bytes.clear()
            run_collective(0, lambda r, p: p.index_key_cache.prefetch_buffer(0))
            # Skipped narrowed index-K prefetch because page sizes mismatch.
            self.assertEqual(recorded_bytes, [])
            # Owner gets owned buffer; non-owner returns None and falls back to
            # full-buffer broadcast on read.
            self.assertIsNotNone(pools[0].prepare_index_k_write_buffer(0))
            self.assertIsNone(pools[1].prepare_index_k_write_buffer(0))
            full_bytes = pools[0].index_key_cache.remote_buffer.nbytes
            run_collective(
                0, lambda r, p: p.get_broadcastable_index_k_with_scale_buffer(0)
            )
            self.assertEqual(recorded_bytes, [full_bytes])
        finally:
            for s in scopes:
                s.__exit__(None, None, None)

    def test_lazy_active_pages_skips_unique_on_cold_and_prefetched_warm_paths(self):
        from sglang.srt.mem_cache import dsa_cache_layer_split as ls_mod

        pools, _, run_collective = _build_in_process_layer_split_ranks(
            world_size=2,
            layer_num=2,
            num_pool_pages=6,
        )
        req_to_token = torch.full((1, 128), -1, dtype=torch.int32)
        req_to_token[0, :_PAGE_SIZE] = torch.arange(
            1 * _PAGE_SIZE, 2 * _PAGE_SIZE, dtype=torch.int32
        )
        req_to_token[0, _PAGE_SIZE : 2 * _PAGE_SIZE] = torch.arange(
            3 * _PAGE_SIZE, 4 * _PAGE_SIZE, dtype=torch.int32
        )
        req_pool = SimpleNamespace(req_to_token=req_to_token)

        orig_unique = ls_mod._unique_physical_pages_with_runs
        non_empty_calls = []

        def spy_unique(slot_chunks, page_size, device, **kwargs):
            if slot_chunks:
                non_empty_calls.append(len(slot_chunks))
            return orig_unique(slot_chunks, page_size, device, **kwargs)

        # Cold chunk: 0 non-empty _unique_physical_pages_with_runs calls when prefetched!
        cold_batch = _make_fake_extend_batch([0], [_PAGE_SIZE], [0])
        with patch.object(
            ls_mod, "_unique_physical_pages_with_runs", side_effect=spy_unique
        ):
            scopes = [
                layer_split_active_pages_scope(p, req_pool, cold_batch) for p in pools
            ]
            for s in scopes:
                s.__enter__()
            try:
                run_collective(0, lambda r, p: p.prefetch_kv_buffer(0))
                for p in pools:
                    p.prepare_index_k_write_buffer(0)
                run_collective(
                    0, lambda r, p: p.get_broadcastable_index_k_with_scale_buffer(0)
                )
                run_collective(0, lambda r, p: p.get_key_buffer(0))
            finally:
                for s in scopes:
                    s.__exit__(None, None, None)
        self.assertEqual(non_empty_calls, [])

        # Warm chunk: only prefix_pages resolved on entry (1 per rank);
        # active_pages stays lazy unless an unprefetched fallback runs.
        warm_batch = _make_fake_extend_batch([0], [2 * _PAGE_SIZE], [_PAGE_SIZE])
        non_empty_calls.clear()
        with patch.object(
            ls_mod, "_unique_physical_pages_with_runs", side_effect=spy_unique
        ):
            scopes = [
                layer_split_active_pages_scope(p, req_pool, warm_batch) for p in pools
            ]
            for s in scopes:
                s.__enter__()
            try:
                self.assertEqual(len(non_empty_calls), 2)  # 1 prefix call per rank
                run_collective(0, lambda r, p: p.prefetch_kv_buffer(0))
                run_collective(
                    0, lambda r, p: p.get_broadcastable_index_k_with_scale_buffer(0)
                )
                run_collective(0, lambda r, p: p.get_key_buffer(0))
                # Still no active_pages resolution on prefetched layer 0.
                self.assertEqual(len(non_empty_calls), 2)
                # Unprefetched layer 1 read triggers lazy resolution once per rank.
                run_collective(
                    1, lambda r, p: p.get_broadcastable_index_k_with_scale_buffer(1)
                )
                self.assertEqual(len(non_empty_calls), 4)
                # Second unprefetched read reuses cached _active_page_ids.
                run_collective(1, lambda r, p: p.get_key_buffer(1))
                self.assertEqual(len(non_empty_calls), 4)
            finally:
                for s in scopes:
                    s.__exit__(None, None, None)

    def test_tiled_staging_caps_buffer_size_and_stays_byte_exact(self):
        world_size, layer_num, num_pages = 2, 2, 10
        pools, recorded_bytes, run_collective = _build_in_process_layer_split_ranks(
            world_size=world_size,
            layer_num=layer_num,
            num_pool_pages=num_pages,
        )
        for p in pools:
            p._max_staging_pages = 2

        # 5 distinct prefix pages -> 3 tiles (2 + 2 + 1).
        prefix_page_list = [1, 3, 4, 7, 8]
        req_to_token = torch.full((1, 6 * _PAGE_SIZE), -1, dtype=torch.int32)
        for idx, pid in enumerate(prefix_page_list):
            req_to_token[0, idx * _PAGE_SIZE : (idx + 1) * _PAGE_SIZE] = torch.arange(
                pid * _PAGE_SIZE, (pid + 1) * _PAGE_SIZE, dtype=torch.int32
            )
        req_pool = SimpleNamespace(req_to_token=req_to_token)
        batch = _make_fake_extend_batch(
            [0], [len(prefix_page_list) * _PAGE_SIZE], [len(prefix_page_list) * _PAGE_SIZE]
        )

        # Populate owner (rank 0) layer 0 KV and Index-K.
        idx_row_bytes = pools[0].index_key_cache.remote_buffer.shape[1]
        g = torch.Generator().manual_seed(2026)
        idx_truth = torch.randint(
            0, 256, (num_pages, idx_row_bytes), dtype=torch.uint8, generator=g
        )
        kv_truth = torch.randn(
            (num_pages, _PAGE_SIZE, 1, _KV_DIM), dtype=torch.bfloat16, generator=g
        )
        pools[0].index_key_cache.buffer[0][:num_pages].copy_(idx_truth)
        pools[0].kv_buffer[0][: num_pages * _PAGE_SIZE].copy_(
            kv_truth.view(-1, 1, _KV_DIM)
        )
        pools[1].index_key_cache.remote_buffer.fill_(0x55)
        pools[1].remote_kv_buffer.zero_()

        scopes = [layer_split_active_pages_scope(p, req_pool, batch) for p in pools]
        for s in scopes:
            s.__enter__()
        try:
            recorded_bytes.clear()
            run_collective(0, lambda r, p: p.prefetch_kv_buffer(0))
            idx_bufs = run_collective(
                0, lambda r, p: p.get_broadcastable_index_k_with_scale_buffer(0)
            )
            kv_bufs = run_collective(0, lambda r, p: p.get_key_buffer(0))

            # Staging buffers strictly capped at _max_staging_pages = 2!
            for p in pools:
                self.assertEqual(p.index_key_cache._index_staging_buf.shape[0], 2)
                self.assertEqual(p._kv_staging_buf.shape[0], 2)

            kv_page_bytes = _PAGE_SIZE * _KV_DIM * torch.bfloat16.itemsize
            self.assertEqual(
                recorded_bytes,
                [
                    2 * idx_row_bytes,
                    2 * idx_row_bytes,
                    1 * idx_row_bytes,
                    2 * kv_page_bytes,
                    2 * kv_page_bytes,
                    1 * kv_page_bytes,
                ],
            )
            for pid in prefix_page_list:
                self.assertTrue(torch.equal(idx_bufs[1][pid], idx_truth[pid]))
                self.assertTrue(
                    torch.equal(
                        kv_bufs[1][pid * _PAGE_SIZE : (pid + 1) * _PAGE_SIZE],
                        kv_truth[pid],
                    )
                )
            # Untouched page stays unpolluted.
            self.assertTrue(torch.all(idx_bufs[1][0] == 0x55))
        finally:
            for s in scopes:
                s.__exit__(None, None, None)

    def test_finalize_pending_broadcasts_joins_and_preserves_prefetched_layer(self):
        """finalize_pending_broadcasts joins kv_broadcast_stream before whole-grid
        collectives (e.g. MegaMoE) without discarding prefetched remote layer IDs."""
        from contextlib import nullcontext
        from unittest.mock import MagicMock

        from sglang.srt.layers.attention.dsa.utils import (
            maybe_finalize_layer_split_prefetch,
        )

        pools, recorded_bytes, run_collective = _build_in_process_layer_split_ranks(
            world_size=2,
            layer_num=2,
            num_pool_pages=6,
        )
        stream_waits = [0, 0]
        event_waits = [0, 0]

        for rank, pool in enumerate(pools):
            cur_stream = MagicMock()
            cur_stream.wait_stream.side_effect = (
                lambda _s, r=rank: stream_waits.__setitem__(r, stream_waits[r] + 1)
            )
            cur_stream.wait_event.side_effect = (
                lambda _e, r=rank: event_waits.__setitem__(r, event_waits[r] + 1)
            )
            bcast_stream = MagicMock()
            dev_mod = MagicMock()
            dev_mod.current_stream.return_value = cur_stream
            dev_mod.is_current_stream_capturing.return_value = False
            dev_mod.stream.side_effect = lambda _s: nullcontext()
            dev_mod.Event.side_effect = lambda: MagicMock()
            pool.device_module = dev_mod
            pool.kv_broadcast_stream = bcast_stream
            pool.layer_broadcast_comm = MagicMock()

        req_to_token = torch.arange(2 * _PAGE_SIZE, dtype=torch.int32).unsqueeze(0)
        req_pool = SimpleNamespace(req_to_token=req_to_token)
        batch = _make_fake_extend_batch([0], [2 * _PAGE_SIZE], [_PAGE_SIZE])

        scopes = [layer_split_active_pages_scope(p, req_pool, batch) for p in pools]
        for s in scopes:
            s.__enter__()
        try:
            recorded_bytes.clear()
            run_collective(0, lambda r, p: p.prefetch_kv_buffer(0))
            for p in pools:
                self.assertTrue(p.pending_remote_kv_broadcast)
                self.assertTrue(p.index_key_cache.pending_remote_broadcast)
            calls_after_prefetch = len(recorded_bytes)
            self.assertEqual(calls_after_prefetch, 2)  # 1 Index-K + 1 MLA-KV

            for p in pools:
                p.finalize_pending_broadcasts()
                self.assertFalse(p.pending_remote_kv_broadcast)
                self.assertFalse(p.index_key_cache.pending_remote_broadcast)
                self.assertEqual(p.remote_kv_layer_id, 0)
                self.assertEqual(p.index_key_cache.remote_layer_id, 0)
            self.assertEqual(stream_waits, [1, 1])
            self.assertEqual(event_waits, [1, 1])

            # Subsequent consumption by the DSA layer must reuse the finalized
            # remote buffers with zero additional broadcasts.
            run_collective(
                0, lambda r, p: p.get_broadcastable_index_k_with_scale_buffer(0)
            )
            run_collective(0, lambda r, p: p.get_key_buffer(0))
            self.assertEqual(len(recorded_bytes), calls_after_prefetch)

            # maybe_finalize_layer_split_prefetch helper invokes pool.finalize_pending_broadcasts.
            finalized = []
            fake_pool = SimpleNamespace(
                layer_shard_enabled=True,
                finalize_pending_broadcasts=lambda: finalized.append(True),
            )
            with (
                patch(
                    "sglang.srt.layers.attention.dsa.utils.get_token_to_kv_pool",
                    return_value=fake_pool,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.is_in_breakable_cuda_graph",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.dsa_use_prefill_cp",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils._is_stream_capturing",
                    return_value=False,
                ),
            ):
                maybe_finalize_layer_split_prefetch(batch)
            self.assertEqual(finalized, [True])
        finally:
            for s in scopes:
                s.__exit__(None, None, None)

    def test_zero_sm_dma_prefetch_coalescing_and_byte_exact_copy(self):
        """Verify zero-SM DMA prefetch coalesces contiguous page runs, copies
        byte-for-byte directly from owner buffers with zero NCCL broadcasts,
        skips owner work, and integrates with zero-SM utils hooks."""
        from contextlib import nullcontext
        from unittest.mock import MagicMock

        from sglang.srt.layers.attention.dsa.utils import (
            maybe_finalize_layer_split_prefetch,
            maybe_prefetch_next_full_attention_kv_zero_sm,
        )
        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            _coalesce_sorted_page_runs,
        )

        # 1) Page run coalescing
        self.assertEqual(
            _coalesce_sorted_page_runs(torch.empty((0,), dtype=torch.long)), []
        )
        self.assertEqual(
            _coalesce_sorted_page_runs(torch.tensor([3], dtype=torch.long)), [(3, 1)]
        )
        self.assertEqual(
            _coalesce_sorted_page_runs(
                torch.tensor([0, 1, 2, 5, 6, 9], dtype=torch.long)
            ),
            [(0, 3), (5, 2), (9, 1)],
        )

        # 2) Byte-exact CPU DMA simulation across 2 CP ranks x 2 layers
        pools, recorded_bytes, _ = _build_in_process_layer_split_ranks(
            world_size=2,
            layer_num=2,
            num_pool_pages=8,
        )
        dma_calls: list[tuple[int, int]] = []  # (rank, nbytes)
        kv_stride = _PAGE_SIZE * _KV_DIM * pools[0].remote_kv_buffer.element_size()
        idx_stride = (
            pools[0].index_key_cache.remote_buffer.stride(0)
            * pools[0].index_key_cache.remote_buffer.element_size()
        )
        for rank, pool in enumerate(pools):
            peer = pools[1 - rank]
            for lid in range(2):
                if not pool._is_layer_owned(lid):
                    pool._remote_kv_ptrs[lid] = int(peer.kv_buffer[lid].data_ptr())
                    pool._remote_idx_ptrs[lid] = int(
                        peer.index_key_cache.buffer[lid].data_ptr()
                    )
            pool._kv_page_stride_bytes = kv_stride
            pool._idx_page_stride_bytes = idx_stride
            pool.uses_zero_sm_prefetch = True

            def _cpu_dma(dst_ptr, src_ptr, nbytes, _stream, r=rank):
                ctypes.memmove(dst_ptr, src_ptr, nbytes)
                dma_calls.append((r, nbytes))

            pool._dma_memcpy_fn = _cpu_dma
            cur_stream = MagicMock()
            bcast_stream = MagicMock()
            dev_mod = MagicMock()
            dev_mod.current_stream.return_value = cur_stream
            dev_mod.is_current_stream_capturing.return_value = False
            dev_mod.stream.side_effect = lambda _s: nullcontext()
            dev_mod.Event.side_effect = lambda: MagicMock()
            pool.device_module = dev_mod
            pool.kv_broadcast_stream = bcast_stream

        # Populate owner (rank 0) layer 0 KV & Index-K pages [0, 1, 2, 5]
        torch.manual_seed(7)
        pools[0].kv_buffer[0].copy_(
            torch.randn_like(pools[0].kv_buffer[0])
        )
        pools[0].index_key_cache.buffer[0].copy_(
            torch.randint(
                0, 255, pools[0].index_key_cache.buffer[0].shape, dtype=torch.uint8
            )
        )
        pools[1].remote_kv_buffer.zero_()
        pools[1].index_key_cache.remote_buffer.zero_()

        # Build req_to_token referencing pages 0, 1, 2, 5 (prefix = 4 pages = 256 tokens)
        prefix_slots = torch.cat(
            [torch.arange(p * _PAGE_SIZE, (p + 1) * _PAGE_SIZE, dtype=torch.int32) for p in (0, 1, 2, 5)]
        )
        ext_slots = torch.arange(6 * _PAGE_SIZE, 7 * _PAGE_SIZE, dtype=torch.int32)
        req_to_token = torch.cat([prefix_slots, ext_slots]).unsqueeze(0)
        req_pool = SimpleNamespace(req_to_token=req_to_token)
        batch = _make_fake_extend_batch([0], [5 * _PAGE_SIZE], [4 * _PAGE_SIZE])

        scopes = [layer_split_active_pages_scope(p, req_pool, batch) for p in pools]
        for s in scopes:
            s.__enter__()
        try:
            recorded_bytes.clear()
            dma_calls.clear()
            for p in pools:
                p.prefetch_kv_buffer(0)

            # Owner (rank 0) does 0 DMA work; non-owner (rank 1) copies 2 runs x 2 buffers = 4 calls
            self.assertEqual(len(recorded_bytes), 0)  # zero NCCL broadcasts!
            self.assertEqual([r for r, _ in dma_calls], [1, 1, 1, 1])
            self.assertEqual(
                [nb for _, nb in dma_calls],
                [3 * idx_stride, 1 * idx_stride, 3 * kv_stride, 1 * kv_stride],
            )
            self.assertFalse(pools[0].pending_remote_kv_broadcast)
            self.assertTrue(pools[1].pending_remote_kv_broadcast)
            self.assertTrue(pools[1].index_key_cache.pending_remote_broadcast)

            for p in pools:
                p.finalize_pending_broadcasts()

            # Verify byte-exact match on pages 0, 1, 2, 5 and untouched page 4
            for pg in (0, 1, 2, 5):
                s0, s1 = pg * _PAGE_SIZE, (pg + 1) * _PAGE_SIZE
                self.assertTrue(
                    torch.equal(
                        pools[1].remote_kv_buffer[s0:s1],
                        pools[0].kv_buffer[0][s0:s1],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        pools[1].index_key_cache.remote_buffer[pg],
                        pools[0].index_key_cache.buffer[0][pg],
                    )
                )
            self.assertEqual(
                int(pools[1].index_key_cache.remote_buffer[4].sum().item()), 0
            )

            # 3) Verify utils hooks skip pre-collective finalize under zero-SM DMA
            #    and honor for_dsa_consume=True + zero-SM early prefetch.
            events: list[str] = []
            fake_pool = SimpleNamespace(
                layer_shard_enabled=True,
                uses_zero_sm_prefetch=True,
                prefetch_kv_buffer=lambda lid: events.append(f"prefetch:{lid}"),
                finalize_pending_broadcasts=lambda: events.append("finalize"),
            )
            with (
                patch(
                    "sglang.srt.layers.attention.dsa.utils.get_token_to_kv_pool",
                    return_value=fake_pool,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.is_in_breakable_cuda_graph",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.dsa_use_prefill_cp",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils._is_stream_capturing",
                    return_value=False,
                ),
            ):
                maybe_prefetch_next_full_attention_kv_zero_sm(batch, 7)
                maybe_finalize_layer_split_prefetch(batch)  # skipped under zero-SM!
                maybe_finalize_layer_split_prefetch(batch, for_dsa_consume=True)
            self.assertEqual(events, ["prefetch:7", "finalize"])
        finally:
            for s in scopes:
                s.__exit__(None, None, None)

    def test_zero_sm_dma_falls_back_to_broadcast_with_hicache_counter(self):
        from unittest.mock import MagicMock, patch

        from sglang.srt.layers.attention.dsa.utils import (
            maybe_finalize_layer_split_prefetch,
            maybe_prefetch_next_full_attention_kv_zero_sm,
        )
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        pools, recorded_bytes, run_collective = _build_in_process_layer_split_ranks(
            world_size=2,
            layer_num=2,
            num_pool_pages=8,
        )
        dma_calls: list[int] = []
        for rank, pool in enumerate(pools):
            peer = pools[1 - rank]
            for lid in range(2):
                if not pool._is_layer_owned(lid):
                    pool._remote_kv_ptrs[lid] = int(peer.kv_buffer[lid].data_ptr())
                    pool._remote_idx_ptrs[lid] = int(
                        peer.index_key_cache.buffer[lid].data_ptr()
                    )
            pool._kv_page_stride_bytes = (
                _PAGE_SIZE * _KV_DIM * pool.remote_kv_buffer.element_size()
            )
            pool._idx_page_stride_bytes = (
                pool.index_key_cache.remote_buffer.stride(0)
                * pool.index_key_cache.remote_buffer.element_size()
            )
            pool.uses_zero_sm_prefetch = True
            pool._dma_memcpy_fn = lambda _d, _s, n, _st: dma_calls.append(n)
            pool.kv_broadcast_stream = None

        torch.manual_seed(17)
        pools[0].kv_buffer[0].copy_(torch.randn_like(pools[0].kv_buffer[0]))
        pools[0].index_key_cache.buffer[0].copy_(
            torch.randint(
                0, 255, pools[0].index_key_cache.buffer[0].shape, dtype=torch.uint8
            )
        )
        pools[1].remote_kv_buffer.zero_()
        pools[1].index_key_cache.remote_buffer.zero_()

        prefix_slots = torch.arange(1 * _PAGE_SIZE, 2 * _PAGE_SIZE, dtype=torch.int32)
        ext_slots = torch.arange(2 * _PAGE_SIZE, 3 * _PAGE_SIZE, dtype=torch.int32)
        req_to_token = torch.cat([prefix_slots, ext_slots]).unsqueeze(0)
        req_pool = SimpleNamespace(req_to_token=req_to_token)
        batch = _make_fake_extend_batch([0], [2 * _PAGE_SIZE], [1 * _PAGE_SIZE])

        counter = MagicMock()
        scopes = [layer_split_active_pages_scope(p, req_pool, batch) for p in pools]
        for s in scopes:
            s.__enter__()
        try:
            recorded_bytes.clear()
            dma_calls.clear()
            # 1) Passing a HiCache layer_transfer_counter must bypass peer DMA
            #    and fall back to owner-initiated broadcast.
            run_collective(
                0,
                lambda _r, p: p.prefetch_kv_buffer(
                    0, layer_transfer_counter=counter, layer_transfer_idx=3
                ),
            )
            self.assertEqual(dma_calls, [])
            self.assertEqual(len(recorded_bytes), 2)
            counter.wait_until.assert_any_call(3)
            self.assertTrue(
                torch.equal(
                    pools[1].remote_kv_buffer[_PAGE_SIZE : 2 * _PAGE_SIZE],
                    pools[0].kv_buffer[0][_PAGE_SIZE : 2 * _PAGE_SIZE],
                )
            )

            # 2) HybridLinearKVPool disables uses_zero_sm_prefetch and
            #    forwards its counter + stage-local layer index on prefetch.
            forwarded: list[tuple] = []
            hybrid_stub = SimpleNamespace(
                start_layer=47,
                layer_transfer_counter=counter,
                full_kv_pool=SimpleNamespace(
                    uses_zero_sm_prefetch=True,
                    prefetch_kv_buffer=lambda lid, layer_transfer_counter=None, layer_transfer_idx=None: forwarded.append(
                        (lid, layer_transfer_counter, layer_transfer_idx)
                    ),
                ),
                _transfer_full_attention_id=lambda lid: lid - 47,
            )
            self.assertFalse(
                HybridLinearKVPool.uses_zero_sm_prefetch.fget(hybrid_stub)
            )
            HybridLinearKVPool.prefetch_kv_buffer(hybrid_stub, 51)
            self.assertEqual(forwarded, [(4, counter, 4)])

            # 3) dsa.utils hooks switch back to pre-collective finalize schedule
            #    when layer_transfer_counter is active on the pool.
            events: list[str] = []
            fake_pool = SimpleNamespace(
                layer_shard_enabled=True,
                uses_zero_sm_prefetch=True,
                layer_transfer_counter=counter,
                prefetch_kv_buffer=lambda lid: events.append(f"prefetch:{lid}"),
                finalize_pending_broadcasts=lambda: events.append("finalize"),
            )
            with (
                patch(
                    "sglang.srt.layers.attention.dsa.utils.get_token_to_kv_pool",
                    return_value=fake_pool,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.is_in_breakable_cuda_graph",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.dsa_use_prefill_cp",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils._is_stream_capturing",
                    return_value=False,
                ),
            ):
                maybe_prefetch_next_full_attention_kv_zero_sm(batch, 7)
                maybe_finalize_layer_split_prefetch(batch)  # MUST run under NCCL fallback!
                maybe_finalize_layer_split_prefetch(batch, for_dsa_consume=True)
            self.assertEqual(events, ["finalize"])

            # 4) Under Breakable CUDA Graph, capture runs BEFORE HiCache/FlexKV
            #    calls `register_layer_transfer_counter()`. Verify that
            #    `maybe_finalize_layer_split_prefetch(batch)` still emits the
            #    pre-collective eager break when `layer_transfer_counter=None`
            #    during capture, and that once `layer_transfer_counter` is set
            #    before replay, the captured break finalizes `kv_broadcast_stream`.
            bcg_breaks: list[bool] = []
            bcg_pool = SimpleNamespace(
                layer_shard_enabled=True,
                uses_zero_sm_prefetch=True,
                layer_transfer_counter=None,
                finalize_pending_broadcasts=lambda: events.append("bcg_finalize"),
            )
            with (
                patch(
                    "sglang.srt.layers.attention.dsa.utils.get_token_to_kv_pool",
                    return_value=bcg_pool,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.is_in_breakable_cuda_graph",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils._eager_finalize_layer_split_prefetch",
                    side_effect=lambda for_dsa_consume=False: bcg_breaks.append(
                        for_dsa_consume
                    ),
                ),
            ):
                maybe_finalize_layer_split_prefetch(batch, for_dsa_consume=False)
                maybe_finalize_layer_split_prefetch(batch, for_dsa_consume=True)
            self.assertEqual(bcg_breaks, [False, True])

            # Simulate runtime replay after `register_layer_transfer_counter()`.
            from sglang.srt.layers.attention.dsa.utils import (
                _eager_finalize_layer_split_prefetch,
            )

            events.clear()
            bcg_pool.layer_transfer_counter = counter
            with (
                patch(
                    "sglang.srt.layers.attention.dsa.utils.get_token_to_kv_pool",
                    return_value=bcg_pool,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.get_forward_batch",
                    return_value=batch,
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.dsa_use_prefill_cp",
                    return_value=True,
                ),
            ):
                _eager_finalize_layer_split_prefetch(False)
                _eager_finalize_layer_split_prefetch(True)
            self.assertEqual(events, ["bcg_finalize"])
        finally:
            for s in scopes:
                s.__exit__(None, None, None)

    def test_layer_sharded_kernel_page_first_all_layer_backup(self):
        """Layer-sharded MLA and DSA host pools under io_backend='kernel' +
        layout='page_first' must take the all-layer write-back path using the
        exact owned-layer count (e.g. 2 owned layers inside a 3-layer padded
        host buffer on the last CP rank) rather than looping per-layer."""
        from unittest.mock import MagicMock, patch

        from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

        # 1) MLATokenToKVPoolHost: 2 owned layers inside a 3-layer host buffer.
        mla_calls = []
        dev_ptrs = torch.tensor([111, 222], dtype=torch.uint64)
        mla_stub = SimpleNamespace(
            _is_dummy=False,
            dcp_size=1,
            dcp_rank=0,
            _layer_shard_enabled=True,
            layout="page_first",
            layer_num=3,
            token_stride_size=576,
            layout_dim=576 * 3,
            device_data_ptrs=dev_ptrs,
            device_kv_buffers=(),
            can_use_write_back_jit=False,
            can_use_jit=True,
            device_rows_packed=True,
            kv_buffer="host_kv",
            page_size=64,
            _require_packed_device_rows=lambda _name: None,
            _backup_from_device_per_layer=MagicMock(
                side_effect=AssertionError("must not call per-layer backup")
            ),
        )
        with patch(
            "sglang.srt.mem_cache.pool_host.mla.transfer_kv_all_layer_mla_lf_pf",
            side_effect=lambda **kw: mla_calls.append(kw),
        ):
            MLATokenToKVPoolHost.backup_from_device_all_layer(
                mla_stub, None, "host_idx", "dev_idx", "kernel"
            )
        self.assertEqual(len(mla_calls), 1)
        self.assertEqual(mla_calls[0]["num_layers"], 2)
        self.assertEqual(mla_calls[0]["dst_layout_dim"], 576 * 3)

        # 2) DSAIndexerPoolHost: GPU-index all-layer lf_pf write-back.
        dsa_calls = []
        dsa_ptrs = torch.tensor([333, 444], dtype=torch.uint64)
        dsa_stub = SimpleNamespace(
            _is_dummy=False,
            _layer_sharded=True,
            _is_device_layer_sharded=lambda _dp: True,
            layout="page_first",
            layer_num=2,
            indexer_page_stride_size=8448,
            indexer_layout_dim=8448 * 2,
            can_use_write_back_jit=False,
            index_k_device_ptrs=dsa_ptrs,
            index_k_with_scale_buffer="dsa_host",
            _get_indexer_page_indices=lambda h, d: (h, d),
            _backup_from_device_per_layer=MagicMock(
                side_effect=AssertionError("must not call per-layer backup")
            ),
        )
        with patch(
            "sglang.srt.mem_cache.pool_host.dsa.transfer_kv_all_layer_mla_lf_pf",
            side_effect=lambda **kw: dsa_calls.append(kw),
        ):
            DSAIndexerPoolHost.backup_from_device_all_layer(
                dsa_stub, None, torch.tensor([0]), torch.tensor([1]), "kernel"
            )
        self.assertEqual(len(dsa_calls), 1)
        self.assertEqual(dsa_calls[0]["num_layers"], 2)
        self.assertEqual(dsa_calls[0]["item_size"], 8448)
        self.assertEqual(dsa_calls[0]["dst_layout_dim"], 8448 * 2)

    def test_layer_sharded_direct_page_first_direct_all_layer_backup(self):
        """Layer-sharded MLA and DSA host pools under io_backend='direct' +
        layout='page_first_direct' must take the all-layer write-back path using
        only the owned device buffers rather than looping per-layer."""
        from unittest.mock import MagicMock, patch

        from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

        # 1) MLATokenToKVPoolHost: 2 owned layers inside a 3-layer padded host buffer.
        mla_calls = []
        dev_bufs = ("dev_l0", "dev_l1")
        mla_stub = SimpleNamespace(
            _is_dummy=False,
            dcp_size=1,
            dcp_rank=0,
            _layer_shard_enabled=True,
            layout="page_first_direct",
            layer_num=3,
            target_layer_num=3,
            _target_layer_indices=(9, 10),
            _device_layer_num=11,
            _draft_layer_num=0,
            _host_layer_by_controller={9: 0, 10: 1},
            device_data_ptrs=None,
            device_kv_buffers=dev_bufs,
            kv_buffer="host_kv",
            page_size=64,
            _require_packed_device_rows=lambda _name: None,
            _backup_from_device_per_layer=MagicMock(
                side_effect=AssertionError("must not call per-layer backup")
            ),
        )
        with patch(
            "sglang.srt.mem_cache.pool_host.mla.transfer_kv_all_layer_direct_lf_pf",
            side_effect=lambda **kw: mla_calls.append(kw),
        ):
            MLATokenToKVPoolHost.backup_from_device_all_layer(
                mla_stub, None, "host_idx", "dev_idx", "direct"
            )
        self.assertEqual(len(mla_calls), 1)
        self.assertEqual(mla_calls[0]["src_ptrs"], dev_bufs)
        self.assertEqual(mla_calls[0]["dst_ptrs"], ["host_kv"])
        self.assertEqual(mla_calls[0]["page_size"], 64)

        # 2) DSAIndexerPoolHost: 2 owned layers under direct + page_first_direct.
        dsa_calls = []
        dsa_bufs = ["dsa_l0", "dsa_l1"]
        dsa_stub = SimpleNamespace(
            _is_dummy=False,
            _layer_sharded=True,
            _is_device_layer_sharded=lambda _dp: True,
            layout="page_first_direct",
            layer_num=2,
            _device_to_host_layer={9: 0, 10: 1},
            _owned_device_layer_ids=lambda _dp: [9, 10],
            _draft_device_layer_ids=[],
            _host_layer_index=lambda lid, _dp=None: {9: 0, 10: 1}[lid],
            _draft_host_layer=lambda lid: lid,
            packed_device_index_buffers=dsa_bufs,
            index_k_with_scale_buffer="dsa_host",
            _get_indexer_page_indices=lambda h, d: (h, d),
            _backup_from_device_per_layer=MagicMock(
                side_effect=AssertionError("must not call per-layer backup")
            ),
        )
        with patch(
            "sglang.srt.mem_cache.pool_host.dsa.transfer_kv_all_layer_direct_lf_pf",
            side_effect=lambda **kw: dsa_calls.append(kw),
        ):
            DSAIndexerPoolHost.backup_from_device_all_layer(
                dsa_stub, None, torch.tensor([0]), torch.tensor([1]), "direct"
            )
        self.assertEqual(len(dsa_calls), 1)
        self.assertEqual(dsa_calls[0]["src_ptrs"], dsa_bufs)
        self.assertEqual(dsa_calls[0]["dst_ptrs"], ["dsa_host"])
        self.assertEqual(dsa_calls[0]["page_size"], 1)

    def test_layer_sharded_all_layer_backup_guards_mtp_draft_and_non_contiguous(self):
        """All-layer LF->PF backup must not fire when MTP draft leaves a padding
        gap on an asymmetric LayerSplit rank, when host layer IDs are
        non-contiguous, or when a rank owns zero layers."""
        from unittest.mock import MagicMock, patch

        from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

        # 1) MLA: 2 owned target layers in 3-layer padded host buffer + 1 MTP draft
        #    at host slot 3 -> [0, 1, 3] has a gap at host slot 2.
        for io_backend, layout, patch_target in (
            (
                "direct",
                "page_first_direct",
                "sglang.srt.mem_cache.pool_host.mla.transfer_kv_all_layer_direct_lf_pf",
            ),
            (
                "kernel",
                "page_first",
                "sglang.srt.mem_cache.pool_host.mla.transfer_kv_all_layer_mla_lf_pf",
            ),
        ):
            per_layer_calls = []
            mla_mtp_stub = SimpleNamespace(
                _is_dummy=False,
                dcp_size=1,
                dcp_rank=0,
                _layer_shard_enabled=True,
                layout=layout,
                layer_num=4,
                target_layer_num=3,
                _target_layer_indices=(9, 10),
                _device_layer_num=11,
                _draft_layer_num=1,
                _host_layer_by_controller={9: 0, 10: 1, 11: 3},
                device_data_ptrs=torch.tensor([1, 2, 3], dtype=torch.uint64),
                device_kv_buffers=("t0", "t1", "d0"),
                can_use_write_back_jit=False,
                can_use_jit=False,
                device_rows_packed=True,
                kv_buffer="host_kv",
                page_size=64,
                token_stride_size=576,
                layout_dim=576 * 4,
                _require_packed_device_rows=lambda _name: None,
                _backup_from_device_per_layer=lambda h, d, lid, io, is_draft=False: per_layer_calls.append(
                    (lid, is_draft)
                ),
            )
            with patch(
                patch_target,
                side_effect=AssertionError("must not call all-layer backup"),
            ):
                MLATokenToKVPoolHost.backup_from_device_all_layer(
                    mla_mtp_stub, None, "host_idx", "dev_idx", io_backend
                )
            self.assertEqual(per_layer_calls, [(9, False), (10, False), (11, True)])

        # 2) MLA: non-contiguous host layer mapping -> falls back to per-layer.
        non_contig_calls = []
        mla_non_contig = SimpleNamespace(
            _is_dummy=False,
            dcp_size=1,
            dcp_rank=0,
            _layer_shard_enabled=True,
            layout="page_first_direct",
            layer_num=3,
            target_layer_num=3,
            _target_layer_indices=(0, 2),
            _device_layer_num=4,
            _draft_layer_num=0,
            _host_layer_by_controller={0: 0, 2: 2},
            device_data_ptrs=None,
            device_kv_buffers=("t0", "t2"),
            kv_buffer="host_kv",
            page_size=64,
            _require_packed_device_rows=lambda _name: None,
            _backup_from_device_per_layer=lambda h, d, lid, io, is_draft=False: non_contig_calls.append(
                lid
            ),
        )
        with patch(
            "sglang.srt.mem_cache.pool_host.mla.transfer_kv_all_layer_direct_lf_pf",
            side_effect=AssertionError("must not call all-layer backup"),
        ):
            MLATokenToKVPoolHost.backup_from_device_all_layer(
                mla_non_contig, None, "host_idx", "dev_idx", "direct"
            )
        self.assertEqual(non_contig_calls, [0, 2])

        # 3) MLA: zero owned layers -> safe no-op, never calls C++ transfer.
        mla_empty = SimpleNamespace(
            _is_dummy=False,
            dcp_size=1,
            dcp_rank=0,
            _layer_shard_enabled=True,
            layout="page_first_direct",
            layer_num=3,
            target_layer_num=3,
            _target_layer_indices=(),
            _device_layer_num=4,
            _draft_layer_num=0,
            _host_layer_by_controller={},
            device_data_ptrs=torch.empty(0, dtype=torch.uint64),
            device_kv_buffers=(),
            kv_buffer="host_kv",
            page_size=64,
            _backup_from_device_per_layer=MagicMock(
                side_effect=AssertionError("must not call per-layer backup")
            ),
        )
        with patch(
            "sglang.srt.mem_cache.pool_host.mla.transfer_kv_all_layer_direct_lf_pf",
            side_effect=AssertionError("must not call all-layer backup"),
        ):
            MLATokenToKVPoolHost.backup_from_device_all_layer(
                mla_empty, None, "host_idx", "dev_idx", "direct"
            )

        # 4) DSA: non-contiguous host layers (e.g. [0, 2]) and empty buffers.
        dsa_per_layer = []
        dsa_non_contig = SimpleNamespace(
            _is_dummy=False,
            _layer_sharded=True,
            _is_device_layer_sharded=lambda _dp: True,
            layout="page_first_direct",
            layer_num=3,
            _device_to_host_layer={0: 0, 2: 2},
            _owned_device_layer_ids=lambda _dp: [0, 2],
            _draft_device_layer_ids=[],
            _host_layer_index=lambda lid, _dp=None: {0: 0, 2: 2}[lid],
            _draft_host_layer=lambda lid: lid,
            packed_device_index_buffers=["b0", "b2"],
            index_k_device_ptrs=torch.tensor([1, 2], dtype=torch.uint64),
            index_k_with_scale_buffer="dsa_host",
            _get_indexer_page_indices=lambda h, d: (h, d),
            _backup_from_device_per_layer=lambda dp, h, d, lid, io, is_draft=False: dsa_per_layer.append(
                lid
            ),
        )
        with patch(
            "sglang.srt.mem_cache.pool_host.dsa.transfer_kv_all_layer_direct_lf_pf",
            side_effect=AssertionError("must not call all-layer backup"),
        ):
            DSAIndexerPoolHost.backup_from_device_all_layer(
                dsa_non_contig, None, torch.tensor([0]), torch.tensor([1]), "direct"
            )
        self.assertEqual(dsa_per_layer, [0, 2])

        dsa_empty = SimpleNamespace(
            _is_dummy=False,
            _layer_sharded=True,
            _is_device_layer_sharded=lambda _dp: True,
            layout="page_first_direct",
            layer_num=0,
            _device_to_host_layer={},
            _owned_device_layer_ids=lambda _dp: [],
            _draft_device_layer_ids=[],
            packed_device_index_buffers=[],
            index_k_device_ptrs=torch.empty(0, dtype=torch.uint64),
            index_k_with_scale_buffer="dsa_host",
            _backup_from_device_per_layer=MagicMock(
                side_effect=AssertionError("must not call per-layer backup")
            ),
        )
        with patch(
            "sglang.srt.mem_cache.pool_host.dsa.transfer_kv_all_layer_direct_lf_pf",
            side_effect=AssertionError("must not call all-layer backup"),
        ):
            DSAIndexerPoolHost.backup_from_device_all_layer(
                dsa_empty, None, torch.tensor([0]), torch.tensor([1]), "direct"
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_layer_sharded_direct_page_first_direct_cuda_non_null_stream_roundtrip(
        self,
    ):
        """Real CUDA round-trip on a non-null torch.cuda.Stream() for
        LayerSplit MLA (2 owned layers in 3-layer padded host buffer) and DSA
        Indexer under direct + page_first_direct."""
        from sglang.srt.mem_cache.device_pool_info import (
            IndexKeyBufferInfo,
            IndexKeyLayout,
            MLABufferInfo,
        )
        from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

        device = torch.device("cuda:0")
        page_size = 64
        num_pages = 8
        num_tokens = num_pages * page_size
        kv_lora_rank, qk_rope_head_dim = 512, 64
        kv_cache_dim = kv_lora_rank + qk_rope_head_dim

        # 1) MLA: 2 owned layers (9, 10) inside a 3-layer padded host buffer.
        mla_dev_bufs = tuple(
            torch.randint(
                0,
                255,
                (num_tokens, 1, kv_cache_dim),
                dtype=torch.uint8,
                device=device,
            )
            for _ in range(2)
        )
        mla_expected = [b.clone() for b in mla_dev_bufs]
        mla_info = MLABufferInfo(
            buffers=mla_dev_bufs,
            data_ptrs=torch.tensor(
                [b.data_ptr() for b in mla_dev_bufs], dtype=torch.uint64, device=device
            ),
            layer_indices=(9, 10),
            device_layer_num=11,
            page_size=page_size,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            kv_cache_dim=kv_cache_dim,
            dtype=torch.uint8,
            device=device,
        )
        mla_host = MLATokenToKVPoolHost(
            mla_info,
            host_to_device_ratio=1.0,
            host_size=0,
            page_size=page_size,
            layout="page_first_direct",
            pin_memory=True,
            device_capacity_tokens=num_tokens,
            start_layer=0,
            end_layer=11,
            target_layer_num=3,
            layer_shard_enabled=True,
            host_token_capacity=num_tokens,
        )
        mla_host.kv_buffer.zero_()

        # 2) DSA Indexer: 2 owned layers (9, 10), page_size=64, FP8+scale (8448 B/page).
        dsa_page_bytes = IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES.page_bytes(page_size)
        dsa_dev_bufs = tuple(
            torch.randint(
                0, 255, (num_pages, dsa_page_bytes), dtype=torch.uint8, device=device
            )
            for _ in range(2)
        )
        dsa_expected = [b.clone() for b in dsa_dev_bufs]
        dsa_info = IndexKeyBufferInfo(
            page_size=page_size,
            buffers=dsa_dev_bufs,
            compress_ratio=1,
            key_layout=IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES,
        )
        dsa_host = DSAIndexerPoolHost(
            dsa_info,
            layer_mapping={9: 0, 10: 1},
            target_device_layer_num=11,
            num_host_pages=num_pages,
            transfer_page_size=page_size,
            layout="page_first_direct",
            buffer_device="cuda:0",
            dtype=torch.uint8,
            layer_sharded=True,
            pin_memory=True,
        )

        # Page-aligned token indices for pages 2 and 5 -> host pages 1 and 4.
        dev_indices = torch.cat(
            [
                torch.arange(2 * page_size, 3 * page_size, dtype=torch.int64),
                torch.arange(5 * page_size, 6 * page_size, dtype=torch.int64),
            ]
        )
        host_indices = torch.cat(
            [
                torch.arange(1 * page_size, 2 * page_size, dtype=torch.int64),
                torch.arange(4 * page_size, 5 * page_size, dtype=torch.int64),
            ]
        )

        # Must run on a non-null stream on CUDA 13 (matches production L2TransferEngine).
        stream = torch.cuda.Stream(device=device)
        try:
            with torch.cuda.stream(stream):
                mla_host.backup_from_device_all_layer(
                    None, host_indices, dev_indices, "direct"
                )
                dsa_host.backup_from_device_all_layer(
                    None, host_indices, dev_indices, "direct"
                )
            stream.synchronize()

            for buf in mla_dev_bufs:
                buf.zero_()
            for buf in dsa_dev_bufs:
                buf.zero_()
            torch.cuda.synchronize(device)

            with torch.cuda.stream(stream):
                for lid in (9, 10):
                    mla_host.load_to_device_per_layer(
                        None, host_indices, dev_indices, lid, "direct"
                    )
                    dsa_host.load_to_device_per_layer(
                        None, host_indices, dev_indices, lid, "direct"
                    )
            stream.synchronize()

            for idx in range(2):
                self.assertTrue(
                    torch.equal(mla_dev_bufs[idx][dev_indices], mla_expected[idx][dev_indices])
                )
                self.assertTrue(
                    torch.equal(
                        dsa_dev_bufs[idx][torch.tensor([2, 5])],
                        dsa_expected[idx][torch.tensor([2, 5])],
                    )
                )
            # Padded 3rd host layer slot must remain untouched.
            self.assertTrue(torch.all(mla_host.kv_buffer[:, 2] == 0))
        finally:
            mla_host.destroy()
            dsa_host.destroy()


class TestLayerSplitPagePlanNoSync(CustomTestCase):
    def test_coalesce_sorted_page_runs_np_matches_reference(self):
        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            _coalesce_sorted_page_runs,
            _coalesce_sorted_page_runs_np,
        )

        cases = [
            [],
            [7],
            [1, 2, 3, 4],
            [0, 2, 3, 4, 9, 11, 12],
            [5, 10, 20],
        ]
        for vals in cases:
            arr = np.asarray(vals, dtype=np.int64)
            t = torch.tensor(vals, dtype=torch.long)
            self.assertEqual(
                _coalesce_sorted_page_runs_np(arr),
                _coalesce_sorted_page_runs(t),
            )

    def test_cuda_plan_stream_does_not_stall_behind_forward_stream(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for stream isolation test")
        import time

        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            _extract_layer_split_page_plan_impl,
        )
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

        device = torch.device("cuda:0")
        page_size = 64
        req_pool = ReqToTokenPool(
            size=4,
            max_context_len=1024,
            device=str(device),
            enable_memory_saver=False,
        )
        req_pool.enable_write_event_tracking()

        # Write req_to_token on schedule_stream (matching scheduler.py).
        schedule_stream = torch.cuda.Stream(device=device)
        forward_stream = torch.cuda.Stream(device=device)
        plan_stream = torch.cuda.Stream(device=device)
        plan_done_event = torch.cuda.Event()

        slots = torch.cat(
            [
                torch.arange(3 * page_size, 4 * page_size, dtype=torch.int32, device=device),
                torch.arange(4 * page_size, 5 * page_size, dtype=torch.int32, device=device),
                torch.arange(9 * page_size, 10 * page_size, dtype=torch.int32, device=device),
            ]
        )
        with torch.cuda.stream(schedule_stream):
            req_pool.write((1, slice(0, 192)), slots)
        schedule_stream.synchronize()

        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True, is_idle=lambda: False),
            req_pool_indices=torch.tensor([1], dtype=torch.int32, device=device),
            req_pool_indices_cpu=torch.tensor([1], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([256], dtype=torch.int32),
            extend_prefix_lens_cpu=[192],
        )

        # Pre-allocate pinned host + GPU scratch buffers (matching pool __init__)
        # and warm up once so no first-use cudaMalloc/cudaHostAlloc runs during timing.
        pinned_buf = torch.empty(1024, dtype=torch.int32, pin_memory=True)
        gpu_scratch = torch.empty(1024, dtype=torch.int32, device=device)
        get_pinned = lambda n, dt: pinned_buf[:n]
        get_gpu_scratch = lambda n, dt: gpu_scratch[:n]

        _extract_layer_split_page_plan_impl(
            req_pool.req_to_token,
            batch,
            page_size=page_size,
            device=device,
            write_event=req_pool._write_event,
            plan_stream=plan_stream,
            plan_done_event=plan_done_event,
            get_pinned_fn=get_pinned,
            get_gpu_scratch_fn=get_gpu_scratch,
            prefer_cpu_tensor=True,
        )

        # Stall forward_stream with a ~60ms GPU sleep; plan_stream must NOT wait for it.
        with torch.cuda.stream(forward_stream):
            torch.cuda._sleep(int(12e7))
            t0 = time.perf_counter()
            prefix_pages, active_resolver, prefix_runs = (
                _extract_layer_split_page_plan_impl(
                    req_pool.req_to_token,
                    batch,
                    page_size=page_size,
                    device=device,
                    write_event=req_pool._write_event,
                    plan_stream=plan_stream,
                    plan_done_event=plan_done_event,
                    get_pinned_fn=get_pinned,
                    get_gpu_scratch_fn=get_gpu_scratch,
                    prefer_cpu_tensor=True,
                )
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        forward_stream.synchronize()

        self.assertEqual(prefix_pages.tolist(), [3, 4, 9])
        self.assertEqual(prefix_runs, [(3, 2), (9, 1)])
        self.assertEqual(prefix_pages.device.type, "cpu")
        self.assertIsNotNone(active_resolver)
        # Must complete far faster than the ~60ms sleep on forward_stream.
        self.assertLess(elapsed_ms, 10.0)


class TestHiCacheLayerSplitDmaAndOverlap(CustomTestCase):
    def test_direct_dma_gating_and_fragmentation_switch(self):
        from unittest.mock import MagicMock, patch

        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa.utils import (
            _eager_finalize_layer_split_prefetch,
            _pool_uses_zero_sm_prefetch,
            maybe_finalize_layer_split_prefetch,
            maybe_prefetch_next_full_attention_kv_zero_sm,
        )
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        pools, _, _ = _build_in_process_layer_split_ranks(
            world_size=2,
            layer_num=2,
            num_pool_pages=16,
            use_fp4_indexer=True,
        )
        p0 = pools[0]
        p0._direct_dma_ready = True
        p0.uses_zero_sm_prefetch = True

        # 1) Native LayerDoneCounter allows direct DMA only when no H2D load is
        #    active (consumer_index < 0); active load-back (consumer_index >= 0)
        #    or non-native counters (External Linker / FlexKV) defer to NCCL.
        from sglang.srt.managers.cache_controller import LayerDoneCounter

        counter = MagicMock(spec=LayerDoneCounter)
        counter.consumer_index = -1
        external_counter = SimpleNamespace(wait_until=MagicMock())
        self.assertTrue(p0._can_use_dma_prefetch(counter))
        counter.consumer_index = 0
        self.assertFalse(p0._can_use_dma_prefetch(counter))
        self.assertFalse(p0._can_use_dma_prefetch(external_counter))

        # 2) Fragmentation threshold switches direct DMA <-> async NCCL.
        low_frag_runs = [(0, 4), (10, 2)]  # 2 runs
        high_frag_runs = [(i * 2, 1) for i in range(10)]  # 10 runs
        with envs.SGLANG_DSA_LAYER_SPLIT_DMA_DIRECT_MAX_RUNS.override(4):
            self.assertTrue(p0._should_use_direct_dma(low_frag_runs))
            self.assertFalse(p0._should_use_direct_dma(high_frag_runs))
        with envs.SGLANG_DSA_LAYER_SPLIT_DMA_DIRECT_MAX_RUNS.override(0):
            self.assertFalse(p0._should_use_direct_dma(low_frag_runs))

        # 3) HybridLinearKVPool delegates parent counter flag and gates non-native counters.
        parent_flags: list[tuple[bool, bool]] = []
        hybrid_stub = SimpleNamespace(
            layer_shard_enabled=True,
            layer_transfer_counter=None,
            full_kv_pool=SimpleNamespace(
                uses_zero_sm_prefetch=True,
                register_layer_transfer_counter=lambda _c: None,
                set_parent_has_layer_transfer_counter=lambda flag, is_native=True: parent_flags.append(
                    (flag, is_native)
                ),
            ),
        )
        HybridLinearKVPool.register_layer_transfer_counter(hybrid_stub, counter)
        self.assertEqual(parent_flags, [(True, True)])
        self.assertTrue(HybridLinearKVPool.uses_zero_sm_prefetch.fget(hybrid_stub))
        HybridLinearKVPool.register_layer_transfer_counter(
            hybrid_stub, external_counter
        )
        self.assertEqual(parent_flags[-1], (True, False))
        self.assertFalse(HybridLinearKVPool.uses_zero_sm_prefetch.fget(hybrid_stub))
        HybridLinearKVPool.register_layer_transfer_counter(hybrid_stub, counter)

        # 4) dsa.utils keeps early zero-SM DMA schedule active under native HiCache
        #    and joins at for_dsa_consume=True (skipping pre-MegaMoE finalize).
        events: list[str] = []
        fake_hybrid_pool = SimpleNamespace(
            layer_shard_enabled=True,
            uses_zero_sm_prefetch=True,
            layer_transfer_counter=counter,
            prefetch_kv_buffer=lambda lid: events.append(f"prefetch:{lid}"),
            finalize_pending_broadcasts=lambda: events.append("finalize_all"),
        )
        batch = _make_fake_extend_batch([0], [128], [64])
        with (
            patch(
                "sglang.srt.layers.attention.dsa.utils.get_token_to_kv_pool",
                return_value=fake_hybrid_pool,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.utils.is_in_breakable_cuda_graph",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.utils.dsa_use_prefill_cp",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.utils._is_stream_capturing",
                return_value=False,
            ),
        ):
            self.assertTrue(_pool_uses_zero_sm_prefetch())
            maybe_prefetch_next_full_attention_kv_zero_sm(batch, 7)
            maybe_finalize_layer_split_prefetch(batch, for_dsa_consume=False)
            maybe_finalize_layer_split_prefetch(batch, for_dsa_consume=True)
        self.assertEqual(events, ["prefetch:7", "finalize_all"])

        # Same under BCG replay after register_layer_transfer_counter():
        events.clear()
        with (
            patch(
                "sglang.srt.layers.attention.dsa.utils.get_token_to_kv_pool",
                return_value=fake_hybrid_pool,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.utils.get_forward_batch",
                return_value=batch,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.utils.dsa_use_prefill_cp",
                return_value=True,
            ),
        ):
            _eager_finalize_layer_split_prefetch(False)
            _eager_finalize_layer_split_prefetch(True)
        self.assertEqual(events, ["finalize_all"])

    def test_unprefetched_active_pages_always_use_nccl_not_raw_pull(self):
        """Unprefetched active_pages must never issue an unsynchronized raw
        direct peer DMA pull (prevents RAW race on newly written tokens)."""
        (p0, _p1), _, _ = _build_in_process_layer_split_ranks(
            world_size=2, layer_num=2, num_pool_pages=16, use_fp4_indexer=True
        )
        p0._direct_dma_ready = True
        p0.uses_zero_sm_prefetch = True
        p0._parent_has_layer_transfer_counter = False
        p0.layer_transfer_counter = None
        active = torch.tensor([0, 1], dtype=torch.long)
        p0.set_active_pages(torch.empty((0,), dtype=torch.long), active)

        with patch.object(p0, "_dma_copy_kv_pages") as raw_kv, patch.object(
            p0, "_dma_copy_index_pages"
        ) as raw_idx, patch.object(
            p0, "_broadcast_kv_pages_from_owner"
        ) as bcast_kv, patch.object(
            p0.index_key_cache, "_broadcast_index_pages_from_owner"
        ) as bcast_idx:
            p0._get_broadcastable_kv_buffer(1)
            p0.index_key_cache.get_broadcastable_buffer(1)
        raw_kv.assert_not_called()
        raw_idx.assert_not_called()
        bcast_kv.assert_called_once()
        bcast_idx.assert_called_once()

    def test_index_share_zero_row_layer_skips_index_k_but_keeps_latent_kv(self):
        """When skip_topk_layers skips an Index-K layer (0-row owner buffer),
        both direct DMA and NCCL paths skip Index-K while still transferring
        latent KV for that layer."""
        (p0, p1), _, _ = _build_in_process_layer_split_ranks(
            world_size=2, layer_num=2, num_pool_pages=16, use_fp4_indexer=True
        )
        for p in (p0, p1):
            p.skip_topk_layers = [False, True]
            p.index_key_cache.buffer[1] = torch.empty(
                (0, p.index_key_cache.remote_buffer.shape[1]),
                dtype=p.index_key_cache.remote_buffer.dtype,
            )

        prefix = torch.tensor([0, 1], dtype=torch.long)
        kv_dma_calls = []
        idx_dma_calls = []
        for p in (p0, p1):
            p._direct_dma_ready = True
            p.uses_zero_sm_prefetch = True
            p.kv_broadcast_stream = None
            p.set_active_pages(prefix, prefix, prefix_page_runs=[(0, 2)])
            with patch.object(
                p, "_dma_copy_kv_pages", side_effect=lambda *a, **k: kv_dma_calls.append(a)
            ), patch.object(
                p,
                "_dma_copy_index_pages",
                side_effect=lambda *a, **k: idx_dma_calls.append(a),
            ):
                p._prefetch_via_dma(1, prefix, include_kv=True)

        # Non-owner p0 pulls latent KV only; Index-K is skipped.
        self.assertEqual(len(kv_dma_calls), 1)
        self.assertEqual(len(idx_dma_calls), 0)
        self.assertEqual(p0.index_key_cache.remote_layer_id, 1)
        self.assertEqual(p1.index_key_cache.remote_layer_id, 1)
        self.assertEqual(p0.remote_kv_layer_id, 1)
        self.assertEqual(p1.remote_kv_layer_id, 1)

        # Unprefetched NCCL fallback on skipped layer 1 also skips index_select.
        p1.index_key_cache.remote_layer_id = None
        with patch.object(
            p1.index_key_cache, "_broadcast_index_pages_from_owner"
        ) as bcast_idx:
            p1.index_key_cache.get_broadcastable_buffer(1)
        bcast_idx.assert_not_called()
        self.assertEqual(p1.index_key_cache.remote_layer_id, 1)

    def test_broadcast_raw_tensor_no_pynccl_uses_cp_group_broadcast_and_pp2_global_rank(
        self,
    ):
        """Without PyNCCL, CUDA tensors must broadcast via cp_group.broadcast
        (device_group + local-to-global src rank) and CPU tensors must translate
        owner_rank through cp_group.ranks under PP > 1."""
        pool = LayerSplitDSATokenToKVPool.__new__(LayerSplitDSATokenToKVPool)
        pool.layer_broadcast_comm = None

        # Simulate PP stage 1 (global ranks [4, 5, 6, 7], local owner_rank=1 -> global 5).
        bcast_calls = []
        fake_cpu_group = object()
        fake_cp_group = SimpleNamespace(
            ranks=[4, 5, 6, 7],
            cpu_group=fake_cpu_group,
            get_available_pynccl_comm=lambda: None,
            broadcast=lambda t, src=0: bcast_calls.append((t, src)) or t,
        )
        with get_parallel().override(attn_cp_group=fake_cp_group):
            # Case 1: CUDA-like tensor uses cp_group.broadcast(tensor, src=owner_rank).
            cuda_like = SimpleNamespace(is_cuda=True)
            pool._broadcast_raw_tensor(cuda_like, owner_rank=1)
            self.assertEqual(bcast_calls, [(cuda_like, 1)])

            # Case 2: CPU tensor translates local owner_rank -> global rank 5.
            cpu_tensor = torch.zeros(4)
            with patch("torch.distributed.broadcast") as dist_bcast:
                pool._broadcast_raw_tensor(cpu_tensor, owner_rank=1)
            dist_bcast.assert_called_once_with(
                cpu_tensor, src=5, group=fake_cpu_group
            )

    def test_early_zero_sm_prefetch_nccl_fallback_joins_before_megamoe(self):
        """When early zero-SM prefetch falls back to NCCL at runtime (both
        eager and BCG replay), it must join before returning so NCCL CTAs
        never overlap the subsequent RS / MegaMoE."""
        from sglang.srt.layers.attention.dsa import utils as dsa_utils

        for is_bcg in (False, True):
            with self.subTest(is_bcg=is_bcg):
                events: list[str] = []
                state = {"pending_nccl": False}

                def fake_prefetch(lid):
                    events.append(f"prefetch:{lid}")
                    state["pending_nccl"] = True

                def fake_finalize():
                    events.append("finalize_all")
                    state["pending_nccl"] = False

                class _PoolProxy:
                    layer_shard_enabled = True
                    uses_zero_sm_prefetch = True
                    layer_transfer_counter = None
                    prefetch_kv_buffer = staticmethod(fake_prefetch)
                    finalize_pending_broadcasts = staticmethod(fake_finalize)

                    @property
                    def has_pending_nccl_broadcast(self):
                        return state["pending_nccl"]

                batch = _make_fake_extend_batch([0], [128], [64])
                with (
                    patch.object(
                        dsa_utils, "get_token_to_kv_pool", return_value=_PoolProxy()
                    ),
                    patch.object(dsa_utils, "dsa_use_prefill_cp", return_value=True),
                    patch.object(dsa_utils, "_is_stream_capturing", return_value=False),
                    patch.object(
                        dsa_utils, "is_in_breakable_cuda_graph", return_value=is_bcg
                    ),
                    patch.object(dsa_utils, "get_forward_batch", return_value=batch),
                ):
                    if is_bcg:
                        dsa_utils._eager_prefetch_next_full_attention_kv_zero_sm(3)
                    else:
                        dsa_utils.maybe_prefetch_next_full_attention_kv_zero_sm(
                            batch, 3
                        )
                self.assertEqual(events, ["prefetch:3", "finalize_all"])
                self.assertFalse(state["pending_nccl"])

        # Conversely, normal eager maybe_prefetch_next_full_attention_kv runs
        # BEFORE KDA _run_self_attn and is paired with kimi_k3's post-attn
        # maybe_finalize_layer_split_prefetch(batch); it must NOT join eagerly
        # so NCCL broadcast continues overlapping KDA.
        events = []
        state = {"pending_nccl": False}

        def fake_prefetch_normal(lid):
            events.append(f"prefetch:{lid}")
            state["pending_nccl"] = True

        def fake_finalize_normal():
            events.append("finalize_all")
            state["pending_nccl"] = False

        class _NormalNcclPoolProxy:
            layer_shard_enabled = True
            uses_zero_sm_prefetch = False
            layer_transfer_counter = None
            prefetch_kv_buffer = staticmethod(fake_prefetch_normal)
            finalize_pending_broadcasts = staticmethod(fake_finalize_normal)

            @property
            def has_pending_nccl_broadcast(self):
                return state["pending_nccl"]

        batch = _make_fake_extend_batch([0], [128], [64])
        with (
            patch.object(
                dsa_utils,
                "get_token_to_kv_pool",
                return_value=_NormalNcclPoolProxy(),
            ),
            patch.object(dsa_utils, "dsa_use_prefill_cp", return_value=True),
            patch.object(dsa_utils, "_is_stream_capturing", return_value=False),
            patch.object(
                dsa_utils, "is_in_breakable_cuda_graph", return_value=False
            ),
        ):
            dsa_utils.maybe_prefetch_next_full_attention_kv(batch, 3)
            self.assertEqual(events, ["prefetch:3"])
            self.assertTrue(state["pending_nccl"])
            dsa_utils.maybe_finalize_layer_split_prefetch(batch)
            self.assertEqual(events, ["prefetch:3", "finalize_all"])
            self.assertFalse(state["pending_nccl"])

    def test_direct_only_dma_defers_fragmented_and_active_hicache_to_nccl(
        self,
    ):
        """Low-frag L1-warm batches (consumer_index < 0, len(runs) <= max_runs)
        take early 0-SM direct DMA with zero CPU barriers, while fragmented
        batches or active HiCache load-backs (consumer_index >= 0) skip the
        early hook and use async NCCL broadcast joined before MegaMoE."""
        from unittest.mock import MagicMock, patch

        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa import utils as dsa_utils

        pools, _, _ = _build_in_process_layer_split_ranks(
            world_size=2,
            layer_num=2,
            num_pool_pages=16,
            use_fp4_indexer=True,
        )
        p0 = pools[0]
        p0._direct_dma_ready = True
        p0.uses_zero_sm_prefetch = True
        p0._remote_kv_ptrs = {1: 0x1000}
        p0._remote_idx_ptrs = {1: 0x2000}
        p0._kv_page_stride_bytes = 64
        p0._idx_page_stride_bytes = 32

        counter = SimpleNamespace(consumer_index=-1, wait_until=MagicMock())
        with patch(
            "sglang.srt.mem_cache.dsa_cache_layer_split._is_native_layer_done_counter",
            side_effect=lambda c: c is counter,
        ):
            p0.set_parent_has_layer_transfer_counter(True, is_native=True)
            p0._parent_layer_transfer_counter = counter

            # 1) L1-warm (consumer_index=-1), low fragmentation (2 runs <= 4):
            #    eligible for early 0-SM direct DMA!
            low_frag = torch.tensor([0, 1, 5, 6], dtype=torch.long)
            p0.set_active_pages(low_frag, prefix_page_runs=[(0, 2), (5, 2)])
            with envs.SGLANG_DSA_LAYER_SPLIT_DMA_DIRECT_MAX_RUNS.override(4):
                self.assertTrue(p0.can_zero_sm_prefetch_current_batch())
                self.assertFalse(p0._has_active_layer_transfer_counter())

                # 2) L1-warm (consumer_index=-1), high fragmentation (6 runs > 4):
                #    must NOT take early zero-SM DMA -> defers to KDA k-1 NCCL.
                hi_frag = torch.tensor([0, 2, 4, 6, 8, 10], dtype=torch.long)
                p0.set_active_pages(
                    hi_frag, prefix_page_runs=[(i * 2, 1) for i in range(6)]
                )
                self.assertFalse(p0.can_zero_sm_prefetch_current_batch())

                # 3) Active HiCache L2 load-back (consumer_index=0), even with
                #    low fragmentation -> defers to KDA k-1 NCCL.
                p0.set_active_pages(low_frag, prefix_page_runs=[(0, 2), (5, 2)])
                counter.consumer_index = 0
                self.assertTrue(p0._has_active_layer_transfer_counter())
                self.assertFalse(p0.can_zero_sm_prefetch_current_batch())

                # 4) Verify dsa.utils early zero-SM hook skips when
                #    can_zero_sm_prefetch_current_batch() is False, while
                #    maybe_prefetch_next_full_attention_kv + finalize run NCCL.
                events: list[str] = []
                state = {"pending_nccl": False}

                class _DynamicHybridProxy:
                    layer_shard_enabled = True
                    uses_zero_sm_prefetch = True
                    layer_transfer_counter = None

                    @property
                    def has_pending_nccl_broadcast(self):
                        return state["pending_nccl"]

                    def can_zero_sm_prefetch_current_batch(self):
                        return False

                    def prefetch_kv_buffer(self, lid):
                        events.append(f"nccl_prefetch:{lid}")
                        state["pending_nccl"] = True

                    def finalize_pending_broadcasts(self):
                        events.append("finalize_pre_megamoe")
                        state["pending_nccl"] = False

                batch = _make_fake_extend_batch([0], [128], [64])
                with (
                    patch.object(
                        dsa_utils,
                        "get_token_to_kv_pool",
                        return_value=_DynamicHybridProxy(),
                    ),
                    patch.object(dsa_utils, "dsa_use_prefill_cp", return_value=True),
                    patch.object(
                        dsa_utils, "_is_stream_capturing", return_value=False
                    ),
                    patch.object(
                        dsa_utils, "is_in_breakable_cuda_graph", return_value=False
                    ),
                ):
                    # Early hook after DSA layer k -> instant no-op!
                    dsa_utils.maybe_prefetch_next_full_attention_kv_zero_sm(batch, 7)
                    self.assertEqual(events, [])
                    # KDA k-1 hook -> launches async NCCL broadcast!
                    dsa_utils.maybe_prefetch_next_full_attention_kv(batch, 7)
                    # Pre-MegaMoE finalize -> joins NCCL broadcast!
                    dsa_utils.maybe_finalize_layer_split_prefetch(
                        batch, for_dsa_consume=False
                    )
                    self.assertEqual(
                        events, ["nccl_prefetch:7", "finalize_pre_megamoe"]
                    )
                    self.assertFalse(state["pending_nccl"])


if __name__ == "__main__":
    unittest.main()
