"""Multi-GPU integration test for LayerSplitDSATokenToKVPool broadcast & direct DMA.

Spawns ``world`` processes forming a single attention-CP group, exercises:
1. Full-buffer owner-broadcast for latent KV and Index-K (both sync and async prefetch).
2. Handshake-free zero-SM direct peer IPC DMA (L1-warm, low fragmentation) and
   async NCCL broadcast with vectorized uint4 pack/scatter (fragmented pages,
   active delayed per-layer ``LayerDoneCounter`` HiCache load-backs, and
   partial tail-page local writes) for both raw-FP8 KV + FP4 Index-K
   (Kimi-K3.1 production layout) and BF16 KV + FP8 Index-K.
3. Synchronous unprefetched reads under HiCache and ``SGLANG_DISABLE_DSA_LAYER_SPLIT_DMA=1``
   NCCL fallback.

Registered as a base-c 4-gpu-b200 unit test; uses up to 4 GPUs and skips when
fewer than 2 are visible. Run directly on 2+ GPUs:
    CUDA_VISIBLE_DEVICES=0,1 python -m pytest \
        test/registered/unit/mem_cache/test_dsa_layer_split_broadcast.py
"""

import os
import unittest
from types import SimpleNamespace

import torch
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cuda_ci(est_time=45, stage="base-c", runner_config="4-gpu-b200")

LAYER_NUM = 4
PAGE_SIZE = 64
KV_LORA_RANK = 512
QK_ROPE = 64
INDEX_HEAD_DIM = 128
SIZE = PAGE_SIZE * 3  # a few pages for basic broadcast test
PORT = 29711
PORT_DMA = 29712


def _init_cp_worker(rank: int, world: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ.setdefault("no_proxy", "127.0.0.1,localhost")
    torch.cuda.set_device(rank)

    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    init_distributed_environment(
        world_size=world,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="nccl",
    )
    publish_build_topology(tp_size=world, attn_cp_size=world, world_rank=rank)
    initialize_model_parallel()


def _run(rank: int, world: int, port: int):
    _init_cp_worker(rank, world, port)

    from sglang.srt.mem_cache.dsa_cache_layer_split import (
        LayerSplitDSATokenToKVPool,
    )
    from sglang.srt.runtime_context import get_parallel

    # This worker builds the groups but never publishes, so the scope declares
    # the size it runs at.
    with get_parallel().override(attn_cp_size=world):
        cp_rank = get_parallel().attn_cp_rank
        cp_size = get_parallel().attn_cp_size
        assert cp_size == world

        pool = LayerSplitDSATokenToKVPool(
            SIZE,
            page_size=PAGE_SIZE,
            kv_lora_rank=KV_LORA_RANK,
            dtype=torch.bfloat16,
            qk_rope_head_dim=QK_ROPE,
            layer_num=LAYER_NUM,
            device=f"cuda:{rank}",
            index_head_dim=INDEX_HEAD_DIM,
            enable_memory_saver=False,
            kv_cache_dim=KV_LORA_RANK + QK_ROPE,
            layer_shard_rank=cp_rank,
            layer_shard_size=cp_size,
        )

        # Owner writes a layer-distinct constant into each owned kv_buffer layer.
        for layer_id in range(LAYER_NUM):
            if pool._is_layer_owned(layer_id):
                pool.kv_buffer[layer_id].fill_(float(layer_id + 1))

        torch.cuda.synchronize()
        torch.distributed.barrier()

        # Every rank reads every layer; broadcast must surface the owner's value.
        ok = True
        for layer_id in range(LAYER_NUM):
            buf = pool._get_broadcastable_kv_buffer(layer_id)
            expected = float(layer_id + 1)
            got = buf.float().mean().item()
            if abs(got - expected) > 1e-3:
                print(f"[rank {rank}] layer {layer_id}: expected {expected}, got {got}")
                ok = False
        assert ok, f"rank {rank} read stale/incorrect broadcast contents"

        # Indexer buffer owner-broadcast: owner writes a layer-distinct value, then
        # every rank must read it back for every layer.
        for layer_id in range(LAYER_NUM):
            store_buf = pool.get_index_k_with_scale_buffer(layer_id)
            assert (
                store_buf.data_ptr()
                == pool.index_k_with_scale_buffer[layer_id].data_ptr()
            )
            if pool._is_layer_owned(layer_id):
                store_buf.fill_(layer_id + 10)
        torch.cuda.synchronize()
        torch.distributed.barrier()
        for layer_id in range(LAYER_NUM):
            # invalidate any cached remote copy so the read forces a fresh broadcast
            pool.invalidate_index_buffer_for_layer(layer_id)
            buf = pool._get_broadcastable_index_buffer(layer_id)
            expected = layer_id + 10
            got = buf.float().mean().item()
            if abs(got - expected) > 1e-3:
                print(
                    f"[rank {rank}] index layer {layer_id}: exp {expected}, got {got}"
                )
                ok = False
        assert ok, f"rank {rank} read stale/incorrect index broadcast contents"

        # Async prefetch path: prefetch layer, then read must return owner value.
        for layer_id in range(LAYER_NUM):
            pool.remote_kv_layer_id = None  # force a fresh broadcast
            pool.prefetch_kv_buffer(layer_id)
            buf = pool._get_broadcastable_kv_buffer(layer_id)
            got = buf.float().mean().item()
            if abs(got - float(layer_id + 1)) > 1e-3:
                print(f"[rank {rank}] prefetch layer {layer_id}: got {got}")
                ok = False
        assert ok, f"rank {rank} prefetch path returned incorrect contents"

        pool._clear_buffers()
        print(f"[rank {rank}] OK: all {LAYER_NUM} layers read correct owner contents")
        torch.distributed.barrier()


def _make_deterministic_page_data(
    layer_id: int, num_pages: int, shape_tail: tuple[int, ...], dtype: torch.dtype, device
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(7000 + layer_id * 31)
    if dtype == torch.float8_e4m3fn:
        raw = torch.randint(
            1, 120, (num_pages, *shape_tail), dtype=torch.uint8, generator=g
        )
        return raw.to(device).view(torch.float8_e4m3fn)
    if dtype == torch.bfloat16:
        return torch.randn((num_pages, *shape_tail), dtype=dtype, generator=g).to(device)
    return torch.randint(
        1, 250, (num_pages, *shape_tail), dtype=dtype, generator=g
    ).to(device)


def _run_hicache_dma(rank: int, world: int, port: int):
    _init_cp_worker(rank, world, port)

    from sglang.srt.environ import envs
    from sglang.srt.managers.cache_controller import LayerDoneCounter
    from sglang.srt.mem_cache.dsa_cache_layer_split import (
        LayerSplitDSATokenToKVPool,
        layer_split_active_pages_scope,
    )
    from sglang.srt.runtime_context import get_parallel

    device = torch.device(f"cuda:{rank}")
    layer_num = max(world * 2, 4)
    num_pool_pages = 24
    pool_size = num_pool_pages * PAGE_SIZE
    h2d_stream = torch.cuda.Stream(device=device)

    with get_parallel().override(attn_cp_size=world):
        cp_rank = get_parallel().attn_cp_rank
        cp_size = get_parallel().attn_cp_size

        for cfg_name, kv_dtype, use_fp4 in (
            ("raw_fp8_kv_fp4_idx", torch.float8_e4m3fn, True),
            ("bf16_kv_fp8_idx", torch.bfloat16, False),
        ):
            pool = LayerSplitDSATokenToKVPool(
                pool_size,
                page_size=PAGE_SIZE,
                kv_lora_rank=KV_LORA_RANK,
                dtype=kv_dtype,
                qk_rope_head_dim=QK_ROPE,
                layer_num=layer_num,
                device=f"cuda:{rank}",
                index_head_dim=INDEX_HEAD_DIM,
                enable_memory_saver=False,
                kv_cache_dim=KV_LORA_RANK + QK_ROPE,
                use_fp4_indexer=use_fp4,
                fp8_cast_on_write=(kv_dtype == torch.float8_e4m3fn),
                layer_shard_rank=cp_rank,
                layer_shard_size=cp_size,
            )
            assert pool.uses_zero_sm_prefetch, f"[{cfg_name}] direct DMA not initialized"

            kv_dim = KV_LORA_RANK + QK_ROPE
            idx_row_bytes = pool.index_key_cache.remote_buffer.shape[1]
            expected_idx_bytes = PAGE_SIZE * (68 if use_fp4 else 132)
            assert idx_row_bytes == expected_idx_bytes

            # Fragmented prefix pages: [1, 3, 4, 7, 10, 13, 16, 19] (7 runs, 8 pages)
            # Partial tail page 19 has 20 cached prefix tokens + 44 newly extended tokens;
            # new page 21 holds 32 newly extended tokens.
            prefix_pages_list = [1, 3, 4, 7, 10, 13, 16, 19]
            prefix_len = (len(prefix_pages_list) - 1) * PAGE_SIZE + 20
            ext_slots = torch.cat(
                [
                    torch.arange(
                        19 * PAGE_SIZE + 20, 20 * PAGE_SIZE, dtype=torch.int32, device=device
                    ),
                    torch.arange(
                        21 * PAGE_SIZE, 21 * PAGE_SIZE + 32, dtype=torch.int32, device=device
                    ),
                ]
            )
            prefix_slots = torch.cat(
                [
                    torch.arange(
                        p * PAGE_SIZE, (p + 1) * PAGE_SIZE, dtype=torch.int32, device=device
                    )
                    for p in prefix_pages_list[:-1]
                ]
                + [
                    torch.arange(
                        19 * PAGE_SIZE,
                        19 * PAGE_SIZE + 20,
                        dtype=torch.int32,
                        device=device,
                    )
                ]
            )
            seq_len = int(prefix_slots.numel() + ext_slots.numel())
            req_to_token = torch.full((2, seq_len + 64), -1, dtype=torch.int32, device=device)
            req_to_token[0, :prefix_len] = prefix_slots
            req_to_token[0, prefix_len:seq_len] = ext_slots
            req_pool = SimpleNamespace(req_to_token=req_to_token)
            batch = SimpleNamespace(
                forward_mode=SimpleNamespace(is_extend=lambda: True, is_idle=lambda: False),
                req_pool_indices=torch.tensor([0], dtype=torch.int32, device=device),
                req_pool_indices_cpu=torch.tensor([0], dtype=torch.int32),
                seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int32),
                extend_prefix_lens_cpu=[prefix_len],
            )

            # Truth tensors per layer for all pool pages.
            kv_truth = {
                lid: _make_deterministic_page_data(
                    lid, num_pool_pages + 1, (PAGE_SIZE, 1, kv_dim), kv_dtype, device
                )
                for lid in range(layer_num)
            }
            idx_truth = {
                lid: _make_deterministic_page_data(
                    lid + 100, num_pool_pages + 1, (idx_row_bytes,), torch.uint8, device
                )
                for lid in range(layer_num)
            }
            new_kv_nope = {
                lid: torch.randn(
                    (ext_slots.numel(), 1, KV_LORA_RANK),
                    dtype=torch.bfloat16,
                    generator=torch.Generator(device="cpu").manual_seed(9000 + lid),
                ).to(device)
                for lid in range(layer_num)
            }
            new_kv_rope = {
                lid: torch.randn(
                    (ext_slots.numel(), 1, QK_ROPE),
                    dtype=torch.bfloat16,
                    generator=torch.Generator(device="cpu").manual_seed(9500 + lid),
                ).to(device)
                for lid in range(layer_num)
            }

            def _run_hicache_scenario(
                mode_label: str,
                *,
                direct_max_runs: int,
                active_hicache_load: bool = True,
                sync_unprefetched: bool = False,
                expect_direct_dma: bool = False,
            ) -> None:
                counter = LayerDoneCounter(layer_num)
                pool.register_layer_transfer_counter(counter)
                if active_hicache_load:
                    prod_idx = counter.update_producer()
                    counter.set_consumer(prod_idx)
                    ev = counter.events[prod_idx]
                else:
                    counter.set_consumer(-1)
                    ev = None

                # Poison all buffers first so stale reads fail loudly.
                for lid in range(layer_num):
                    if pool._is_layer_owned(lid):
                        pool.kv_buffer[lid].view(torch.uint8).fill_(0x5A)
                        pool.index_key_cache.buffer[lid].fill_(0x5A)
                pool.remote_kv_buffer.view(torch.uint8).fill_(0x5A)
                pool.index_key_cache.remote_buffer.fill_(0x5A)
                torch.cuda.synchronize()
                torch.distributed.barrier()

                if active_hicache_load:
                    # Simulate delayed async HiCache H2D load on h2d_stream!
                    with torch.cuda.stream(h2d_stream):
                        for lid in range(layer_num):
                            if pool._is_layer_owned(lid):
                                torch.cuda._sleep(15_000_000)
                                pool.kv_buffer[lid].view(torch.uint8).copy_(
                                    kv_truth[lid]
                                    .reshape(-1, 1, kv_dim)
                                    .view(torch.uint8)
                                )
                                pool.index_key_cache.buffer[lid].copy_(idx_truth[lid])
                            ev.complete(lid)
                else:
                    # L1-warm: prefix pages already resident on owner GPUs.
                    for lid in range(layer_num):
                        if pool._is_layer_owned(lid):
                            pool.kv_buffer[lid].view(torch.uint8).copy_(
                                kv_truth[lid].reshape(-1, 1, kv_dim).view(torch.uint8)
                            )
                            pool.index_key_cache.buffer[lid].copy_(idx_truth[lid])
                    torch.cuda.synchronize()
                    torch.distributed.barrier()

                try:
                    with (
                        envs.SGLANG_DSA_LAYER_SPLIT_DMA_DIRECT_MAX_RUNS.override(
                            direct_max_runs
                        ),
                        layer_split_active_pages_scope(pool, req_pool, batch),
                    ):
                        assert (
                            pool.can_zero_sm_prefetch_current_batch(counter)
                            is expect_direct_dma
                        ), f"[{cfg_name}/{mode_label}] unexpected direct DMA gate"
                        for lid in range(layer_num):
                            if not sync_unprefetched:
                                pool.prefetch_kv_buffer(
                                    lid,
                                    layer_transfer_counter=counter,
                                    layer_transfer_idx=lid,
                                )
                                assert pool.has_pending_nccl_broadcast == (
                                    not expect_direct_dma
                                )
                                pool.finalize_pending_broadcasts()
                                assert not pool.index_key_cache.pending_remote_broadcast
                                assert not pool.pending_remote_kv_broadcast
                                assert pool.index_key_cache.remote_layer_id == lid
                                assert pool.remote_kv_layer_id == lid

                            idx_buf = pool.get_broadcastable_index_k_with_scale_buffer(
                                lid
                            )
                            # Verify Index-K prefix pages are bit-exact immediately.
                            for pg in prefix_pages_list:
                                assert torch.equal(idx_buf[pg], idx_truth[lid][pg]), (
                                    f"[{cfg_name}/{mode_label}] rank={rank} lid={lid} "
                                    f"index page={pg} mismatch"
                                )
                            if not pool._is_layer_owned(lid):
                                assert torch.all(idx_buf[0] == 0x5A), (
                                    f"[{cfg_name}/{mode_label}] untouched index page 0 clobbered"
                                )

                            # Write newly extended tokens (including partial tail page 19!).
                            fake_layer = SimpleNamespace(layer_id=lid)
                            pool.set_mla_kv_buffer(
                                fake_layer,
                                ext_slots,
                                new_kv_nope[lid],
                                new_kv_rope[lid],
                            )
                            assert not pool.pending_remote_kv_broadcast

                            kv_buf = pool.get_key_buffer(lid)
                            kv_u8 = kv_buf.view(torch.uint8)
                            truth_u8 = kv_truth[lid].reshape(-1, 1, kv_dim).view(torch.uint8)
                            # Verify all cached prefix slots (including page 19[0..19]).
                            assert torch.equal(
                                kv_u8[prefix_slots.long()],
                                truth_u8[prefix_slots.long()],
                            ), f"[{cfg_name}/{mode_label}] rank={rank} lid={lid} prefix KV mismatch"

                            # Verify newly written extend slots (including page 19[20..63] + page 21).
                            if kv_dtype == torch.float8_e4m3fn:
                                expected_new = torch.cat(
                                    [new_kv_nope[lid], new_kv_rope[lid]], dim=-1
                                ).to(torch.float8_e4m3fn)
                            else:
                                expected_new = torch.cat(
                                    [new_kv_nope[lid], new_kv_rope[lid]], dim=-1
                                )
                            assert torch.equal(
                                kv_u8[ext_slots.long()],
                                expected_new.view(torch.uint8),
                            ), f"[{cfg_name}/{mode_label}] rank={rank} lid={lid} extend KV mismatch"

                            # Untouched page 0 stays poison on non-owner.
                            if not pool._is_layer_owned(lid):
                                assert torch.all(kv_u8[:PAGE_SIZE] == 0x5A), (
                                    f"[{cfg_name}/{mode_label}] untouched KV page 0 clobbered"
                                )
                finally:
                    pool.register_layer_transfer_counter(None)
                    torch.cuda.synchronize()
                    torch.distributed.barrier()

            # (a) L1-warm (consumer_index=-1), low frag (7 runs <= 64): direct 0-SM DMA
            _run_hicache_scenario(
                "l1_warm_direct_dma",
                direct_max_runs=64,
                active_hicache_load=False,
                expect_direct_dma=True,
            )

            # (b) L1-warm, fragmented (7 runs > 3): async NCCL + uint4 copy_active_rows
            _run_hicache_scenario(
                "l1_warm_frag_nccl",
                direct_max_runs=3,
                active_hicache_load=False,
                expect_direct_dma=False,
            )

            # (c) Active delayed HiCache load-back (consumer_index >= 0): async NCCL + wait_until
            _run_hicache_scenario(
                "active_hicache_delayed_nccl",
                direct_max_runs=64,
                active_hicache_load=True,
                expect_direct_dma=False,
            )

            # (d) Synchronous unprefetched read under delayed HiCache: NCCL broadcast
            _run_hicache_scenario(
                "sync_unprefetched_hicache",
                direct_max_runs=64,
                active_hicache_load=True,
                sync_unprefetched=True,
                expect_direct_dma=False,
            )

            pool._clear_buffers()

        # (e) SGLANG_DISABLE_DSA_LAYER_SPLIT_DMA=1 falls back to NCCL broadcast
        #     (still accelerated by uint4 copy_active_rows).
        with envs.SGLANG_DISABLE_DSA_LAYER_SPLIT_DMA.override(True):
            nccl_pool = LayerSplitDSATokenToKVPool(
                pool_size,
                page_size=PAGE_SIZE,
                kv_lora_rank=KV_LORA_RANK,
                dtype=torch.float8_e4m3fn,
                qk_rope_head_dim=QK_ROPE,
                layer_num=layer_num,
                device=f"cuda:{rank}",
                index_head_dim=INDEX_HEAD_DIM,
                enable_memory_saver=False,
                kv_cache_dim=KV_LORA_RANK + QK_ROPE,
                use_fp4_indexer=True,
                fp8_cast_on_write=True,
                layer_shard_rank=cp_rank,
                layer_shard_size=cp_size,
            )
            assert not nccl_pool.uses_zero_sm_prefetch
            for lid in range(layer_num):
                if nccl_pool._is_layer_owned(lid):
                    nccl_pool.kv_buffer[lid].view(torch.uint8).fill_(lid + 21)
                    nccl_pool.index_key_cache.buffer[lid].fill_(lid + 41)
            torch.cuda.synchronize()
            torch.distributed.barrier()
            req_to_token = torch.arange(
                2 * PAGE_SIZE, 4 * PAGE_SIZE, dtype=torch.int32, device=device
            ).unsqueeze(0)
            req_pool = SimpleNamespace(req_to_token=req_to_token)
            batch = SimpleNamespace(
                forward_mode=SimpleNamespace(is_extend=lambda: True, is_idle=lambda: False),
                req_pool_indices=torch.tensor([0], dtype=torch.int32, device=device),
                req_pool_indices_cpu=torch.tensor([0], dtype=torch.int32),
                seq_lens_cpu=torch.tensor([2 * PAGE_SIZE], dtype=torch.int32),
                extend_prefix_lens_cpu=[2 * PAGE_SIZE],
            )
            with layer_split_active_pages_scope(nccl_pool, req_pool, batch):
                for lid in range(layer_num):
                    nccl_pool.prefetch_kv_buffer(lid)
                    idx_buf = nccl_pool.get_broadcastable_index_k_with_scale_buffer(lid)
                    kv_buf = nccl_pool.get_key_buffer(lid).view(torch.uint8)
                    assert torch.all(idx_buf[2:4] == lid + 41)
                    assert torch.all(kv_buf[2 * PAGE_SIZE : 4 * PAGE_SIZE] == lid + 21)
            nccl_pool._clear_buffers()

        print(f"[rank {rank}] OK: all HiCache LayerSplit DMA & overlap tests passed")
        torch.distributed.barrier()


class TestLayerSplitDSABroadcast(CustomTestCase):
    def test_owner_broadcast(self):
        world = min(4, torch.cuda.device_count())
        if world < 2:
            self.skipTest("LayerSplitDSATokenToKVPool broadcast test needs >= 2 GPUs")
        mp.spawn(_run, args=(world, PORT), nprocs=world, join=True)

    def test_direct_dma_and_hicache_nccl_with_delayed_load(self):
        world = min(4, torch.cuda.device_count())
        if world < 2:
            self.skipTest("LayerSplitDSATokenToKVPool DMA test needs >= 2 GPUs")
        mp.spawn(_run_hicache_dma, args=(world, PORT_DMA), nprocs=world, join=True)


if __name__ == "__main__":
    unittest.main()
