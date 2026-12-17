import concurrent.futures
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sglang.kernels.ops.kvcache.pd_dcp_gather import copy_mla_rows_into_pack
from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestPdDcpGather(CustomTestCase):
    def test_gathers_strided_rows_layer_major(self):
        dim = 8
        kv0 = torch.arange(32 * dim, dtype=torch.float32, device="cuda").view(
            32, 1, dim
        )
        kv1 = torch.arange(32 * 5, dtype=torch.float16, device="cuda").view(32, 1, 5)
        row_indices = torch.tensor([0, 4, 9, 12], dtype=torch.int64, device="cuda")
        item_lens = [int(kv0[0].nbytes), int(kv1[0].nbytes)]
        pack = torch.zeros(
            row_indices.numel() * sum(item_lens), dtype=torch.uint8, device="cuda"
        )

        copy_mla_rows_into_pack(
            [kv0.data_ptr(), kv1.data_ptr()],
            row_indices,
            pack,
            item_lens,
        )
        torch.cuda.synchronize()

        split = row_indices.numel() * item_lens[0]
        packed0 = pack[:split].view(torch.float32).view(4, 1, dim)
        packed1 = pack[split:].view(torch.float16).view(4, 1, 5)
        torch.testing.assert_close(packed0, kv0[row_indices], rtol=0, atol=0)
        torch.testing.assert_close(packed1, kv1[row_indices], rtol=0, atol=0)

    def test_packed_tp2_pp2_to_dcp4_preserves_kv(self):
        """Packing must preserve both target rows and draft head shards across PP stages."""
        for custom_pool in (False, True):
            for capacity in (256 * (2 * 64 + 2 * 512), 256 * 2 * 64 // 4):
                for rank in range(4):
                    with self.subTest(
                        custom_pool=custom_pool, capacity=capacity, rank=rank
                    ):
                        self._check_packed_transfer(rank, custom_pool, capacity)

    def _check_packed_transfer(self, rank, custom_pool, capacity):
        page, tokens, chunk = 64, 521, 256
        src_pages = np.array([7, 1, 9, 3, 4, 11, 2, 5, 8], dtype=np.int32)
        dst_pages = np.array([4, 1, 6], dtype=np.int32)
        layers, widths = [3, 11, 19, 27, 28, 28], [64] * 4 + [256] * 2
        logical = torch.arange(tokens, device="cuda")
        src_rows = (
            torch.as_tensor(src_pages, device="cuda")[logical // page] * page
            + logical % page
        )
        values = [
            (
                (logical[:, None] + 256) * 13
                + torch.arange(width, device="cuda") * 7
                + entry * 31
            )
            .remainder(251)
            .to(torch.uint8)
            for entry, width in enumerate([64] * 4 + [1024] * 2)
        ]
        destinations = [
            torch.full((2048, w), 165, dtype=torch.uint8, device="cuda") for w in widths
        ]
        expected = [x.clone() for x in destinations]
        owned = logical[rank::4]
        target_rows = (
            torch.as_tensor(dst_pages, device="cuda")[owned // 256] * page
            + owned % 256 // 4
        )
        draft_rows = (
            torch.as_tensor(dst_pages, device="cuda")[logical // 256] * 256
            + logical % 256
        )
        for entry in range(4):
            expected[entry][target_rows] = values[entry][owned]
        for entry in (4, 5):
            expected[entry][draft_rows] = values[entry][
                :, rank * 256 : (rank + 1) * 256
            ]

        pack = StagingBuffer(capacity, "cuda:0", 0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            for stage, entries in enumerate(([0, 1], [2, 3, 4, 5])):
                sources = []
                for entry in entries:
                    data = values[entry]
                    if entry >= 4:
                        start = (rank // 2) * 512
                        data = data[:, start : start + 512]
                    source = torch.full(
                        (1024, data.shape[1]), 165, dtype=torch.uint8, device="cuda"
                    )
                    source[src_rows] = data
                    sources.append(source)
                buffers = sources + destinations + [pack.buffer]

                def transfer(session, blocks):
                    def view(ptr, size):
                        for tensor in buffers:
                            offset = ptr - tensor.data_ptr()
                            if 0 <= offset and offset + size <= tensor.numel():
                                return tensor.flatten()[offset : offset + size]
                        raise AssertionError(
                            f"Transfer outside registered buffers: {ptr}, {size}"
                        )

                    for src, dst, size in blocks:
                        view(dst, size).copy_(view(src, size))
                    torch.cuda.synchronize()
                    return 0

                manager = SimpleNamespace(
                    is_mla_backend=False,
                    kv_args=SimpleNamespace(
                        page_size=page,
                        kv_layer_ids=[layers[e] for e in entries],
                        kv_data_ptrs=[x.data_ptr() for x in sources],
                        num_draft_entries=2 if stage else 0,
                        engine_rank=stage * 2 + rank // 2,
                    ),
                    attn_tp_size=2,
                    max_transfer_batch_indices=37,
                    enable_custom_mem_pool=custom_pool,
                    enable_deferred_decode_kv_release=False,
                    _transfer_data=transfer,
                )
                manager._await_transfer_futures = lambda futures: (
                    MooncakeKVManager._await_transfer_futures(manager, futures)
                )
                for start in range(0, tokens, chunk):
                    count = min(chunk, tokens - start)
                    result = MooncakeKVManager.send_kvcache_dcp(
                        manager,
                        "session",
                        src_pages[start // page : (start + count + page - 1) // page],
                        [x.data_ptr() for x in destinations],
                        dst_pages,
                        dcp_token_item_lens=[x.shape[1] for x in sources],
                        dst_dcp_size=4,
                        dst_dcp_rank=rank,
                        src_page_offset=start // page,
                        decode_prefix_len=256,
                        num_kv_tokens=count,
                        executor=executor,
                        dst_layer_ids=layers,
                        pack_buffer=pack,
                        dst_kv_item_lens=[
                            page * w * (4 if e >= 4 else 1)
                            for e, w in enumerate(widths)
                        ],
                        dst_tp_rank=rank,
                        dst_attn_tp_size=4,
                    )
                    self.assertEqual(result, 0)
                for entry in entries:
                    torch.testing.assert_close(
                        destinations[entry], expected[entry], rtol=0, atol=0
                    )

    def test_fused_mla_and_dsa_index_k_pack_fp8_and_fp4(self):
        """Fused MLA + DSA index-K (FP8 & FP4) DCP packing matches exact byte layout."""
        page, dcp_size, tokens, chunk = 64, 8, 533, 256
        src_pages = np.array([6, 2, 9, 0, 5, 1, 8, 4, 7], dtype=np.int32)
        dst_pages = np.array([3, 1], dtype=np.int32)
        logical = torch.arange(tokens, device="cuda")
        src_rows = (
            torch.as_tensor(src_pages, device="cuda")[logical // page] * page
            + logical % page
        )

        for value_bytes, scale_bytes in ((128, 4), (64, 4)):
            page_bytes = page * (value_bytes + scale_bytes)
            mla_width = 576
            n_mla, n_idx = 2, 2
            mla_vals = [
                ((logical[:, None] * 17 + torch.arange(mla_width, device="cuda") * 5 + e * 29) % 251).to(torch.uint8)
                for e in range(n_mla)
            ]
            idx_k_vals = [
                ((logical[:, None] * 11 + torch.arange(value_bytes, device="cuda") * 3 + e * 41) % 247).to(torch.uint8)
                for e in range(n_idx)
            ]
            idx_s_vals = [
                ((logical[:, None] * 7 + torch.arange(scale_bytes, device="cuda") * 19 + e * 53) % 241).to(torch.uint8)
                for e in range(n_idx)
            ]

            mla_srcs = []
            for e in range(n_mla):
                buf = torch.full((1024, mla_width), 177, dtype=torch.uint8, device="cuda")
                buf[src_rows] = mla_vals[e]
                mla_srcs.append(buf)

            idx_srcs = []
            for e in range(n_idx):
                buf = torch.full((16, page_bytes), 188, dtype=torch.uint8, device="cuda")
                p_id = src_rows // page
                in_p = src_rows % page
                for t in range(tokens):
                    p = int(p_id[t].item())
                    r = int(in_p[t].item())
                    buf[p, r * value_bytes : (r + 1) * value_bytes] = idx_k_vals[e][t]
                    s_off = page * value_bytes + r * scale_bytes
                    buf[p, s_off : s_off + scale_bytes] = idx_s_vals[e][t]
                idx_srcs.append(buf)

            pack_cap = chunk * (n_mla * mla_width + n_idx * (value_bytes + scale_bytes))
            pack = StagingBuffer(pack_cap, "cuda:0", 0)

            for rank in (0, 3, 7):
                with self.subTest(value_bytes=value_bytes, rank=rank):
                    mla_dsts = [
                        torch.full((512, mla_width), 165, dtype=torch.uint8, device="cuda")
                        for _ in range(n_mla)
                    ]
                    idx_dsts = [
                        torch.full((8, page_bytes), 165, dtype=torch.uint8, device="cuda")
                        for _ in range(n_idx)
                    ]
                    all_bufs = mla_srcs + idx_srcs + mla_dsts + idx_dsts + [pack.buffer]

                    def transfer(session, blocks):
                        def view(ptr, size):
                            for tensor in all_bufs:
                                off = ptr - tensor.data_ptr()
                                if 0 <= off and off + size <= tensor.numel():
                                    return tensor.flatten()[off : off + size]
                            raise AssertionError(f"OOB transfer: {ptr}, {size}")

                        for s_ptr, d_ptr, sz in blocks:
                            view(d_ptr, sz).copy_(view(s_ptr, sz))
                        torch.cuda.synchronize()
                        return 0

                    manager = SimpleNamespace(
                        is_mla_backend=True,
                        kv_args=SimpleNamespace(
                            page_size=page,
                            kv_layer_ids=list(range(n_mla)),
                            kv_data_ptrs=[x.data_ptr() for x in mla_srcs],
                            num_draft_entries=0,
                            engine_rank=0,
                            dsa_index_k_token_bytes=(value_bytes, scale_bytes),
                        ),
                        attn_tp_size=4,
                        max_transfer_batch_indices=64,
                        enable_custom_mem_pool=False,
                        enable_deferred_decode_kv_release=False,
                        _transfer_data=transfer,
                    )
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                        for start in range(0, tokens, chunk):
                            count = min(chunk, tokens - start)
                            rc = MooncakeKVManager.send_kvcache_dcp(
                                manager,
                                "session",
                                src_pages[start // page : (start + count + page - 1) // page],
                                [x.data_ptr() for x in mla_dsts],
                                dst_pages,
                                dcp_token_item_lens=[mla_width] * n_mla,
                                dst_dcp_size=dcp_size,
                                dst_dcp_rank=rank,
                                src_page_offset=start // page,
                                decode_prefix_len=0,
                                num_kv_tokens=count,
                                executor=executor,
                                dst_layer_ids=list(range(n_mla)),
                                pack_buffer=pack,
                                dsa_index_k=(
                                    [x.data_ptr() for x in idx_srcs],
                                    [x.data_ptr() for x in idx_dsts],
                                    page_bytes,
                                ),
                                wait_producer=True,
                            )
                            self.assertEqual(rc, 0)

                    owned = logical[rank::dcp_size]
                    dst_rows = (
                        torch.as_tensor(dst_pages, device="cuda")[owned // (page * dcp_size)]
                        * page
                        + (owned % (page * dcp_size)) // dcp_size
                    )
                    for e in range(n_mla):
                        torch.testing.assert_close(mla_dsts[e][dst_rows], mla_vals[e][owned], rtol=0, atol=0)
                    for e in range(n_idx):
                        for i, tok_t in enumerate(owned.tolist()):
                            dr = int(dst_rows[i].item())
                            dp, din = dr // page, dr % page
                            got_k = idx_dsts[e][dp, din * value_bytes : (din + 1) * value_bytes]
                            got_s = idx_dsts[e][dp, page * value_bytes + din * scale_bytes : page * value_bytes + (din + 1) * scale_bytes]
                            torch.testing.assert_close(got_k, idx_k_vals[e][tok_t], rtol=0, atol=0)
                            torch.testing.assert_close(got_s, idx_s_vals[e][tok_t], rtol=0, atol=0)

    def test_pipelined_8rank_fused_mla_and_fp4_index_k_exact_and_vectorized(self):
        """End-to-end GPU test for multi-slot pipelined 8-rank DCP gather + RDMA."""
        import threading
        from collections import defaultdict

        from sglang.srt.disaggregation.base.conn import StateType
        from sglang.srt.disaggregation.mooncake.conn import KVPoll

        page, dcp_size, tokens = 64, 8, 533
        src_pages = np.array([6, 2, 9, 0, 5, 1, 8, 4, 7], dtype=np.int32)
        dst_pages = np.array([3, 1], dtype=np.int32)
        value_bytes, scale_bytes = 64, 4
        page_bytes = page * (value_bytes + scale_bytes)
        mla_width = 1152
        n_mla, n_idx = 2, 2

        logical = torch.arange(tokens, device="cuda")
        src_rows = (
            torch.as_tensor(src_pages, device="cuda")[logical // page] * page
            + logical % page
        )
        mla_vals = [
            ((logical[:, None] * 17 + torch.arange(mla_width, device="cuda") * 5 + e * 29) % 251).to(torch.uint8)
            for e in range(n_mla)
        ]
        idx_k_vals = [
            ((logical[:, None] * 11 + torch.arange(value_bytes, device="cuda") * 3 + e * 41) % 247).to(torch.uint8)
            for e in range(n_idx)
        ]
        idx_s_vals = [
            ((logical[:, None] * 7 + torch.arange(scale_bytes, device="cuda") * 19 + e * 53) % 241).to(torch.uint8)
            for e in range(n_idx)
        ]

        mla_srcs = []
        for e in range(n_mla):
            buf = torch.full((1024, mla_width), 177, dtype=torch.uint8, device="cuda")
            buf[src_rows] = mla_vals[e]
            mla_srcs.append(buf)
        idx_srcs = []
        for e in range(n_idx):
            buf = torch.full((16, page_bytes), 188, dtype=torch.uint8, device="cuda")
            p_id = src_rows // page
            in_p = src_rows % page
            for t in range(tokens):
                p = int(p_id[t].item())
                r = int(in_p[t].item())
                buf[p, r * value_bytes : (r + 1) * value_bytes] = idx_k_vals[e][t]
                s_off = page * value_bytes + r * scale_bytes
                buf[p, s_off : s_off + scale_bytes] = idx_s_vals[e][t]
            idx_srcs.append(buf)

        per_rank_max = (tokens + dcp_size - 1) // dcp_size
        per_slot_bytes = (
            per_rank_max * (n_mla * mla_width + n_idx * (value_bytes + scale_bytes)) + 63
        ) & ~63

        # Test both 8-slot full concurrency and 2-slot ping-pong reuse on GPU.
        for num_slots in (8, 2):
            with self.subTest(num_slots=num_slots):
                pack = StagingBuffer(num_slots * per_slot_bytes, "cuda:0", 0)
                mla_dsts_by_rank = [
                    [
                        torch.full((512, mla_width), 165, dtype=torch.uint8, device="cuda")
                        for _ in range(n_mla)
                    ]
                    for _ in range(dcp_size)
                ]
                idx_dsts_by_rank = [
                    [
                        torch.full((8, page_bytes), 165, dtype=torch.uint8, device="cuda")
                        for _ in range(n_idx)
                    ]
                    for _ in range(dcp_size)
                ]
                all_bufs = (
                    mla_srcs
                    + idx_srcs
                    + [t for lst in mla_dsts_by_rank for t in lst]
                    + [t for lst in idx_dsts_by_rank for t in lst]
                    + [pack.buffer]
                )
                copy_lock = threading.Lock()

                def transfer(session, blocks):
                    def view(ptr, size):
                        for tensor in all_bufs:
                            off = ptr - tensor.data_ptr()
                            if 0 <= off and off + size <= tensor.numel():
                                return tensor.flatten()[off : off + size]
                        raise AssertionError(f"OOB transfer: {ptr}, {size}")

                    # Simulate RDMA copy on a dedicated stream and wait for completion
                    # before returning so slot reuse tests real GPU synchronization.
                    with copy_lock:
                        s = torch.cuda.Stream(device="cuda:0")
                        with torch.cuda.stream(s):
                            for s_ptr, d_ptr, sz in blocks:
                                view(d_ptr, sz).copy_(view(s_ptr, sz))
                        s.synchronize()
                    return 0

                mgr = object.__new__(MooncakeKVManager)
                mgr.is_mla_backend = True
                mgr.is_hybrid_mla_backend = True
                mgr.attn_tp_size = 4
                mgr.pp_size = 1
                mgr.enable_custom_mem_pool = False
                mgr.enable_trace = False
                mgr.enable_deferred_decode_kv_release = False
                mgr.kv_shard_state_peer_only = False
                mgr.layer_split_state_peer_only = False
                mgr.session_lock = threading.Lock()
                mgr.state_layout_rejections = {}
                mgr.failed_sessions = set()
                mgr.session_failures = defaultdict(int)
                mgr.request_status = {99: KVPoll.WaitingForInput}
                mgr.kv_args = SimpleNamespace(
                    page_size=page,
                    kv_layer_ids=list(range(n_mla)),
                    kv_data_ptrs=[x.data_ptr() for x in mla_srcs],
                    num_draft_entries=0,
                    engine_rank=0,
                    state_types=[StateType.DSA],
                    state_layer_ids=[list(range(n_idx))],
                    state_data_ptrs=[[x.data_ptr() for x in idx_srcs]],
                    state_item_lens=[[page_bytes] * n_idx],
                    dsa_index_k_token_bytes=(value_bytes, scale_bytes),
                )
                mgr._dcp_pack_buffers = [pack]
                mgr._transfer_data = transfer
                mgr.validate_aux_buffers = lambda *a, **kw: None
                mgr._get_dsa_cache_transfer_skip_flags = lambda reg: (False, False)
                mgr._poison_unsettled_send = lambda room: None
                mgr.conclude_failure = lambda **kw: (_ for _ in ()).throw(
                    AssertionError(f"unexpected failure: {kw}")
                )
                mgr.conclude_transfer = lambda **kw: None
                mgr.send_aux = lambda *a, **kw: 0
                mgr.maybe_send_extra = lambda *a, **kw: 0
                mgr.decode_kv_args_table = {}

                reqs = []
                for rank in range(dcp_size):
                    sess = f"sess-{rank}"
                    mgr.decode_kv_args_table[sess] = SimpleNamespace(
                        dst_aux_ptrs=[0x1000],
                        dst_aux_item_lens=[8],
                        requires_dcp_relayout=True,
                        dcp_token_item_lens=[mla_width] * n_mla,
                        dst_kv_ptrs=[x.data_ptr() for x in mla_dsts_by_rank[rank]],
                        dst_kv_item_lens=[page * mla_width] * n_mla,
                        dst_kv_layer_ids=list(range(n_mla)),
                        dst_dcp_size=dcp_size,
                        dst_dcp_rank=rank,
                        dst_draft_rows_dcp_collapsed=False,
                        dst_tp_rank=rank,
                        dst_attn_tp_size=dcp_size,
                        dst_state_layer_ids=[list(range(n_idx))],
                        dst_state_data_ptrs=[[x.data_ptr() for x in idx_dsts_by_rank[rank]]],
                        dst_state_item_lens=[[page_bytes] * n_idx],
                    )
                    reqs.append(
                        SimpleNamespace(
                            is_dummy=False,
                            mooncake_session_id=sess,
                            dst_kv_indices=dst_pages,
                            dst_device_kv_indices=None,
                            decode_prefix_len=0,
                            room=99,
                            endpoint="127.0.0.1",
                            dst_port=21000 + rank,
                            required_dst_info_num=dcp_size,
                        )
                    )

                kv_chunk = SimpleNamespace(
                    room=99,
                    prefill_kv_indices=src_pages,
                    index_slice=slice(0, len(src_pages)),
                    num_kv_tokens=tokens,
                    is_last_chunk=False,
                    state_indices=None,
                    prefill_aux_index=0,
                    trace_ctx=None,
                )

                torch.cuda.synchronize()
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                    handled = mgr._try_send_kvcache_dcp_pipelined(
                        kv_chunk, reqs, executor, worker_index=0
                    )
                self.assertTrue(handled)

                for rank in range(dcp_size):
                    owned = logical[rank::dcp_size]
                    dst_rows = (
                        torch.as_tensor(dst_pages, device="cuda")[
                            owned // (page * dcp_size)
                        ]
                        * page
                        + (owned % (page * dcp_size)) // dcp_size
                    )
                    for e in range(n_mla):
                        torch.testing.assert_close(
                            mla_dsts_by_rank[rank][e][dst_rows],
                            mla_vals[e][owned],
                            rtol=0,
                            atol=0,
                        )
                    for e in range(n_idx):
                        for i, tok_t in enumerate(owned.tolist()):
                            dr = int(dst_rows[i].item())
                            dp, din = dr // page, dr % page
                            got_k = idx_dsts_by_rank[rank][e][
                                dp, din * value_bytes : (din + 1) * value_bytes
                            ]
                            got_s = idx_dsts_by_rank[rank][e][
                                dp,
                                page * value_bytes
                                + din * scale_bytes : page * value_bytes
                                + (din + 1) * scale_bytes,
                            ]
                            torch.testing.assert_close(
                                got_k, idx_k_vals[e][tok_t], rtol=0, atol=0
                            )
                            torch.testing.assert_close(
                                got_s, idx_s_vals[e][tok_t], rtol=0, atol=0
                            )

    def test_copy_mla_rows_into_pack_single_row_and_empty(self):
        # Triton specializes runtime scalar n==1 as Python int(1), which must
        # not invoke .to(tl.int64). Cover both int32-vectorized and byte paths.
        src = torch.arange(16 * 576, dtype=torch.uint8, device="cuda").view(16, 576)
        row_idx_1 = torch.tensor([7], dtype=torch.int64, device="cuda")
        pack_i32 = torch.zeros(576, dtype=torch.uint8, device="cuda")
        copy_mla_rows_into_pack([src.data_ptr()], row_idx_1, pack_i32, [576])
        torch.testing.assert_close(pack_i32, src[7], rtol=0, atol=0)

        # Unaligned byte width triggers ELEM_BYTES=1 fallback with n==1.
        src_u8 = torch.arange(16 * 577, dtype=torch.uint8, device="cuda").view(16, 577)
        pack_u8 = torch.zeros(577, dtype=torch.uint8, device="cuda")
        copy_mla_rows_into_pack([src_u8.data_ptr()], row_idx_1, pack_u8, [577])
        torch.testing.assert_close(pack_u8, src_u8[7], rtol=0, atol=0)

        # Empty n==0 is a clean no-op.
        empty_idx = torch.empty(0, dtype=torch.int64, device="cuda")
        copy_mla_rows_into_pack([src.data_ptr()], empty_idx, pack_i32, [576])

    def test_try_pack_dcp_src_static_metadata_cache_across_varying_row_counts(self):
        """Cached static GPU metadata with scale_pack_offset=True must produce
        bit-exact packed output as row counts change across repeated calls."""
        from sglang.srt.disaggregation.common.dcp_pack import try_pack_dcp_src

        kv0 = torch.randint(0, 256, (64, 576), dtype=torch.uint8, device="cuda")
        kv1 = torch.randint(0, 256, (64, 576), dtype=torch.uint8, device="cuda")
        kv2 = torch.randint(0, 256, (64, 68), dtype=torch.uint8, device="cuda")
        ptrs = [kv0.data_ptr(), kv1.data_ptr(), kv2.data_ptr()]
        lens = [576, 576, 68]
        pack_buf = StagingBuffer(64 * sum(lens), "cuda:0", 0)

        for rows_list in ([3], [0, 5, 11, 29], [1, 2, 7, 13, 19, 31, 47, 53, 61]):
            src_np = np.array(rows_list, dtype=np.int64)
            packed = try_pack_dcp_src(
                pack_buffer=pack_buf,
                kv_data_ptrs=ptrs,
                src_token_indices=src_np,
                token_item_lens=lens,
                wait_producer=False,
                sync=True,
            )
            self.assertIsNotNone(packed)
            n = len(rows_list)
            raw = pack_buf.buffer[: n * sum(lens)]
            row_t = torch.tensor(rows_list, dtype=torch.long, device="cuda")
            off = 0
            for src_t, width in zip((kv0, kv1, kv2), lens):
                got = raw[off : off + n * width].view(n, width)
                torch.testing.assert_close(got, src_t[row_t], rtol=0, atol=0)
                off += n * width
        self.assertEqual(len(pack_buf._dcp_static_meta_cache), 1)


if __name__ == "__main__":
    unittest.main()
