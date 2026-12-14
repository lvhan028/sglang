import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.dcp_pack import (
    dcp_pack_buffer_bytes,
    init_dcp_pack_buffers,
)
from sglang.srt.disaggregation.common.utils import build_dcp_token_transfer_plan
from sglang.srt.disaggregation.nixl.conn import NixlKVManager, NixlKVSender
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _plan(*, src, dst, page_size, dcp_size, dcp_rank, **kwargs):
    return build_dcp_token_transfer_plan(
        np.asarray(src, dtype=np.int32),
        np.asarray(dst, dtype=np.int32),
        physical_page_size=page_size,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        **kwargs,
    )


class TestDcpCollapsedDraftPlan(CustomTestCase):
    def test_collapsed_draft_takes_the_target_rows(self):
        plan = _plan(
            src=[5, 2, 11, 4],
            dst=[7],
            page_size=2,
            dcp_size=4,
            dcp_rank=2,
            num_kv_tokens=8,
            draft_rows_collapsed=True,
        )
        self.assertEqual(plan.target_src_token_indices.tolist(), [4, 8])
        self.assertEqual(plan.target_dst_token_indices.tolist(), [14, 15])
        self.assertEqual(plan.draft_src_token_indices.tolist(), [4, 8])
        self.assertEqual(plan.draft_dst_token_indices.tolist(), [14, 15])


class TestDcpCachedPrefixSend(CustomTestCase):
    def test_cached_prefix_fits_pack_capacity_and_preserves_pages_and_state(self):
        """Bound DCP sends by the allocation without splitting TP sends on the same worker."""
        total, page_size, token_bytes = 2055, 64, 16
        mgr = object.__new__(NixlKVManager)
        mgr.kv_args = SimpleNamespace(
            kv_item_lens=[page_size * token_bytes],
            num_draft_entries=0,
            page_size=page_size,
            gpu_id=0,
            state_types=[StateType.MAMBA],
            dsa_index_k_token_bytes=None,
            state_sub_pools=[None],
        )
        mgr._dcp_pack_buffers = None
        mgr._dcp_pack_max_tokens = None
        mgr.transfer_queues = [None]
        mgr._register_staging_memory = Mock()
        mgr.request_status = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._staging_outstanding = {}
        mgr.is_dummy_cp_rank = False
        mgr.enable_all_cp_ranks_for_transfer = False
        mgr.decode_kv_args_table = {
            peer: SimpleNamespace(requires_dcp_relayout=relayout)
            for peer, relayout in (("dcp", True), ("tp", False))
        }

        def allocate(size, *args, **kwargs):
            return SimpleNamespace(get_ptr=lambda: 0x1000, get_size=lambda: size)

        with (
            get_context().override_server_args(chunked_prefill_size=250, device="cuda"),
            patch(
                "sglang.srt.disaggregation.common.staging_handler._get_custom_mem_pool",
                return_value=(None, None),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.StagingBuffer",
                side_effect=allocate,
            ),
        ):
            mgr._init_dcp_pack_buffers_once(dcp_size=4)
        limit = mgr._dcp_pack_buffers[0].get_size() // token_bytes

        for peer, prefix in (("dcp", 0), ("dcp", 256), ("tp", 0), ("tp", 256)):
            with self.subTest(peer=peer, decode_prefix=prefix):
                mgr.transfer_infos = {
                    1: {
                        "dummy": SimpleNamespace(is_dummy=True),
                        peer: SimpleNamespace(is_dummy=False),
                    }
                }
                mgr.add_transfer_request = Mock()
                with get_context().override_server_args(dp_size=1):
                    sender = NixlKVSender(mgr, "unused", 1)
                sender.init((total - prefix + page_size - 1) // page_size, 3)
                req = SimpleNamespace(
                    rid="cached-prefix",
                    kv=SimpleNamespace(req_pool_idx=0),
                    origin_input_ids=[0] * total,
                    extend_end=total,
                    start_send_idx=prefix,
                    disagg_decode_prefix_len=prefix,
                    disagg_kv_sender=sender,
                )
                scheduler = SimpleNamespace(
                    enable_staging=False,
                    token_to_kv_pool_allocator=SimpleNamespace(
                        page_size=page_size,
                        translate_kv_indices_for_transfer=lambda x: x,
                        state_ids=lambda sub_pool: IdSpace(key=(sub_pool, None)),
                        storage=None,
                    ),
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=torch.arange(total).reshape(1, -1),
                        req_index_to_mamba_index_mapping=torch.tensor([17]),
                        state_sub_pool="mamba",
                    ),
                    disagg_metadata_buffers=Mock(),
                    disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=mgr),
                )
                SchedulerDisaggregationPrefillMixin._send_kv_chunk(
                    scheduler, req, last_chunk=True
                )
                calls = mgr.add_transfer_request.call_args_list
                token_counts = [c.kwargs["num_kv_tokens"] for c in calls]
                if peer == "dcp":
                    self.assertLessEqual(max(token_counts), limit)
                else:
                    self.assertEqual(len(calls), 1)
                self.assertEqual(sum(token_counts), total - prefix)
                np.testing.assert_array_equal(
                    np.concatenate([c.args[1] for c in calls]),
                    np.arange(prefix // 64, 33),
                )
                page_offset = 0
                for call in calls:
                    pages = len(call.args[1])
                    self.assertEqual(
                        call.args[2], slice(page_offset, page_offset + pages)
                    )
                    page_offset += pages
                self.assertEqual(
                    [c.args[3] for c in calls], [False] * (len(calls) - 1) + [True]
                )
                self.assertTrue(
                    all(c.kwargs["state_indices"] is None for c in calls[:-1])
                )
                self.assertEqual(int(calls[-1].kwargs["state_indices"][0][0]), 17)


class TestHostTensorIndicesEvent(CustomTestCase):
    def test_indices_event_comes_from_the_scheduler_device_module(self):
        """The D2H indices event is created and recorded on the scheduler's device.

        A sender that takes host-tensor indices gets a pinned host copy plus an
        event the transfer worker waits on. Building that event with torch.cuda
        crashes every non-CUDA prefill scheduler on its first KV send.
        """
        page_size, total = 64, 128
        stream = object()

        class _Event:
            def record(self, recorded_on):
                self.recorded_on = recorded_on

        sender = SimpleNamespace(
            supports_host_tensor_indices=True,
            kv_mgr=SimpleNamespace(
                enable_all_cp_ranks_for_transfer=False, kv_shard_size=1
            ),
            get_max_transfer_tokens=lambda: None,
            should_send_kv_chunk=lambda num_pages, is_last: True,
            send=Mock(),
        )
        req = SimpleNamespace(
            rid="host-indices",
            kv=SimpleNamespace(req_pool_idx=0, cache_protected_len=total),
            skip_radix_cache_insert=False,
            origin_input_ids=[0] * total,
            extend_end=total,
            start_send_idx=0,
            disagg_decode_prefix_len=0,
            disagg_kv_sender=sender,
        )
        scheduler = SimpleNamespace(
            enable_staging=False,
            tree_cache=SimpleNamespace(supports_prefix_sharing=lambda: True),
            device_module=SimpleNamespace(Event=_Event, current_stream=lambda: stream),
            token_to_kv_pool_allocator=SimpleNamespace(
                page_size=page_size,
                translate_kv_indices_for_transfer=lambda x: x,
                storage=None,
            ),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(total).reshape(1, -1)
            ),
        )
        real_empty = torch.empty

        def empty_unpinned(*args, pin_memory=False, **kwargs):
            # Pinned host memory needs an accelerator, which the CPU runner lacks.
            return real_empty(*args, **kwargs)

        with patch("torch.empty", side_effect=empty_unpinned):
            SchedulerDisaggregationPrefillMixin._send_kv_chunk(
                scheduler, req, last_chunk=False
            )

        event = sender.send.call_args.kwargs["indices_event"]
        self.assertIsInstance(event, _Event)
        self.assertIs(event.recorded_on, stream)
        np.testing.assert_array_equal(sender.send.call_args.args[0], [0, 1])

    def test_sharded_sender_gets_completed_indices_before_filtering(self):
        # CP-TP sharing does not set enable_all_cp_ranks_for_transfer. Shard
        # filtering still runs in send(), before a worker could wait for D2H.
        page_size, total = 64, 5
        manager = SimpleNamespace(
            enable_all_cp_ranks_for_transfer=False,
            kv_shard_size=4,
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[]),
        )
        sender = SimpleNamespace(
            supports_host_tensor_indices=True,
            kv_mgr=manager,
            get_max_transfer_tokens=lambda: None,
            should_send_kv_chunk=lambda num_pages, is_last: True,
            send=Mock(),
        )
        req = SimpleNamespace(
            rid="sharded-host-indices",
            kv=SimpleNamespace(req_pool_idx=0),
            origin_input_ids=[0] * total,
            extend_end=total,
            start_send_idx=0,
            disagg_kv_sender=sender,
        )
        scheduler = SimpleNamespace(
            enable_staging=False,
            token_to_kv_pool_allocator=SimpleNamespace(
                page_size=page_size,
                translate_kv_indices_for_transfer=lambda x: x,
                storage=None,
            ),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(5 * page_size, 5 * page_size + total).reshape(
                    1, -1
                )
            ),
            disagg_metadata_buffers=Mock(),
            disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=manager),
            disagg_prefill_pending_chunk_rids=set(),
        )
        with patch(
            "sglang.srt.disaggregation.prefill.async_d2h",
            side_effect=AssertionError("shard filtering cannot read an async copy"),
        ):
            SchedulerDisaggregationPrefillMixin._send_kv_chunk(
                scheduler, req, last_chunk=True
            )
        self.assertIsInstance(sender.send.call_args.args[0], np.ndarray)
        np.testing.assert_array_equal(sender.send.call_args.args[0], [5])
        self.assertNotIn("indices_event", sender.send.call_args.kwargs)


class TestDcpPackBufferBytes(CustomTestCase):
    def test_sizes_fixed_regions_for_each_dcp_rank(self):
        self.assertEqual(
            dcp_pack_buffer_bytes(
                [64 * 16, 64 * 16],
                page_size=64,
                max_tokens=10,
                dcp_size=4,
            ),
            4 * 3 * (16 + 16),
        )

    def test_rejects_invalid_item_lens(self):
        with self.assertRaisesRegex(ValueError, "at least one page"):
            dcp_pack_buffer_bytes([0], page_size=64, max_tokens=8)
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            dcp_pack_buffer_bytes([100], page_size=64, max_tokens=8)


class TestInitDcpPackBuffers(CustomTestCase):
    """The pack kernel is Triton-only: a non-CUDA device must get no buffers
    (per-token fallback) rather than crash, and an indexed "cuda:N" device must
    still get them, not silently fall back."""

    _KV_ARGS = SimpleNamespace(
        kv_item_lens=[64 * 16],
        page_size=64,
        num_draft_entries=0,
        gpu_id=3,
        dsa_index_k_token_bytes=None,
    )

    def test_non_triton_device_gets_no_buffers(self):
        register_fn = Mock()
        with patch(
            "sglang.srt.disaggregation.common.dcp_pack.StagingBuffer"
        ) as staging_buffer:
            buffers = init_dcp_pack_buffers(
                register_fn, self._KV_ARGS, 2, 4, 64, device_type="xpu"
            )

        self.assertEqual(buffers, [])
        staging_buffer.assert_not_called()
        register_fn.assert_not_called()

    def test_cuda_buffers_use_the_bare_device_type_and_gpu_id(self):
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.StagingBuffer"
            ) as staging_buffer,
            patch(
                "sglang.srt.disaggregation.common.staging_handler._get_custom_mem_pool",
                return_value=(None, None),
            ),
        ):
            buffers = init_dcp_pack_buffers(
                Mock(), self._KV_ARGS, 2, 4, 64, device_type="cuda:0"
            )

        self.assertEqual(len(buffers), 2)
        self.assertEqual(staging_buffer.call_args.args[1], "cuda:3")


class TestTryDcpPack(CustomTestCase):
    def test_try_pack_uses_requested_region_and_dense_indices(self):
        """A gather must fit its rank region even when the total buffer has space."""
        dim = 4
        kv = torch.arange(16 * dim, dtype=torch.float32).view(16, 1, dim)
        item_len = int(kv[0].nbytes)
        pack = torch.zeros(8 * item_len, dtype=torch.uint8)
        gather_stream = Mock()
        buf = type(
            "Buf",
            (),
            {
                "buffer": pack,
                "fits": lambda self, n: n <= pack.numel(),
                "get_ptr": lambda self: 0x1000,
                "get_size": lambda self: pack.numel(),
                "get_gather_stream": lambda self: gather_stream,
                "producer_stream": lambda self: Mock(),
            },
        )()
        src = np.array([1, 5, 9, 13], dtype=np.int64)
        pack_offset = 4 * item_len
        mgr = object.__new__(NixlKVManager)
        mgr.kv_args = SimpleNamespace(kv_data_ptrs=[kv.data_ptr()], num_draft_entries=0)
        dst = SimpleNamespace(
            dst_dcp_rank=1, dst_dcp_size=2, dcp_token_item_lens=[item_len]
        )
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.device_stream_context",
                return_value=nullcontext(),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.copy_mla_rows_into_pack"
            ) as copy_mock,
        ):
            packed = mgr._pack_dcp_rank_once(buf, dst, src, {})
            dst.dst_dcp_size = 4
            overflow = mgr._pack_dcp_rank_once(buf, dst, src, {})

        self.assertIsNone(overflow)
        gather_stream.synchronize.assert_called_once_with()
        self.assertIsNotNone(packed)
        ptrs, indices = packed
        self.assertEqual(ptrs, [0x1000 + pack_offset])
        np.testing.assert_array_equal(indices, np.arange(4))
        pack_view = copy_mock.call_args.args[2]
        self.assertEqual(pack_view.storage_offset(), pack_offset)
        self.assertEqual(pack_view.numel(), src.size * item_len)

    def test_group_concurrent_contiguous_ranges_matches_legacy(self):
        from sglang.srt.disaggregation.common.utils import (
            group_concurrent_contiguous,
            group_concurrent_contiguous_ranges,
        )

        cases = [
            (np.array([], dtype=np.int64), np.array([], dtype=np.int64)),
            (np.array([7], dtype=np.int64), np.array([3], dtype=np.int64)),
            (np.arange(10, dtype=np.int64), np.arange(20, 30, dtype=np.int64)),
            (
                np.array([0, 1, 2, 5, 6, 9], dtype=np.int64),
                np.array([10, 11, 12, 13, 14, 20], dtype=np.int64),
            ),
            (
                np.arange(8, dtype=np.int64),
                np.array([0, 1, 2, 68, 69, 70, 71, 200], dtype=np.int64),
            ),
        ]
        for src, dst in cases:
            sg, dg = group_concurrent_contiguous(src, dst)
            ss, ds, ls = group_concurrent_contiguous_ranges(src, dst)
            self.assertEqual(ss, [g[0] for g in sg])
            self.assertEqual(ds, [g[0] for g in dg])
            self.assertEqual(ls, [len(g) for g in sg])
            if np.array_equal(src, np.arange(dst.size, dtype=np.int64)):
                ss2, ds2, ls2 = group_concurrent_contiguous_ranges(None, dst)
                self.assertEqual((ss2, ds2, ls2), (ss, ds, ls))

    def test_build_dcp_plan_include_draft_false_skips_draft_arrays(self):
        src_pages = np.array([4, 1, 7], dtype=np.int32)
        dst_pages = np.array([2, 5], dtype=np.int32)
        full = build_dcp_token_transfer_plan(
            src_pages,
            dst_pages,
            physical_page_size=64,
            dcp_size=8,
            dcp_rank=3,
            num_kv_tokens=150,
            include_draft=True,
        )
        no_draft = build_dcp_token_transfer_plan(
            src_pages,
            dst_pages,
            physical_page_size=64,
            dcp_size=8,
            dcp_rank=3,
            num_kv_tokens=150,
            include_draft=False,
        )
        np.testing.assert_array_equal(
            no_draft.target_src_token_indices, full.target_src_token_indices
        )
        np.testing.assert_array_equal(
            no_draft.target_dst_token_indices, full.target_dst_token_indices
        )
        self.assertEqual(no_draft.draft_src_token_indices.size, 0)
        self.assertEqual(no_draft.draft_dst_token_indices.size, 0)


class TestMooncakePipelinedDcpSend(CustomTestCase):
    """CPU unit tests for MooncakeKVManager._try_send_kvcache_dcp_pipelined."""

    def _make_manager_and_reqs(self, dcp_size=8, pack_capacity_slots=8, fail_rank=None):
        import threading
        from collections import defaultdict

        from sglang.srt.disaggregation.mooncake.conn import (
            KVPoll,
            MooncakeKVManager,
        )

        page_size = 64
        token_bytes = 16
        n_layers = 2
        total_tokens = 256
        src_pages = np.array([2, 0, 5, 1], dtype=np.int32)
        dst_pages = np.array([3], dtype=np.int32)

        # Allocate host backing buffers so transfer checks stay purely on CPU.
        src_tensors = [
            torch.arange(512 * token_bytes, dtype=torch.uint8).reshape(512, token_bytes)
            for _ in range(n_layers)
        ]
        per_rank_tokens = total_tokens // dcp_size
        slot_bytes = (per_rank_tokens * n_layers * token_bytes + 63) & ~63
        pack_tensor = torch.zeros(pack_capacity_slots * slot_bytes, dtype=torch.uint8)
        gather_stream = Mock()
        pack_buf = SimpleNamespace(
            buffer=pack_tensor,
            fits=lambda n: n <= pack_tensor.numel(),
            get_ptr=lambda: pack_tensor.data_ptr(),
            get_size=lambda: pack_tensor.numel(),
            get_gather_stream=lambda: gather_stream,
            producer_stream=lambda: Mock(),
        )

        mgr = object.__new__(MooncakeKVManager)
        mgr.kv_args = SimpleNamespace(
            page_size=page_size,
            kv_layer_ids=list(range(n_layers)),
            kv_data_ptrs=[t.data_ptr() for t in src_tensors],
            num_draft_entries=0,
            engine_rank=0,
            state_types=[],
            state_layer_ids=[],
            state_data_ptrs=[],
            state_item_lens=[],
            dsa_index_k_token_bytes=None,
        )
        mgr._dcp_pack_buffers = [pack_buf]
        mgr.enable_custom_mem_pool = False
        mgr.enable_trace = False
        mgr.enable_deferred_decode_kv_release = False
        mgr.kv_shard_state_peer_only = False
        mgr.layer_split_state_peer_only = False
        mgr.session_lock = threading.Lock()
        mgr.state_layout_rejections = {}
        mgr.failed_sessions = set()
        mgr.session_failures = defaultdict(int)
        mgr.request_status = {42: KVPoll.WaitingForInput}
        mgr.decode_kv_args_table = {}
        mgr.validate_aux_buffers = Mock()
        mgr._get_dsa_cache_transfer_skip_flags = Mock(return_value=(False, False))
        mgr._poison_unsettled_send = Mock()
        mgr.conclude_failure = Mock()
        mgr.conclude_transfer = Mock()
        mgr.send_aux = Mock(return_value=0)
        mgr.maybe_send_extra = Mock(return_value=0)
        mgr.update_status = Mock()

        reqs = []
        dst_ptrs_by_session = {}
        for r in range(dcp_size):
            sess = f"decode-rank-{r}"
            dst_ptrs = [0x10000000 + r * 0x100000 + l * 0x10000 for l in range(n_layers)]
            dst_ptrs_by_session[sess] = dst_ptrs
            mgr.decode_kv_args_table[sess] = SimpleNamespace(
                dst_aux_ptrs=[0x9000],
                dst_aux_item_lens=[8],
                requires_dcp_relayout=True,
                dcp_token_item_lens=[token_bytes] * n_layers,
                dst_kv_ptrs=dst_ptrs,
                dst_kv_item_lens=[page_size * token_bytes] * n_layers,
                dst_kv_layer_ids=list(range(n_layers)),
                dst_dcp_size=dcp_size,
                dst_dcp_rank=r,
                dst_draft_rows_dcp_collapsed=False,
                dst_tp_rank=r,
                dst_attn_tp_size=dcp_size,
                dst_state_layer_ids=[],
                dst_state_data_ptrs=[],
                dst_state_item_lens=[],
            )
            reqs.append(
                SimpleNamespace(
                    is_dummy=False,
                    mooncake_session_id=sess,
                    dst_kv_indices=dst_pages,
                    dst_device_kv_indices=None,
                    decode_prefix_len=0,
                    room=42,
                    endpoint="127.0.0.1",
                    dst_port=20000 + r,
                    required_dst_info_num=dcp_size,
                )
            )

        kv_chunk = SimpleNamespace(
            room=42,
            prefill_kv_indices=src_pages,
            index_slice=slice(0, len(src_pages)),
            num_kv_tokens=total_tokens,
            is_last_chunk=True,
            state_indices=[[7]],
            prefill_aux_index=0,
            trace_ctx=None,
        )
        return mgr, kv_chunk, reqs, pack_buf, slot_bytes

    def test_pipelined_8_slots_and_2_slot_pingpong_overlap_and_disjoint_slots(self):
        import concurrent.futures
        import threading
        import time

        for cap_slots in (8, 2):
            with self.subTest(cap_slots=cap_slots):
                mgr, kv_chunk, reqs, pack_buf, slot_bytes = self._make_manager_and_reqs(
                    dcp_size=8, pack_capacity_slots=cap_slots
                )
                pack_base = pack_buf.get_ptr()
                active_rdma = 0
                max_concurrent_rdma = 0
                active_slots = set()
                slot_collisions = 0
                rdma_sessions = []
                lock = threading.Lock()

                def fake_transfer(session_id, blocks):
                    nonlocal active_rdma, max_concurrent_rdma, slot_collisions
                    slots_used = {
                        (src_ptr - pack_base) // slot_bytes for src_ptr, _, _ in blocks
                    }
                    self.assertEqual(len(slots_used), 1)
                    slot = next(iter(slots_used))
                    with lock:
                        if slot in active_slots:
                            slot_collisions += 1
                        active_slots.add(slot)
                        active_rdma += 1
                        max_concurrent_rdma = max(max_concurrent_rdma, active_rdma)
                        rdma_sessions.append((session_id, slot, len(blocks)))
                    time.sleep(0.015)
                    with lock:
                        active_slots.remove(slot)
                        active_rdma -= 1
                    return 0

                mgr._transfer_data = fake_transfer
                with (
                    patch(
                        "sglang.srt.disaggregation.common.dcp_pack.device_stream_context",
                        return_value=nullcontext(),
                    ),
                    patch(
                        "sglang.srt.disaggregation.common.dcp_pack.copy_mla_rows_into_pack"
                    ) as copy_mock,
                    concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor,
                ):
                    handled = mgr._try_send_kvcache_dcp_pipelined(
                        kv_chunk, reqs, executor, worker_index=0
                    )

                self.assertTrue(handled)
                self.assertEqual(copy_mock.call_count, 8)
                self.assertEqual(len(rdma_sessions), 8)
                self.assertEqual(slot_collisions, 0)
                # Both 8-slot and 2-slot ping-pong must overlap at least 2 RDMA transfers.
                self.assertGreaterEqual(max_concurrent_rdma, 2)
                # Never called serial gather_stream.synchronize() on pipelined path.
                pack_buf.get_gather_stream().synchronize.assert_not_called()
                # Last chunk sent state + aux + concluded transfer once for all 8 peers.
                self.assertEqual(mgr.maybe_send_extra.call_count, 8)
                self.assertEqual(mgr.send_aux.call_count, 8)
                mgr.conclude_transfer.assert_called_once()
                mgr.conclude_failure.assert_not_called()

    def test_pipelined_kv_failure_fails_fast_before_state_and_aux(self):
        import concurrent.futures

        mgr, kv_chunk, reqs, pack_buf, _ = self._make_manager_and_reqs(
            dcp_size=4, pack_capacity_slots=4
        )

        def failing_transfer(session_id, blocks):
            return -1 if session_id in ("decode-rank-1", "decode-rank-3") else 0

        mgr._transfer_data = failing_transfer
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.device_stream_context",
                return_value=nullcontext(),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.copy_mla_rows_into_pack"
            ),
            concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor,
        ):
            handled = mgr._try_send_kvcache_dcp_pipelined(
                kv_chunk, reqs, executor, worker_index=0
            )

        self.assertTrue(handled)
        self.assertEqual(mgr.failed_sessions, {"decode-rank-1", "decode-rank-3"})
        mgr._poison_unsettled_send.assert_called_once_with(42)
        mgr.conclude_failure.assert_called_once()
        mgr.maybe_send_extra.assert_not_called()
        mgr.send_aux.assert_not_called()
        mgr.conclude_transfer.assert_not_called()

    def test_pipelined_falls_back_when_single_slot_or_draft_present(self):
        import concurrent.futures

        mgr, kv_chunk, reqs, _, _ = self._make_manager_and_reqs(
            dcp_size=4, pack_capacity_slots=1
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            self.assertFalse(
                mgr._try_send_kvcache_dcp_pipelined(
                    kv_chunk, reqs, executor, worker_index=0
                )
            )
            mgr2, kv_chunk2, reqs2, _, _ = self._make_manager_and_reqs(
                dcp_size=4, pack_capacity_slots=4
            )
            mgr2.kv_args.num_draft_entries = 1
            self.assertFalse(
                mgr2._try_send_kvcache_dcp_pipelined(
                    kv_chunk2, reqs2, executor, worker_index=0
                )
            )


if __name__ == "__main__":
    unittest.main()
