import concurrent.futures
import ctypes
import unittest
from collections import defaultdict
from queue import SimpleQueue
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, MooncakeKVSender
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

FOREGROUND = TransferIntent.FOREGROUND

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestMooncakeTransferBatching(unittest.TestCase):
    @staticmethod
    def _make_manager(
        side_effect=None, enable_custom_mem_pool=False, max_batch_indices=0
    ):
        engine = MagicMock()
        if side_effect is None:
            engine.batch_transfer_sync.return_value = 0
        else:
            engine.batch_transfer_sync.side_effect = side_effect
        manager = SimpleNamespace(
            engine=engine,
            is_mla_backend=True,
            is_hybrid_mla_backend=False,
            pp_size=1,
            enable_custom_mem_pool=enable_custom_mem_pool,
            custom_mem_pool_type="NVLINK" if enable_custom_mem_pool else None,
            enable_deferred_decode_kv_release=False,
            max_transfer_batch_indices=max_batch_indices,
            get_mla_kv_ptrs_with_pp=MagicMock(
                return_value=([1000, 2000], [5000, 6000], 2)
            ),
        )
        manager._transfer_data = lambda session, blocks: (
            MooncakeKVManager._transfer_data(manager, session, blocks)
        )
        manager._await_transfer_futures = lambda futures: (
            MooncakeKVManager._await_transfer_futures(manager, futures)
        )
        return manager

    @staticmethod
    def _send(
        manager,
        dst_device_data_indices=None,
        dst_device_data_ptrs=None,
    ):
        with concurrent.futures.ThreadPoolExecutor() as executor:
            return MooncakeKVManager._send_kvcache_generic(
                manager,
                mooncake_session_id="session",
                src_data_ptrs=[1000, 2000],
                dst_data_ptrs=[5000, 6000],
                item_lens=[10, 20],
                prefill_data_indices=np.array([0, 1, 2, 3, 4], dtype=np.int32),
                dst_data_indices=np.array([10, 11, 12, 13, 14], dtype=np.int32),
                executor=executor,
                dst_device_data_indices=dst_device_data_indices,
                dst_device_data_ptrs=dst_device_data_ptrs,
            )

    def test_slices_index_arrays_before_forming_transfer_ranges(self):
        manager = self._make_manager(max_batch_indices=2)
        ret = self._send(manager)

        self.assertEqual(ret, 0)
        self.assertEqual(
            manager.engine.batch_transfer_sync.call_args_list,
            [
                call("session", [1000, 2000], [5100, 6200], [20, 40], FOREGROUND),
                call("session", [1020, 2040], [5120, 6240], [20, 40], FOREGROUND),
                call("session", [1040, 2080], [5140, 6280], [10, 20], FOREGROUND),
            ],
        )

    def test_preserves_legacy_single_batch_path_for_short_transfers(self):
        for max_batch_indices in (0, 5, 6):
            with self.subTest(max_batch_indices=max_batch_indices):
                manager = self._make_manager(max_batch_indices=max_batch_indices)
                ret = self._send(manager)

                self.assertEqual(ret, 0)
                manager.engine.batch_transfer_sync.assert_called_once_with(
                    "session",
                    [1000, 2000],
                    [5100, 6200],
                    [50, 100],
                    FOREGROUND,
                )

    def test_stops_after_first_failed_index_batch(self):
        manager = self._make_manager(side_effect=[0, -1], max_batch_indices=2)
        ret = self._send(manager)

        self.assertEqual(ret, -1)
        self.assertEqual(manager.engine.batch_transfer_sync.call_count, 2)

    def test_uses_device_page_indices_in_batched_path(self):
        manager = self._make_manager(max_batch_indices=2)
        ret = self._send(
            manager,
            dst_device_data_indices=np.array([20, 21, 22, 23, 24], dtype=np.int32),
            dst_device_data_ptrs={6000},
        )

        self.assertEqual(ret, 0)
        self.assertEqual(
            manager.engine.batch_transfer_sync.call_args_list,
            [
                call("session", [1000, 2000], [5100, 6400], [20, 40], FOREGROUND),
                call("session", [1020, 2040], [5120, 6440], [20, 40], FOREGROUND),
                call("session", [1040, 2080], [5140, 6480], [10, 20], FOREGROUND),
            ],
        )

    def test_preserves_one_transfer_per_layer_for_custom_mem_pool(self):
        manager = self._make_manager(enable_custom_mem_pool=True, max_batch_indices=2)
        ret = self._send(manager)

        self.assertEqual(ret, 0)
        self.assertEqual(manager.engine.batch_transfer_sync.call_count, 2)
        manager.engine.batch_transfer_sync.assert_has_calls(
            [
                call("session", [1000], [5100], [50], FOREGROUND),
                call("session", [2000], [6200], [100], FOREGROUND),
            ],
            any_order=True,
        )


class TestMiniMaxStateTransfer(CustomTestCase):
    def test_index_truncates_but_dense_rejects_mismatched_page_lists(self):
        """Legacy index transfers copy the common prefix; incomplete dense KV must fail."""

        def copy_bytes(session, sources, destinations, lengths, intent=None):
            for src, dst, length in zip(sources, destinations, lengths, strict=True):
                ctypes.memmove(dst, src, length)
            return 0

        for state in (StateType.MINIMAX_INDEX_K, StateType.MINIMAX_DENSE_KV):
            for src_pages, dst_pages in (([1], [0]), ([1, 2], [0]), ([1], [0, 2])):
                with self.subTest(state=state, src=src_pages, dst=dst_pages):
                    src = np.arange(3, dtype=np.int32)
                    dst = np.full(3, -1, dtype=np.int32)
                    manager = MooncakeKVManager.__new__(MooncakeKVManager)
                    manager.kv_args = SimpleNamespace(
                        state_types=[state],
                        state_data_ptrs=[[src.ctypes.data]],
                        state_item_lens=[[src.itemsize]],
                        state_dim_per_tensor=[[]],
                        state_layer_ids=[[]],
                    )
                    manager.engine = SimpleNamespace(batch_transfer_sync=copy_bytes)
                    manager.pp_size = manager.attn_tp_size = 1
                    manager.is_mla_backend = manager.is_hybrid_mla_backend = False
                    manager.enable_custom_mem_pool = False
                    manager.max_transfer_batch_indices = 0
                    peer = SimpleNamespace(
                        dst_state_data_ptrs=[[dst.ctypes.data]],
                        dst_state_item_lens=[[dst.itemsize]],
                        dst_state_dim_per_tensor=[[]],
                        dst_state_layer_ids=[[]],
                        dst_attn_tp_size=1,
                    )
                    kwargs = dict(
                        req=SimpleNamespace(
                            mooncake_session_id="cpu", dst_state_indices=[dst_pages]
                        ),
                        prefill_state_indices=[src_pages],
                        executor=None,
                        target_rank_registration_info=peer,
                    )
                    if state == StateType.MINIMAX_DENSE_KV and len(src_pages) != len(
                        dst_pages
                    ):
                        with self.assertRaisesRegex(
                            RuntimeError, "state index length mismatch"
                        ):
                            manager.maybe_send_extra(**kwargs)
                        np.testing.assert_array_equal(dst, [-1, -1, -1])
                    else:
                        self.assertEqual(manager.maybe_send_extra(**kwargs), 0)
                        np.testing.assert_array_equal(dst, [1, -1, -1])


class TestDcpDraftHeadTransfer(unittest.TestCase):
    def test_transfers_draft_heads_to_logical_destination_rows(self):
        for src_tp, dst_tp in ((4, 8), (8, 4), (8, 8), (4, 32), (32, 4)):
            for custom_pool in (False, True):
                for batch_size in (0, 37):
                    with self.subTest(
                        src_tp=src_tp,
                        dst_tp=dst_tp,
                        custom_pool=custom_pool,
                        batch_size=batch_size,
                    ):
                        self._check_transfer(src_tp, dst_tp, custom_pool, batch_size)

    def test_rejects_pure_mla_with_unequal_draft_head_widths(self):
        for src_tp, dst_tp in ((4, 8), (8, 4)):
            with self.subTest(src_tp=src_tp, dst_tp=dst_tp):
                with self.assertRaisesRegex(ValueError, "dummy prefill senders"):
                    self._check_transfer(src_tp, dst_tp, False, 37, pure_mla=True)

    def test_sliced_draft_stops_after_failed_batch(self):
        self._check_transfer(4, 8, False, 37, fail_draft=True)

    def _check_transfer(
        self, src_tp, dst_tp, custom_pool, batch_size, fail_draft=False, pure_mla=False
    ):
        page_size, tokens, heads, head_bytes = 64, 249, 16, 4
        src_width, dst_width = (
            max(1, heads // src_tp) * head_bytes,
            max(1, heads // dst_tp) * head_bytes,
        )
        src_pages = np.array([1, 3, 4, 7], dtype=np.int32)
        logical = np.arange(tokens)
        src_rows = src_pages[logical // page_size] * page_size + logical % page_size
        expected = (
            np.arange(tokens * heads * head_bytes, dtype=np.int64)
            .reshape(tokens, heads, head_bytes)
            .astype(np.uint8)
        )
        for dst_rank in range(dst_tp):
            dst_buffers = {
                base: np.zeros(16384 * max(8, dst_width), dtype=np.uint8)
                for base in (1000000, 2000000, 3000000, 4000000)
            }
            source_ranks = (
                range(dst_rank * src_tp // dst_tp, (dst_rank + 1) * src_tp // dst_tp)
                if src_tp >= dst_tp
                else [dst_rank * src_tp // dst_tp]
            )
            for src_rank in source_ranks:
                src_head_start = (src_rank // max(1, src_tp // heads)) * max(
                    1, heads // src_tp
                )
                source = np.zeros(1024 * src_width, dtype=np.uint8)
                source.reshape(-1, src_width)[src_rows] = expected[
                    :, src_head_start : src_head_start + max(1, heads // src_tp)
                ].reshape(tokens, src_width)
                target = np.zeros(1024 * 8, dtype=np.uint8)
                target.reshape(-1, 8)[src_rows] = (
                    np.arange(tokens * 8).reshape(tokens, 8).astype(np.uint8)
                )
                src_buffers = {10000: target, 100000: source, 200000: source}

                failed_batches = []

                def transfer(
                    session, blocks, src_buffers=src_buffers, dst_buffers=dst_buffers
                ):
                    draft_blocks = [block for block in blocks if block[1] >= 3000000]
                    if fail_draft and draft_blocks:
                        failed_batches.append(draft_blocks)
                        return 17
                    if batch_size and src_width != dst_width:
                        self.assertLessEqual(
                            len(draft_blocks), batch_size * (1 if custom_pool else 2)
                        )
                    for src, dst, size in blocks:
                        src_base = max(base for base in src_buffers if base <= src)
                        dst_base = max(base for base in dst_buffers if base <= dst)
                        dst_buffers[dst_base][
                            dst - dst_base : dst - dst_base + size
                        ] = src_buffers[src_base][
                            src - src_base : src - src_base + size
                        ]
                    return 0

                manager = SimpleNamespace(
                    is_mla_backend=pure_mla,
                    kv_args=SimpleNamespace(
                        page_size=page_size,
                        kv_layer_ids=[47, 93, 93],
                        kv_data_ptrs=[10000, 100000, 200000],
                        num_draft_entries=2,
                        engine_rank=src_rank + 2 * src_tp,
                    ),
                    attn_tp_size=src_tp,
                    max_transfer_batch_indices=batch_size,
                    enable_custom_mem_pool=custom_pool,
                    _transfer_data=transfer,
                    _await_transfer_futures=lambda futures: max(
                        f.result() for f in futures
                    ),
                )
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    result = MooncakeKVManager.send_kvcache_dcp(
                        manager,
                        "session",
                        src_pages,
                        [1000000, 2000000, 3000000, 4000000],
                        np.array([2], dtype=np.int32),
                        dcp_token_item_lens=[8, src_width, src_width],
                        dst_dcp_size=dst_tp,
                        dst_dcp_rank=dst_rank,
                        src_page_offset=0,
                        decode_prefix_len=0,
                        num_kv_tokens=tokens,
                        executor=executor,
                        dst_layer_ids=[3, 47, 93, 93],
                        dst_kv_item_lens=[
                            page_size * 8,
                            page_size * 8,
                            page_size * dst_tp * dst_width,
                            page_size * dst_tp * dst_width,
                        ],
                        dst_tp_rank=dst_rank,
                        dst_attn_tp_size=dst_tp,
                    )
                if fail_draft:
                    self.assertEqual(result, 17)
                    self.assertEqual(len(failed_batches), 1)
                    return
                self.assertEqual(result, 0)
            dst_head_start = (dst_rank // max(1, dst_tp // heads)) * max(
                1, heads // dst_tp
            )
            for base in (3000000, 4000000):
                actual = dst_buffers[base].reshape(-1, dst_width)[
                    2 * page_size * dst_tp + logical
                ]
                np.testing.assert_array_equal(
                    actual,
                    expected[
                        :,
                        dst_head_start : dst_head_start + max(1, heads // dst_tp),
                    ].reshape(tokens, dst_width),
                )
            owned = np.arange(dst_rank, tokens, dst_tp)
            actual_target = dst_buffers[2000000].reshape(-1, 8)[
                2 * page_size + owned // dst_tp
            ]
            np.testing.assert_array_equal(
                actual_target,
                np.arange(tokens * 8).reshape(tokens, 8).astype(np.uint8)[owned],
            )
            self.assertFalse(dst_buffers[1000000].any())


class TestDcpDsaIndexKTransfer(unittest.TestCase):
    def test_moves_keys_and_scales_to_owner_rows(self):
        page_size, value_bytes, scale_bytes, dcp = 64, 8, 4, 8
        page_bytes = page_size * (value_bytes + scale_bytes)
        tokens = 300
        src_pages = np.array([1, 3, 4, 7, 9], dtype=np.int32)
        logical = np.arange(tokens)
        src_rows = src_pages[logical // page_size] * page_size + logical % page_size
        keys = (np.arange(tokens * value_bytes) % 251).astype(np.uint8)
        keys = keys.reshape(tokens, value_bytes)
        scales = (np.arange(tokens * scale_bytes) % 241 + 1).astype(np.uint8)
        scales = scales.reshape(tokens, scale_bytes)

        def write(buf, rows, k, sc):
            pages = buf.reshape(-1, page_bytes)
            for row, key, scale in zip(rows, k, sc):
                page, off = divmod(int(row), page_size)
                pages[page, off * value_bytes : (off + 1) * value_bytes] = key
                start = page_size * value_bytes + off * scale_bytes
                pages[page, start : start + scale_bytes] = scale

        for dst_rank in range(dcp):
            with self.subTest(dst_rank=dst_rank):
                layers = {500000: None, 600000: None}
                src_buffers = {10000: np.zeros(1024 * 8, dtype=np.uint8)}
                for base in layers:
                    src = np.zeros(16 * page_bytes, dtype=np.uint8)
                    write(src, src_rows, keys, scales)
                    src_buffers[base] = src
                dst_buffers = {
                    base: np.zeros(8 * page_bytes, dtype=np.uint8)
                    for base in (1000000, 5000000, 6000000)
                }

                def transfer(session, blocks):
                    for src, dst, size in blocks:
                        src_base = max(b for b in src_buffers if b <= src)
                        dst_base = max(b for b in dst_buffers if b <= dst)
                        dst_buffers[dst_base][
                            dst - dst_base : dst - dst_base + size
                        ] = src_buffers[src_base][
                            src - src_base : src - src_base + size
                        ]
                    return 0

                manager = SimpleNamespace(
                    is_mla_backend=False,
                    kv_args=SimpleNamespace(
                        page_size=page_size,
                        kv_layer_ids=[],
                        kv_data_ptrs=[10000],
                        num_draft_entries=0,
                        engine_rank=0,
                        dsa_index_k_token_bytes=(value_bytes, scale_bytes),
                    ),
                    attn_tp_size=8,
                    max_transfer_batch_indices=0,
                    enable_custom_mem_pool=False,
                    _transfer_data=transfer,
                    _await_transfer_futures=lambda futures: max(
                        f.result() for f in futures
                    ),
                    get_mla_kv_ptrs_with_pp=lambda src, dst, *_: (src, dst, len(src)),
                )
                manager._dsa_index_k_dcp_params = lambda *args, **kwargs: (
                    MooncakeKVManager._dsa_index_k_dcp_params(manager, *args, **kwargs)
                )
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    result = MooncakeKVManager.send_kvcache_dcp(
                        manager,
                        "session",
                        src_pages,
                        [1000000],
                        np.array([2], dtype=np.int32),
                        dcp_token_item_lens=[8],
                        dst_dcp_size=dcp,
                        dst_dcp_rank=dst_rank,
                        src_page_offset=0,
                        decode_prefix_len=0,
                        num_kv_tokens=tokens,
                        executor=executor,
                        dst_layer_ids=[],
                        dsa_index_k=([500000, 600000], [5000000, 6000000], page_bytes),
                    )
                self.assertEqual(result, 0)
                owned = np.arange(dst_rank, tokens, dcp)
                expected = np.zeros(8 * page_bytes, dtype=np.uint8)
                write(
                    expected, 2 * page_size + owned // dcp, keys[owned], scales[owned]
                )
                for base in (5000000, 6000000):
                    np.testing.assert_array_equal(dst_buffers[base], expected)


class TestDcpPackLifetime(CustomTestCase):
    def test_failed_transfer_drains_before_pack_buffer_reuse(self):
        """A failed layer must not release the pack buffer while another transfer reads it."""
        manager = TestMooncakeTransferBatching._make_manager(
            enable_custom_mem_pool=True
        )
        manager.kv_args = SimpleNamespace(
            page_size=1, kv_layer_ids=[], kv_data_ptrs=[1000, 2000], num_draft_entries=0
        )
        source = np.array([11], dtype=np.uint8)
        observed = []
        running, release = Event(), Event()

        def transfer(session, blocks):
            if blocks[0][0] == 1000:
                self.assertTrue(running.wait(10))
                return 17
            running.set()
            self.assertTrue(release.wait(10))
            observed.append(int(source[0]))
            return 0

        def send(executor):
            result = MooncakeKVManager.send_kvcache_dcp(
                manager,
                "session",
                np.array([0, 1], dtype=np.int32),
                [5000, 6000],
                np.array([0], dtype=np.int32),
                dcp_token_item_lens=[1, 1],
                dst_dcp_size=2,
                dst_dcp_rank=0,
                src_page_offset=0,
                decode_prefix_len=0,
                num_kv_tokens=2,
                executor=executor,
                dst_layer_ids=[],
                pack_buffer=object(),
            )
            source[0] = 22
            return result

        manager._transfer_data = transfer
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.try_pack_dcp_src",
                return_value=([1000, 2000], np.array([0], dtype=np.int64)),
            ),
            concurrent.futures.ThreadPoolExecutor(max_workers=2) as transfers,
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as worker,
        ):
            future = worker.submit(send, transfers)
            try:
                self.assertTrue(running.wait(10))
                with self.assertRaises(concurrent.futures.TimeoutError):
                    future.result(timeout=1)
            finally:
                release.set()
            self.assertEqual(future.result(timeout=10), 17)
        self.assertEqual(observed, [11])


class TestMooncakeEarlySend(CustomTestCase):
    def test_sender_queues_event_once_without_waiting_on_scheduler(self):
        for last in (False, True):
            with self.subTest(last=last):
                ready = MagicMock()
                manager = MagicMock()
                sender = object.__new__(MooncakeKVSender)
                vars(sender).update(
                    kv_mgr=manager,
                    bootstrap_room=1,
                    aux_index=0,
                    trace_ctx=MagicMock(),
                    conclude_state=None,
                    _transfer_start_time=None,
                    _early_send_wait_event=ready,
                    _prepare_send_indices=lambda ids, state: (
                        ids,
                        slice(0, 1),
                        last,
                        False,
                    ),
                    _record_transfer_indices=MagicMock(),
                )
                indices_ready = MagicMock()
                sender.send([0], indices_event=indices_ready)
                kwargs = manager.add_transfer_request.call_args.kwargs
                self.assertIs(kwargs["wait_event"], ready)
                self.assertIs(kwargs["indices_event"], indices_ready)
                ready.synchronize.assert_not_called()
                indices_ready.synchronize.assert_not_called()
                sender.send([1])
                kwargs = manager.add_transfer_request.call_args.kwargs
                self.assertIsNone(kwargs["wait_event"])
                self.assertIsNone(kwargs["indices_event"])

    def test_manager_preserves_event_in_queued_chunk(self):
        queue = SimpleQueue()
        ready = MagicMock()
        manager = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.PREFILL,
            request_status={1: KVPoll.WaitingForInput},
            check_status=lambda room: KVPoll.WaitingForInput,
            transfer_infos={1: {"127.0.0.1:80": object()}},
            transfer_queues=[queue],
            send_record=MagicMock(),
            note_send_enqueued=MagicMock(),
        )
        indices_ready = MagicMock()
        MooncakeKVManager.add_transfer_request(
            manager,
            1,
            [0],
            slice(0, 1),
            False,
            wait_event=ready,
            indices_event=indices_ready,
        )
        chunk = queue.get_nowait()
        self.assertIs(chunk.wait_event, ready)
        self.assertIs(chunk.indices_event, indices_ready)
        ready.synchronize.assert_not_called()
        indices_ready.synchronize.assert_not_called()

    def _worker(self, event):
        chunk = TransferKVChunk(
            1, [0], slice(0, 1), False, None, None, wait_event=event
        )
        queue = SimpleQueue()
        queue.put(chunk)
        queue.put(None)
        peer = SimpleNamespace(
            is_dummy=False,
            mooncake_session_id="peer",
            dst_device_kv_indices=None,
            dst_kv_indices=[10],
        )
        registration = SimpleNamespace(
            requires_dcp_relayout=False,
            dst_kv_ptrs=[1000],
            dst_kv_layer_ids=[0],
            dst_kv_item_len=16,
            dst_attn_tp_size=1,
            dst_aux_ptrs=[2000],
            dst_aux_item_lens=[16],
        )
        manager = SimpleNamespace(
            enable_trace=False,
            enable_staging=False,
            enable_deferred_decode_kv_release=True,
            _staging_outstanding=defaultdict(int),
            request_status={1: KVPoll.WaitingForInput},
            transfer_infos={1: {"peer": peer}},
            _prefill_unique_rank=lambda: 0,
            session_lock=Lock(),
            failed_sessions=set(),
            # Read under session_lock alongside failed_sessions on every
            # non-dummy req, and invoked by the worker's except path.
            state_layout_rejections={},
            poison_deferred_ack_room=MagicMock(),
            decode_kv_args_table={"peer": registration},
            _get_dsa_cache_transfer_skip_flags=lambda reg: (False, False),
            kv_args=SimpleNamespace(kv_data_ptrs=[1]),
            is_mla_backend=True,
            send_kvcache=MagicMock(return_value=0),
            _maybe_ack_drained_abort=MagicMock(),
            validate_aux_buffers=MagicMock(),
            bootstrap_port=8998,
            note_send_finished=MagicMock(),
        )
        manager.check_status = lambda room: manager.request_status[room]
        return manager, queue

    def test_worker_waits_before_reading_kv(self):
        ready = MagicMock()
        manager, queue = self._worker(ready)

        def transfer(*args, **kwargs):
            ready.synchronize.assert_called_once_with()
            return 0

        manager.send_kvcache.side_effect = transfer
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        manager.send_kvcache.assert_called_once()

    def test_worker_sends_indices_after_copy_completes(self):
        manager, queue = self._worker(None)
        chunk = queue.get_nowait()
        host_indices = torch.full((1,), -1, dtype=torch.int32)
        chunk.prefill_kv_indices = host_indices
        chunk.indices_event = MagicMock()
        chunk.indices_event.synchronize.side_effect = lambda: host_indices.fill_(7)
        queue.get_nowait()  # Replace the stop sentinel after the updated chunk.
        queue.put(chunk)
        queue.put(None)
        sent_indices = []

        def transfer(session, indices, *args, **kwargs):
            self.assertIsInstance(indices, np.ndarray)
            sent_indices.extend(indices.tolist())
            return 0

        manager.send_kvcache.side_effect = transfer
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())

        self.assertEqual(sent_indices, [7])

    def test_abort_during_wait_prevents_transfer_and_releases_ack(self):
        ready = MagicMock()
        manager, queue = self._worker(ready)
        ready.synchronize.side_effect = lambda: manager.request_status.update(
            {1: KVPoll.Failed}
        )
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        ready.synchronize.assert_called_once_with()
        manager.send_kvcache.assert_not_called()
        manager._maybe_ack_drained_abort.assert_called_once_with(1)
        self.assertNotIn(1, manager._staging_outstanding)

    def test_failed_room_skips_wait(self):
        ready = MagicMock()
        manager, queue = self._worker(ready)
        manager.request_status[1] = KVPoll.Failed
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        ready.synchronize.assert_not_called()
        manager.send_kvcache.assert_not_called()
        manager._maybe_ack_drained_abort.assert_called_once_with(1)
        self.assertNotIn(1, manager._staging_outstanding)

    def test_worker_preserves_no_event_path(self):
        manager, queue = self._worker(None)
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        manager.send_kvcache.assert_called_once()

    def test_worker_waits_before_the_staging_gather(self):
        """The staged path gathers the pages into the staging buffer before the
        RDMA post, so a wait covering only the post ships partially written KV."""
        order = []
        manager, queue = self._worker(
            SimpleNamespace(synchronize=lambda: order.append("wait"))
        )
        manager.enable_staging = True

        def stop_at_strategy(_staging_buffer):
            order.append("gather")
            raise SystemExit

        manager._try_create_staging_strategy = stop_at_strategy
        with self.assertRaises(SystemExit):
            MooncakeKVManager.transfer_worker(
                manager, queue, MagicMock(), staging_buffer=object()
            )
        self.assertEqual(order, ["wait", "gather"])


class TestMooncakeStagingDeviceType(unittest.TestCase):
    """Staging init must receive the runtime's device, not a hardcoded "cuda".

    device_type is keyword-only with no default, so dropping it raises. The
    silent failure mode is a literal: it works on a CUDA host and allocates
    staging on the wrong device for every other accelerator.
    """

    @staticmethod
    def _manager():
        return SimpleNamespace(
            kv_args=SimpleNamespace(gpu_id=3),
            _staging_ctx=SimpleNamespace(buffers=None, allocator=None),
            kv_buffer_tensors=MagicMock(),
            _register_staging_memory=MagicMock(),
        )

    def test_prefill_staging_buffers_get_the_runtime_device(self):
        manager = self._manager()
        with (
            patch(
                "sglang.srt.disaggregation.mooncake.conn.get_device",
                return_value=SimpleNamespace(device="xpu"),
            ),
            patch(
                "sglang.srt.disaggregation.mooncake.conn.get_schedule",
                return_value=SimpleNamespace(chunked_prefill_size=2048),
            ),
            patch(
                "sglang.srt.disaggregation.common.staging_handler.init_staging_buffers"
            ) as init_buffers,
        ):
            MooncakeKVManager._init_staging_buffers(manager, 2)

        self.assertEqual(init_buffers.call_args.kwargs["device_type"], "xpu")

    def test_decode_staging_allocator_gets_the_runtime_device(self):
        manager = self._manager()
        with (
            patch(
                "sglang.srt.disaggregation.mooncake.conn.get_device",
                return_value=SimpleNamespace(device="xpu"),
            ),
            patch(
                "sglang.srt.disaggregation.common.staging_handler.init_staging_allocator"
            ) as init_allocator,
        ):
            MooncakeKVManager._init_staging_allocator(manager)

        self.assertEqual(init_allocator.call_args.kwargs["device_type"], "xpu")


class TestLayerSplitDraftRingPeerElection(CustomTestCase):
    """LayerSplit + CP-TP must elect exactly one PP1 writer per decode rank
    for replicated DRAFT_RING and REQUEST_ROW states."""

    def _make_manager(self, *, src_rank, state_tp_size, ring_src, row_src, layer_split):
        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
        mgr.attn_tp_size = 1
        mgr.state_tp_size = state_tp_size
        mgr.attn_cp_size = state_tp_size
        mgr.attn_cp_rank = src_rank
        mgr.pp_size = 2
        mgr.pp_rank = 1
        mgr.kv_shard_size = 1
        mgr.kv_shard_rank = 0
        mgr.is_mla_backend = False
        mgr.is_hybrid_mla_backend = True
        mgr.layer_split_state_peer_only = layer_split
        mgr.enable_custom_mem_pool = False
        mgr.max_transfer_batch_indices = 0
        mgr.state_strides_validated = set()
        mgr.request_status = {99: KVPoll.Transferring}
        mgr.kv_args = SimpleNamespace(
            engine_rank=src_rank,
            state_types=[StateType.DRAFT_RING, StateType.REQUEST_ROW],
            state_data_ptrs=[
                [ring_src.ctypes.data] if ring_src is not None else [],
                [row_src.ctypes.data] if row_src is not None else [],
            ],
            state_item_lens=[
                [ring_src.strides[0]] if ring_src is not None else [],
                [row_src.strides[0]] if row_src is not None else [],
            ],
            state_dim_per_tensor=[[], []],
            state_layer_ids=[[], []],
            state_window_tails=[None, None],
        )
        return mgr

    def test_layer_split_cp_tp_elects_single_writer_for_draft_ring_and_request_row(
        self,
    ):
        for state_tp_size, dst_attn_tp_size in ((4, 8), (4, 4), (4, 2), (4, 1)):
            with self.subTest(
                state_tp_size=state_tp_size, dst_attn_tp_size=dst_attn_tp_size
            ):
                ring_src = np.arange(8 * 16, dtype=np.uint8).reshape(8, 16)
                row_src = np.arange(4 * 8, dtype=np.uint8).reshape(4, 8)
                ring_dst = [
                    np.zeros_like(ring_src) for _ in range(dst_attn_tp_size)
                ]
                row_dst = [np.zeros_like(row_src) for _ in range(dst_attn_tp_size)]
                ring_writers = {d: [] for d in range(dst_attn_tp_size)}
                row_writers = {d: [] for d in range(dst_attn_tp_size)}

                with (
                    patch(
                        "sglang.srt.disaggregation.mooncake.conn.get_parallel",
                        return_value=SimpleNamespace(
                            enable_dsa_cache_layer_split=True,
                            enable_kv_cache_sharding=False,
                        ),
                    ),
                    patch(
                        "sglang.srt.disaggregation.mooncake.conn.get_memory",
                        return_value=SimpleNamespace(enable_unified_memory=False),
                    ),
                ):
                    for src_rank in range(state_tp_size):
                        mgr = self._make_manager(
                            src_rank=src_rank,
                            state_tp_size=state_tp_size,
                            ring_src=ring_src,
                            row_src=row_src,
                            layer_split=True,
                        )
                        for d in range(dst_attn_tp_size):
                            ring_base = ring_dst[d].ctypes.data
                            ring_end = ring_base + ring_dst[d].nbytes
                            row_base = row_dst[d].ctypes.data
                            row_end = row_base + row_dst[d].nbytes

                            def _transfer(
                                _session,
                                blocks,
                                src_rank=src_rank,
                                d=d,
                                ring_base=ring_base,
                                ring_end=ring_end,
                                row_base=row_base,
                                row_end=row_end,
                            ):
                                wrote_ring = False
                                wrote_row = False
                                for src_addr, dst_addr, length in blocks:
                                    ctypes.memmove(dst_addr, src_addr, length)
                                    if ring_base <= dst_addr < ring_end:
                                        wrote_ring = True
                                    elif row_base <= dst_addr < row_end:
                                        wrote_row = True
                                if wrote_ring:
                                    ring_writers[d].append(src_rank)
                                if wrote_row:
                                    row_writers[d].append(src_rank)
                                return 0

                            mgr._transfer_data = _transfer
                            reg = SimpleNamespace(
                                dst_state_data_ptrs=[[ring_base], [row_base]],
                                dst_state_item_lens=[
                                    [ring_src.strides[0]],
                                    [row_src.strides[0]],
                                ],
                                dst_state_dim_per_tensor=[[], []],
                                dst_state_layer_ids=[[], []],
                                dst_tp_rank=d,
                                dst_attn_tp_size=dst_attn_tp_size,
                                requires_dcp_relayout=True,
                            )
                            req = SimpleNamespace(
                                room=99,
                                mooncake_session_id=f"d{d}",
                                dst_state_indices=[[0, 2, 0, 5], [1]],
                            )
                            rc = mgr.maybe_send_extra(
                                req,
                                [[0, 1, 3, 4], [2]],
                                executor=None,
                                target_rank_registration_info=reg,
                            )
                            self.assertEqual(rc, 0)

                for d in range(dst_attn_tp_size):
                    self.assertEqual(len(ring_writers[d]), 1)
                    self.assertEqual(len(row_writers[d]), 1)
                    self.assertEqual(ring_writers[d], row_writers[d])
                    np.testing.assert_array_equal(ring_dst[d][2], ring_src[1])
                    np.testing.assert_array_equal(ring_dst[d][5], ring_src[4])
                    self.assertFalse(ring_dst[d][0].any())
                    np.testing.assert_array_equal(row_dst[d][1], row_src[2])
                    self.assertFalse(row_dst[d][0].any())

                if (state_tp_size, dst_attn_tp_size) == (4, 8):
                    self.assertEqual(
                        [ring_writers[d][0] for d in range(8)],
                        [0, 0, 1, 1, 2, 2, 3, 3],
                    )

    def test_layer_split_empty_draft_ptrs_on_pp0_skips_cleanly(self):
        ring_dst = np.zeros((4, 16), dtype=np.uint8)
        row_dst = np.zeros((4, 8), dtype=np.uint8)
        mgr = self._make_manager(
            src_rank=0,
            state_tp_size=4,
            ring_src=None,
            row_src=None,
            layer_split=True,
        )
        mgr._transfer_data = MagicMock(return_value=0)
        reg = SimpleNamespace(
            dst_state_data_ptrs=[[ring_dst.ctypes.data], [row_dst.ctypes.data]],
            dst_state_item_lens=[[16], [8]],
            dst_state_dim_per_tensor=[[], []],
            dst_state_layer_ids=[[], []],
            dst_tp_rank=0,
            dst_attn_tp_size=8,
            requires_dcp_relayout=True,
        )
        req = SimpleNamespace(
            room=99, mooncake_session_id="d0", dst_state_indices=[[1], [1]]
        )
        rc = mgr.maybe_send_extra(
            req, [[1], [1]], executor=None, target_rank_registration_info=reg
        )
        self.assertEqual(rc, 0)
        mgr._transfer_data.assert_not_called()


class TestDcpFusedTargetIndexKWithDraft(CustomTestCase):
    """Target MLA + DSA Index-K fused packing must still trigger when
    num_draft_entries > 0, and subsequent draft packing must not overwrite
    the packed Index-K region."""

    def test_fuses_target_and_index_k_with_nonzero_draft_and_disjoint_draft_pack(self):
        page_size, dcp = 4, 2
        target_bytes, value_bytes, scale_bytes = 8, 8, 4
        idx_page_bytes = page_size * (value_bytes + scale_bytes)
        draft_src_width, draft_dst_width = 8, 4
        tokens = 8
        src_pages = np.array([1, 3], dtype=np.int32)
        dst_pages = np.array([2], dtype=np.int32)
        logical = np.arange(tokens)
        src_rows = src_pages[logical // page_size] * page_size + logical % page_size

        target_src = np.zeros((16, target_bytes), dtype=np.uint8)
        target_src[src_rows] = (
            np.arange(1, tokens * target_bytes + 1, dtype=np.int64) % 251
        ).astype(np.uint8).reshape(tokens, target_bytes)

        idx_src = np.zeros((16, idx_page_bytes), dtype=np.uint8)
        keys = ((np.arange(tokens * value_bytes) % 239) + 1).astype(np.uint8).reshape(
            tokens, value_bytes
        )
        scales = ((np.arange(tokens * scale_bytes) % 223) + 1).astype(np.uint8).reshape(
            tokens, scale_bytes
        )
        for row, k, sc in zip(src_rows, keys, scales):
            pg, off = divmod(int(row), page_size)
            idx_src[pg, off * value_bytes : (off + 1) * value_bytes] = k
            sc_start = page_size * value_bytes + off * scale_bytes
            idx_src[pg, sc_start : sc_start + scale_bytes] = sc

        draft_src = np.zeros((16, draft_src_width), dtype=np.uint8)
        draft_src[src_rows] = (
            (np.arange(tokens * draft_src_width) % 199) + 1
        ).astype(np.uint8).reshape(tokens, draft_src_width)

        target_dst = np.zeros((16, target_bytes), dtype=np.uint8)
        idx_dst = np.zeros((8, idx_page_bytes), dtype=np.uint8)
        draft_dst = np.zeros((32, draft_dst_width), dtype=np.uint8)

        pack_buf = torch.zeros(4096, dtype=torch.uint8)
        pack_calls = []

        def fake_try_pack(
            *,
            pack_buffer,
            kv_data_ptrs,
            src_token_indices,
            token_item_lens,
            src_token_item_lens=None,
            pack_offset_bytes=0,
            page_size=0,
            src_page_bytes=None,
            src_in_page_offsets=None,
            **_kwargs,
        ):
            pack_calls.append(
                {
                    "n_ptrs": len(kv_data_ptrs),
                    "pack_offset_bytes": pack_offset_bytes,
                    "token_item_lens": list(token_item_lens),
                }
            )
            n = int(src_token_indices.size)
            src_strides = (
                list(src_token_item_lens)
                if src_token_item_lens is not None
                else list(token_item_lens)
            )
            packed_ptrs = []
            offset = pack_offset_bytes
            base = pack_buffer.data_ptr()
            for idx, (ptr, width, stride) in enumerate(
                zip(kv_data_ptrs, token_item_lens, src_strides)
            ):
                packed_ptrs.append(base + offset)
                pb = int(src_page_bytes[idx]) if src_page_bytes is not None else 0
                ipo = (
                    int(src_in_page_offsets[idx])
                    if src_in_page_offsets is not None
                    else 0
                )
                for out_i, row in enumerate(src_token_indices.tolist()):
                    if page_size > 0 and pb > 0:
                        src_addr = (
                            int(ptr)
                            + (row // page_size) * pb
                            + ipo
                            + (row % page_size) * int(stride)
                        )
                    else:
                        src_addr = int(ptr) + row * int(stride)
                    dst_addr = base + offset + out_i * int(width)
                    ctypes.memmove(dst_addr, src_addr, int(width))
                offset += n * int(width)
            return packed_ptrs, np.arange(n, dtype=np.int64)

        def memmove_transfer(_session, blocks):
            for src_addr, dst_addr, length in blocks:
                ctypes.memmove(dst_addr, src_addr, length)
            return 0

        manager = SimpleNamespace(
            is_mla_backend=False,
            kv_args=SimpleNamespace(
                page_size=page_size,
                kv_layer_ids=[10, 99],
                kv_data_ptrs=[target_src.ctypes.data, draft_src.ctypes.data],
                num_draft_entries=1,
                engine_rank=0,
                dsa_index_k_token_bytes=(value_bytes, scale_bytes),
            ),
            attn_tp_size=1,
            max_transfer_batch_indices=0,
            enable_custom_mem_pool=False,
            _transfer_data=memmove_transfer,
            _dsa_index_k_dcp_params=MagicMock(
                side_effect=AssertionError("fused pack must handle DSA index-K")
            ),
        )

        dst_rank = 1
        with patch(
            "sglang.srt.disaggregation.common.dcp_pack.try_pack_dcp_src",
            side_effect=fake_try_pack,
        ):
            rc = MooncakeKVManager.send_kvcache_dcp(
                manager,
                "session",
                src_pages,
                [target_dst.ctypes.data, draft_dst.ctypes.data],
                dst_pages,
                dcp_token_item_lens=[target_bytes, draft_src_width],
                dst_dcp_size=dcp,
                dst_dcp_rank=dst_rank,
                src_page_offset=0,
                decode_prefix_len=0,
                num_kv_tokens=tokens,
                executor=None,
                dst_layer_ids=[10, 99],
                dst_kv_item_lens=[
                    page_size * target_bytes,
                    page_size * dcp * draft_dst_width,
                ],
                dst_tp_rank=dst_rank,
                dst_attn_tp_size=dcp,
                pack_buffer=pack_buf,
                dsa_index_k=(
                    [idx_src.ctypes.data],
                    [idx_dst.ctypes.data],
                    idx_page_bytes,
                ),
            )

        self.assertEqual(rc, 0)
        # First pack call fuses target MLA + DSA Index-K keys & scales (3 ptrs);
        # second packs sliced draft strictly AFTER the fused region.
        self.assertEqual(len(pack_calls), 2)
        self.assertEqual(pack_calls[0]["n_ptrs"], 3)
        self.assertEqual(pack_calls[0]["pack_offset_bytes"], 0)
        owned = np.arange(dst_rank, tokens, dcp)
        expected_fused_bytes = owned.size * (target_bytes + value_bytes + scale_bytes)
        self.assertEqual(pack_calls[1]["pack_offset_bytes"], expected_fused_bytes)

        # Verify target MLA, DSA Index-K (keys + scales), and draft KV are byte-exact.
        expected_dst_rows = 2 * page_size + owned // dcp
        np.testing.assert_array_equal(
            target_dst[expected_dst_rows], target_src[src_rows[owned]]
        )
        expected_idx = np.zeros_like(idx_dst)
        for dst_row, src_idx in zip(expected_dst_rows, owned):
            pg, off = divmod(int(dst_row), page_size)
            expected_idx[pg, off * value_bytes : (off + 1) * value_bytes] = keys[
                src_idx
            ]
            sc_start = page_size * value_bytes + off * scale_bytes
            expected_idx[pg, sc_start : sc_start + scale_bytes] = scales[src_idx]
        np.testing.assert_array_equal(idx_dst, expected_idx)
        np.testing.assert_array_equal(
            draft_dst[2 * page_size * dcp + logical],
            draft_src[src_rows][:, draft_dst_width : 2 * draft_dst_width],
        )


if __name__ == "__main__":
    unittest.main()
